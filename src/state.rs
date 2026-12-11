/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use dashmap::DashMap;
use muna::MunaClient;
use tokio_util::sync::CancellationToken;

use crate::control::protocol::LeasePolicy;
use crate::notifications::NotificationCenter;
use crate::platform::{self, Platform};
use crate::serving::cache::CacheTracker;
use crate::serving::dispatch::Dispatcher;
use crate::serving::lease::LeaseSupervisor;
use crate::serving::registry::ModelRegistry;
use crate::serving::preparation::PreparationTracker;
use crate::serving::prepared::PreparedModels;
use crate::serving::remote_images::ImageFetcher;

/// Per-tag deployment keys delivered by control-plane residency directives
/// (`ModelDescriptor::key`). Read by the registry loader and the cache
/// downloader when constructing per-model Muna clients; tags without an
/// entry fall back to the process-wide `$MUNA_ACCESS_KEY`.
pub(crate) type KeyStore = Arc<DashMap<String, String>>;

/// Per-tag GPU ordinals (rank order) delivered by control-plane residency
/// directives. Managed process goals require an explicit assignment: an empty
/// list selects CPU-only execution; nonempty lists select distinct GPU IDs.
/// Standalone loads may use engine defaults.
pub(crate) type DeviceStore = Arc<DashMap<String, Vec<u32>>>;

/// Per-tag lease policy delivered by control-plane residency directives.
/// Read every second by the lease-weight solver; tags without an entry use
/// the standalone defaults.
pub(crate) type PolicyStore = Arc<DashMap<String, LeasePolicy>>;

/// Control-plane wiring, present only when the server runs as a fleet node.
pub(crate) struct NodeContext {
    /// Node identity assigned by the control plane at provision time.
    pub node_id: String,
    /// Control plane base URL.
    pub control_plane_url: String,
    /// Heartbeat cadence.
    pub heartbeat_interval: Duration,
    /// KV relay event-accumulation window. Shorter than the heartbeat:
    /// this bounds edge-index staleness (a block admitted right after a
    /// flush is unroutable for a full window), and an idle window sends
    /// no HTTP at all.
    pub kv_flush_interval: Duration,
}

/// Loading authority and control-plane wiring are a single startup choice.
pub(crate) enum ServerMode {
    /// The server may load models lazily using the loader's default devices.
    Standalone,
    /// Only residency reconciliation may load models or assign devices.
    Managed(NodeContext),
}

impl ServerMode {
    pub(crate) fn node(&self) -> Option<&NodeContext> {
        match self {
            Self::Standalone => None,
            Self::Managed(node) => Some(node),
        }
    }
}

pub(crate) struct AppState {
    /// Per-model load-state machine.
    pub registry: ModelRegistry,
    /// Cached-tier tracker (resources on disk, no engine).
    pub cache: CacheTracker,
    /// Per-model prediction dispatcher.
    pub dispatcher: Dispatcher,
    /// Owns the Corby runtime, started before predictor loading, plus its
    /// scheduling policy and observability surface.
    pub lease: Arc<LeaseSupervisor>,
    /// Per-tag deployment keys from residency directives; see [`KeyStore`].
    pub keys: KeyStore,
    /// Per-tag device assignments; see [`DeviceStore`].
    pub devices: DeviceStore,
    /// Per-tag lease policy; see [`PolicyStore`].
    pub policies: PolicyStore,
    pub scheduling: Arc<DashMap<String, crate::control::protocol::Scheduling>>,
    pub optimizer_reports: Arc<DashMap<String, crate::serving::optimizer::ControllerReport>>,
    /// In-process wakeups (state transitions -> heartbeat, ...).
    pub notifications: Arc<NotificationCenter>,
    /// Durable completion events, present only on managed nodes.
    pub load_events: Option<Arc<crate::control::events::LoadEvents>>,
    /// The platform detected at boot (NVIDIA, Apple, or CPU), owning its
    /// vendor handles: device and host metrics, and the driver warm.
    pub platform: Arc<dyn Platform>,
    /// GPU compute architecture from Function (`sm_100`, `gfx950`), probed
    /// once at boot; `None` without a supported GPU. The control plane
    /// discovers which predictor implementations run on this node by it.
    pub compute_architecture: Option<String>,
    /// Resource-cache directory (env-derived), for disk metrics. There is
    /// no process-wide Muna client: each loaded model owns its own (see
    /// `ReadyModel::muna`).
    pub cache_path: PathBuf,
    /// Startup mode determines who may load models and assign devices.
    pub mode: ServerMode,
    /// Fetches remote chat images for inlining (public addresses only).
    pub image_fetcher: ImageFetcher,
    /// Process start, for uptime reporting.
    pub start_time: Instant,
    /// Cancelled on the first SIGINT or SIGTERM. Background loops exit on
    /// it; the heartbeat sends one final report first.
    pub shutdown: CancellationToken,
    /// Set by shutdown signals or a heartbeat response; new inference requests are
    /// rejected while draining.
    draining: AtomicBool,
    /// Next API check-in time for each loaded model.
    runtime_checkins: tokio::sync::RwLock<BTreeMap<String, u64>>,
}

impl AppState {

    /// Managed requests never initiate loading; residency reconciliation owns it.
    pub(crate) async fn inference_model(&self, tag: &str) -> Result<Arc<crate::serving::registry::ReadyModel>, crate::serving::registry::RegistryError> {
        if matches!(&self.mode, ServerMode::Standalone) {
            return self.registry.ensure_ready(tag).await;
        }
        if !self.registry.serves(tag) {
            return Err(crate::serving::registry::RegistryError::NotServed(tag.to_string()));
        }
        self.registry.ready(tag).ok_or(crate::serving::registry::RegistryError::Loading { retry_after: 5 })
    }

    const CHECKIN_INTERVAL_SECONDS: u64 = 12 * 60 * 60;
    const CHECKIN_RETRY_SECONDS: u64 = 60 * 60;

    pub(crate) fn new(
        pinned: Option<HashSet<String>>,
        mode: ServerMode
    ) -> Result<Self, String> {
        let keys: KeyStore = Arc::new(DashMap::new());
        let devices: DeviceStore = Arc::new(DashMap::new());
        let policies: PolicyStore = Arc::new(DashMap::new());
        let lease = Arc::new(LeaseSupervisor::new()?);
        // Throwaway client purely for the env-derived cache location; it
        // holds no credential and makes no requests.
        let cache_path = MunaClient::new(None, None).cache_path().to_path_buf();
        let notifications = Arc::new(NotificationCenter::default());
        let load_events = mode.node().map(|node| {
            crate::control::events::LoadEvents::open(&cache_path, &node.node_id, notifications.clone())
                .map(Arc::new)
        }).transpose().map_err(|error| format!("Cannot open load event outbox: {error}"))?;
        let preparation = PreparationTracker::new(notifications.clone());
        let platform = platform::detect();
        let available_gpus = platform.devices().iter()
            .filter(|device| device.family != Some(platform::GpuFamily::Cpu)).count() as u32;
        let prepared = PreparedModels::new(available_gpus);
        let compute_architecture = match muna::c::Configuration::get_compute_architecture() {
            Ok(architecture) => architecture,
            Err(e) => {
                tracing::warn!(error = %e, "failed to get compute architecture");
                None
            }
        };
        Ok(Self {
            registry: ModelRegistry::new(
                keys.clone(),
                devices.clone(),
                pinned,
                notifications.clone(),
                platform.clone(),
                Some(lease.clone()),
                policies.clone(),
                preparation.clone(),
                prepared.clone()
            ).with_load_events(load_events.clone()),
            cache: CacheTracker::new(
                keys.clone(),
                notifications.clone(),
                preparation,
                prepared
            ),
            dispatcher: Dispatcher::new(),
            lease,
            keys,
            devices,
            policies,
            scheduling: Arc::new(DashMap::new()),
            optimizer_reports: Arc::new(DashMap::new()),
            notifications,
            load_events,
            platform,
            compute_architecture,
            cache_path,
            mode,
            image_fetcher: ImageFetcher::new(),
            start_time: Instant::now(),
            shutdown: CancellationToken::new(),
            draining: AtomicBool::new(false),
            runtime_checkins: tokio::sync::RwLock::new(BTreeMap::new()),
        })
    }

    pub(crate) fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Relaxed)
    }

    pub(crate) fn set_draining(&self, draining: bool) {
        self.registry.set_draining(draining);
        if self.draining.swap(draining, Ordering::AcqRel) != draining {
            self.notifications.status_changed();
        }
    }

    /// Refresh the runtime token for a loaded model if its check-in is due.
    /// Network-only (prediction spec fetch); no native FFI involved.
    pub(crate) async fn check_in_if_due(&self, model: &str) {
        let now = unix_now();
        let next_checkin = self.runtime_checkins.read().await.get(model).copied();
        let Some(next_checkin) = next_checkin else {
            // The inference path performs the initial check-in while loading.
            return;
        };
        if now < next_checkin {
            return;
        }
        // Check in through the model's own (keyed) Muna instance; a model
        // that is no longer loaded has nothing to check in for.
        let Some(ready) = self.registry.ready(model) else {
            return;
        };
        let result = ready
            .muna
            .predictions
            .create(model, None, None, None, None, None, None, None)
            .await;
        let delay = if result.is_ok() {
            Self::CHECKIN_INTERVAL_SECONDS
        } else {
            Self::CHECKIN_RETRY_SECONDS
        };
        self.runtime_checkins
            .write()
            .await
            .insert(model.to_owned(), now.saturating_add(delay));
        if let Err(error) = result {
            // A loaded predictor remains usable offline; retry liveness later.
            tracing::warn!("failed to refresh runtime token for {model}: {error}");
        }
    }

    /// Schedule the first check-in for a freshly loaded model.
    pub(crate) async fn mark_model_loaded(&self, model: String) {
        let now = unix_now();
        self.runtime_checkins
            .write()
            .await
            .entry(model)
            .or_insert_with(|| now.saturating_add(Self::CHECKIN_INTERVAL_SECONDS));
    }
}

pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
