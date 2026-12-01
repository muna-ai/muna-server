/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Node-control wire protocol (v2).
//!
//! Every type that crosses the node <-> control-plane boundary lives here;
//! the standalone control-plane project mirrors this module
//! (`control-plane/src/nodes/protocol.rs`) and pins it with golden-JSON
//! tests. Make sure to change BOTH ends together.
//!
//! Goal-vs-actual vocabulary split: `HeartbeatResponse` declares the GOAL
//! (three-valued `Residency`, stable), `NodeStatus` reports the ACTUAL
//! (five-valued `ModelLifecycle`, transitional). The node diffs the goal
//! against its own state locally and walks the warmth ladder
//! (`caching -> cached -> loading -> ready`) on its own; the plane watches
//! actuals progress each beat and never micromanages intermediate hops.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::platform::DeviceMetrics;
use crate::serving::batch::BatchPlan;
use crate::serving::cache::{CacheState, CacheTracker};
use crate::serving::lease::RegistrantStats;
use crate::serving::registry::{ModelRegistry, ModelState};
use crate::state::AppState;
use crate::serving::preparation::{FailureStage, PreparationFailure, PreparationProgress};

/// Orders full snapshots and their replies. The session is a monotonically
/// allocated process epoch, persisted beside the node's resource cache and
/// seeded from Unix nanoseconds. A restarted process may reset its sequence;
/// neither clock adjustments nor delayed previous-session reports can regress it.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct HeartbeatVersion {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub session: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub sequence: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Serialize)]
pub(crate) struct NodeStatus {
    #[serde(flatten)]
    pub heartbeat: HeartbeatVersion,
    /// Node identity assigned by the control plane; absent in standalone mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    /// muna-server version.
    pub version: String,
    /// Seconds since the server process started.
    pub uptime_s: u64,
    /// Whether the node is rejecting new inference requests.
    pub draining: bool,
    /// Unrecoverable node startup failure; reported before exiting nonzero.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fatal_error: Option<NodeFailure>,
    /// True only when all resident managed engines use cooperative Corby scheduling.
    pub strict_lease_priority: bool,
    /// Free space in MB on the resource-cache volume. Resources are never
    /// deleted, so this only shrinks; the control plane uses it to stop
    /// placing models on a full node.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_free_mb: Option<u64>,
    /// Total space in MB on the data volume.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_total_mb: Option<u64>,
    /// GPU compute architecture (`sm_100`, `gfx950`), as Function reports
    /// it to the prediction API; absent without a supported GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_architecture: Option<String>,
    /// Per-device GPU metrics (system RAM fallback on CPU-only nodes).
    pub gpus: Vec<DeviceMetrics>,
    /// Warmth tier and counters for every known model, including models
    /// cached on disk with no engine loaded.
    pub models: Vec<ModelStatus>,
    /// Some(empty) advertises explicit completion reporting. Older nodes omit
    /// this field and the plane continues inferring their load transitions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_events: Option<Vec<super::events::ModelLoadEvent>>,
}

#[derive(Serialize, Clone)]
pub(crate) struct NodeFailure {
    pub code: String,
    pub message: String,
}

/// Lifecycle state of a model on this node -- the ACTUAL half of the
/// protocol. Serializes as a lowercase string on the wire (`"caching"`,
/// `"cached"`, `"loading"`, `"ready"`, `"ineligible"`, `"failed"`).
#[derive(Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ModelLifecycle {
    /// Resource download in progress.
    Caching,
    /// Resources complete on disk; no engine loaded. The
    /// few-second-coldstart tier.
    Cached,
    /// Engine load in progress.
    Loading,
    /// Engine loaded and serving.
    Ready,
    /// No compatible implementation exists for this deployment on this node.
    Ineligible,
    /// Last load (or cache) attempt failed; see `ModelStatus::error`.
    Failed,
}

/// How the node dispatches predictions for a loaded model, derived from
/// the predictor signature's batch config. Serializes as a lowercase string
/// on the wire (`"sequential"`, `"buffered"`, `"continuous"`). Distinct from
/// `muna::types::BatchMode`: signature-level static and dynamic both dispatch
/// as `Buffered` (the server never pads a partial batch).
#[derive(Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum DispatchMode {
    /// One prediction at a time, behind a per-model mutex.
    Sequential,
    /// Requests merged up to capacity or deadline, then split per caller.
    Buffered,
    /// Submitted concurrently; the compiled engine batches internally.
    Continuous,
}

impl From<&BatchPlan> for DispatchMode {
    fn from(plan: &BatchPlan) -> Self {
        match plan {
            BatchPlan::Sequential      => Self::Sequential,
            BatchPlan::Buffered { .. } => Self::Buffered,
            BatchPlan::Continuous      => Self::Continuous,
        }
    }
}

#[derive(Serialize)]
pub(crate) struct ModelStatus {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<crate::serving::optimizer::ControllerReport>,
    /// Predictor tag.
    pub tag: String,
    /// Lowercase hex SHA-256 of the deployment key used for this actual state.
    /// Never copied from a newer goal while an old engine is still draining.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requirements: Option<crate::serving::preparation::ModelRequirements>,
    /// Model lifecycle state.
    pub state: ModelLifecycle,
    /// Load failure message, when `state` is `failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Dispatch mode, when `state` is `ready`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_mode: Option<DispatchMode>,
    /// Resource download progress percentage, when `state` is `caching`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_pct: Option<u8>,
    /// This node's complete preparation attempt, never a fleet aggregate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<PreparationProgress>,
    /// Sanitized failure summary. Detailed diagnostics remain in `error`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<PreparationFailure>,
    /// Resources are complete on disk even when process loading failed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disk_ready: bool,
    /// Number of predictions currently waiting in the model's dispatch queue.
    pub queue_depth: u32,
    /// Total predictions made.
    pub total_predictions: u64,
    /// Average prediction latency in milliseconds.
    pub avg_latency_ms: f64,
    /// Time it took to load the model in milliseconds, with every resource
    /// already on disk: the true cold start. Excludes download time.
    pub load_time_ms: f64,
    /// Time spent downloading resources before the load, in nanoseconds.
    /// Near zero (one manifest round trip) when the model was already
    /// disk-resident. Present only when `state` is `ready`; optional so
    /// older control planes and the golden-JSON mirror are not broken.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub download_time_ns: Option<u64>,
    /// Estimated VRAM used by this model in MB (measured at load time).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mb: Option<u64>,
    /// Device-lease scheduling weight (share of contended GPU time relative
    /// to co-resident models; never a reservation). Present only when the
    /// model's engine is registered with the host-owned Corby runtime.
    /// Optional so the control-plane golden-JSON mirror is not broken.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_weight: Option<u32>,
    /// Actual Corby compute-priority class; independent of relative weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_dedicated: Option<bool>,
    /// Model-aware per-request rates from native/protocol observers.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub performance: Vec<crate::serving::performance::PerformanceSummary>,
    /// Total ns the model's engine has spent holding device-lease turns.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_ns_held: Option<u64>,
    /// Total ns the model's engine has spent waiting for device-lease turns
    /// -- the co-location contention signal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_ns_waited: Option<u64>,
    /// p95 admission wait (ms) over the last 5 minutes. Absent below the
    /// telemetry window's sample floor, like every field below.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_wait_ms_p95: Option<f64>,
    /// p95 total service time (ms) over the last 5 minutes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms_p95: Option<f64>,
    /// p50 time to first output (ms) -- streaming surfaces only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_output_ms_p50: Option<f64>,
    /// p95 time to first output (ms) -- streaming surfaces only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_output_ms_p95: Option<f64>,
    /// p50 token-normalized output interval (ms) -- LLM surfaces only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_interval_ms_p50: Option<f64>,
    /// p95 token-normalized output interval (ms) -- LLM surfaces only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_interval_ms_p95: Option<f64>,
    /// GPU ordinals the engine was loaded on, in rank order, as passed to
    /// the predictor configuration. Ready GPU models always report their
    /// explicit control-plane assignment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_ids: Option<Vec<u32>>,
    /// Content hash of the loaded build's predictor `dso` resource (its
    /// URL path stem), when `state` is `ready`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
}

/// Desired residency for one model.
#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Residency {
    /// Engine loaded in the serving process (GPU memory for GPU models),
    /// serving. Implies disk. Named for the process, not the GPU: CPU-only
    /// models occupy this tier too.
    Process,
    /// Resources complete on disk; no engine. The few-second-coldstart tier.
    Disk,
    /// Retire the engine and stop reporting the model. Cached resource files
    /// remain on disk for reuse by future deployments.
    None,
}

/// Goal descriptor for one model in a heartbeat response -- the GOAL
/// mirror of `ModelStatus` (the ACTUAL half): both sides of the protocol
/// are flat, tag-keyed lists.
#[derive(Deserialize, Clone)]
pub(crate) struct ModelDescriptor {
    #[serde(default)]
    pub scheduling: Option<Scheduling>,
    /// Predictor tag.
    pub tag: String,
    /// Desired residency.
    pub residency: Residency,
    /// Requests need these resources now. Download priority is independent of
    /// whether the control plane has assigned devices for process residency.
    #[serde(default)]
    pub inference_pending: bool,
    /// No current copy is disk-ready, so preparation is on the deployment's
    /// critical path. Inference demand always takes precedence over this.
    #[serde(default)]
    pub deployment_pending: bool,
    /// Download credential: the predictor-bound deployment key
    /// (`muna_sk_...`) from the tag's shared deployment, sent with
    /// `process`/`disk` directives. The node uses it to retrieve and
    /// download the predictor; absent falls back to the process-wide
    /// `MUNA_ACCESS_KEY` (standalone `muna deploy` behavior).
    #[serde(default)]
    pub key: Option<String>,
    /// GPU ordinals to load the engine on, in rank order. Absent means
    /// rejected for `process`; an explicit empty list selects CPU-only execution. A goal whose devices differ from the
    /// loaded engine's triggers an unload and a reload.
    #[serde(default)]
    pub devices: Option<Vec<u32>>,
    /// Inputs to the node's local lease-weight solver. Absent falls back
    /// to the standalone defaults (see `serving/lease_weights.rs`).
    #[serde(default)]
    pub policy: Option<LeasePolicy>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Scheduling {
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub mode: SchedulingMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SchedulingMode {
    #[default]
    Automatic,
    Ratio,
}

impl Scheduling {
    pub fn validate(&self) -> bool {
        self.revision < i64::MAX as u64 && match self.mode {
            SchedulingMode::Automatic => self.ratio.is_none(),
            SchedulingMode::Ratio => self.ratio.is_some_and(|ratio|
                ratio.is_finite() && (0.01..=100.0).contains(&ratio)),
        }
    }
}

/// Slow-moving, per-model lease policy computed by the control plane from
/// history. The node turns it into device-lease weights every second from
/// live lease counters.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
pub(crate) struct LeasePolicy {
    /// Historical revenue per lease-held GPU-second (USD).
    pub value_per_gpu_s: f64,
    #[serde(default)]
    pub dedicated: bool,
    /// Floor on the model's share of each contended device, in [0, 1).
    pub min_share: f64,
}

/// Control plane's reply to a heartbeat POST -- the declarative goal.
///
/// v1's imperative deltas (`load_models` / `unload_models`) and
/// `event_callback_urls` are GONE: the node diffs the goal residency map
/// against its own state, and the KV relay derives its single target from
/// the control-plane URL it already has (well-known `/v1/kv/events` route).
#[derive(Deserialize, Clone, Default)]
pub(crate) struct HeartbeatResponse {
    /// IDs committed by the control plane, never merely received.
    #[serde(default)]
    pub event_acks: Vec<String>,
    /// Echo the snapshot version; superseded replies must never apply goals.
    #[serde(flatten)]
    pub heartbeat: HeartbeatVersion,
    /// Goal descriptor (residency + download credential) per tag. An
    /// ABSENT tag means "no opinion" -- the node keeps its current state
    /// -- so an empty list (also the parse-failure / standalone default)
    /// is a guaranteed no-op. Fail-safe by construction: a cold-started or
    /// truncated plane response can never mass-unload a fleet.
    #[serde(default)]
    pub models: Vec<ModelDescriptor>,
    /// Stop accepting new inference requests.
    #[serde(default)]
    pub drain: bool,
}

/// Batch of KV events POSTed to the control plane's `/v1/kv/events` route.
#[derive(Serialize)]
pub(crate) struct RelayBatch<'a> {
    /// Node identity assigned by the control plane.
    pub worker_id: &'a str,
    /// Predictor tag the events belong to.
    pub model: &'a str,
    /// Publisher epoch (32-hex); fresh per predictor instantiation. The
    /// indexer drops all state for a worker on epoch change.
    pub epoch: &'a str,
    /// Inclusive `(first, last)` publisher seq covered by `events`, for
    /// indexer-side gap detection.
    pub seq_range: (u64, u64),
    /// Whether this batch begins with a full-state snapshot; the indexer
    /// applies it as reset-then-set.
    pub snapshot: bool,
    /// Events verbatim from the LLM engine stream, in publish order.
    pub events: &'a [JsonValue],
}

/// The control plane's reply to a `RelayBatch` POST.
#[derive(Deserialize, Default)]
pub(crate) struct EdgeResponse {
    /// The indexer lost continuity (unknown worker/epoch or a seq gap) and
    /// needs a snapshot before applying further deltas.
    #[serde(default)]
    pub need_snapshot: bool,
}

impl NodeStatus {

    pub(crate) fn collect(state: &AppState) -> NodeStatus {
        let disk = state.platform.disk_space_mb(&state.cache_path);
        NodeStatus {
            heartbeat: HeartbeatVersion::default(),
            load_events: state.load_events.as_ref().map(|events| events.batch()),
            node_id: state.mode.node().map(|n| n.node_id.clone()),
            version: env!("CARGO_PKG_VERSION").to_string(),
            uptime_s: state.start_time.elapsed().as_secs(),
            draining: state.is_draining(),
            fatal_error: None,
            strict_lease_priority: matches!(&state.mode, crate::state::ServerMode::Managed(_)) &&
                state.registry.snapshot().iter().all(|(tag, model)| match model {
                    ModelState::Loading { devices, .. } => devices.as_ref().is_some_and(Vec::is_empty),
                    ModelState::Ready(model) => model.devices.as_ref()
                        .is_some_and(|ids| ids.is_empty() || state.lease.supports(tag, ids)),
                    ModelState::Failed { .. } => true,
                }),
            disk_free_mb: disk.map(|(free, _)| free),
            disk_total_mb: disk.map(|(_, total)| total),
            compute_architecture: state.compute_architecture.clone(),
            gpus: state.platform.devices(),
            models: collect_model_status(
                &state.registry,
                &state.cache,
                &collect_lease_stats(state)
            ).into_iter().map(|mut model| {
                model.scheduling = state.optimizer_reports.get(&model.tag).map(|entry| entry.clone());
                model
            }).collect(),
        }
    }
}

/// Fold per-registrant lease counters into a per-label view. A TP engine
/// registers one atomic group; expanded counters sum across devices. Weights
/// are solved per device, so the reported weight is the smallest: the
/// rank that bounds the engine's lockstep progress.
fn collect_lease_stats(state: &AppState) -> HashMap<String, RegistrantStats> {
    let mut by_label: HashMap<String, RegistrantStats> = HashMap::new();
    for stats in state.lease.stats() {
        by_label
            .entry(stats.label.clone())
            .and_modify(|entry| {
                entry.weight = entry.weight.min(stats.weight);
                entry.ns_held += stats.ns_held;
                entry.ns_waited += stats.ns_waited;
                entry.yields += stats.yields;
            })
            .or_insert(stats);
    }
    by_label
}

/// Merge the engine registry (loading/ready/failed) with the cache tracker
/// (caching/cached/failed): the registry wins for tags it knows -- a loaded
/// model is cached by definition, and reporting the higher tier is what the
/// plane's placement wants to see.
fn collect_model_status(
    registry: &ModelRegistry,
    cache: &CacheTracker,
    lease: &HashMap<String, RegistrantStats>
) -> Vec<ModelStatus> {
    let mut statuses: Vec<ModelStatus> = registry
        .snapshot()
        .into_iter()
        .map(|(tag, state)| match state {
            ModelState::Loading { devices, key_hash, .. } => ModelStatus {
                scheduling: None,
                device_ids: devices,
                key_hash,
                ..empty_status(tag, ModelLifecycle::Loading, None)
            },
            ModelState::Ready(model) => {
                let lease = lease.get(&tag);
                let telemetry = model.stats.telemetry.summarize().unwrap_or_default();
                ModelStatus {
                    scheduling: None,
                    tag,
                    key_hash: model.key_hash.clone(),
                    state: if model.execution.is_retired() { ModelLifecycle::Loading } else { ModelLifecycle::Ready },
                    error: None,
                    batch_mode: Some((&model.plan).into()),
                    progress_pct: None,
                    preparation: None,
                    requirements: None,
                    failure: None,
                    disk_ready: true,
                    queue_depth: model.stats.queue_depth.load(Ordering::Relaxed),
                    total_predictions: model.stats.total_predictions.load(Ordering::Relaxed),
                    avg_latency_ms: model.stats.avg_latency_ms(),
                    load_time_ms: model.stats.load_time_ms(),
                    download_time_ns: Some(model.stats.download_time_ns()),
                    vram_mb: model.stats.vram_mb(),
                    lease_weight: lease.map(|stats| stats.weight),
                    lease_dedicated: model.lease.as_ref().map(|lease| lease.dedicated),
                    performance: model.stats.performance.summarize(),
                    lease_ns_held: lease.map(|stats| stats.ns_held),
                    lease_ns_waited: lease.map(|stats| stats.ns_waited),
                    queue_wait_ms_p95: telemetry.queue_wait_ms_p95,
                    latency_ms_p95: telemetry.latency_ms_p95,
                    first_output_ms_p50: telemetry.first_output_ms_p50,
                    first_output_ms_p95: telemetry.first_output_ms_p95,
                    output_interval_ms_p50: telemetry.output_interval_ms_p50,
                    output_interval_ms_p95: telemetry.output_interval_ms_p95,
                    device_ids: model.devices.clone(),
                    build: model.build.clone(),
                }
            },
            ModelState::Failed { error, key_hash, .. } => ModelStatus {
                scheduling: None,
                key_hash,
                ..empty_status(tag, ModelLifecycle::Failed, Some(error))
            }
        })
        .collect();
    let cached: HashMap<_, _> = cache.snapshot().into_iter().collect();
    for (tag, entry) in &cached {
        if statuses.iter().any(|status| &status.tag == tag) {
            continue;
        }
        let mut status = match &entry.state {
            CacheState::Caching => empty_status(tag.clone(), ModelLifecycle::Caching, None),
            CacheState::Cached => empty_status(tag.clone(), ModelLifecycle::Cached, None),
            CacheState::Ineligible { error } => {
                empty_status(tag.clone(), ModelLifecycle::Ineligible, Some(error.clone()))
            }
            CacheState::Failed { error, .. } => {
                empty_status(tag.clone(), ModelLifecycle::Failed, Some(error.clone()))
            }
        };
        status.key_hash = entry.key_hash.clone();
        statuses.push(status);
    }
    for status in &mut statuses {
        if cached.get(&status.tag).is_some_and(|entry| entry.key_hash == status.key_hash) {
            status.requirements = cache.requirements(&status.tag);
            if status.build.is_none() { status.build = cache.build(&status.tag); }
            apply_preparation(status, cache.progress(&status.tag), cache.failure(&status.tag),
                matches!(cached[&status.tag].state, CacheState::Cached));
        }
    }
    statuses
}


fn apply_preparation(
    status: &mut ModelStatus,
    progress: Option<PreparationProgress>,
    failure: Option<PreparationFailure>,
    cached: bool
) {
    status.preparation = progress;
    status.failure = failure.clone();
    status.disk_ready |= cached || status.state == ModelLifecycle::Cached ||
        status.preparation.as_ref().is_some_and(|p| p.stage == crate::serving::preparation::PreparationStage::Cached);
    status.progress_pct = status.preparation.as_ref().and_then(|p| p.percent());
    if status.state == ModelLifecycle::Failed && !status.disk_ready &&
        failure.as_ref().is_some_and(PreparationFailure::is_ineligible) {
        status.state = ModelLifecycle::Ineligible;
    }
    // Process state wins lifecycle precedence, but its failure must not
    // erase independently achieved disk residency.
    if status.state == ModelLifecycle::Failed {
        status.failure = failure.or_else(|| Some(PreparationFailure::new(
            if status.disk_ready { FailureStage::Load } else { FailureStage::Resolve }
        )));
    }
}

fn empty_status(
    tag: String,
    state: ModelLifecycle,
    error: Option<String>
) -> ModelStatus {
    ModelStatus {
        scheduling: None,
        tag,
        key_hash: None,
        state,
        error,
        batch_mode: None,
        progress_pct: None,
        preparation: None,
        requirements: None,
        failure: None,
        disk_ready: false,
        queue_depth: 0,
        total_predictions: 0,
        avg_latency_ms: 0.0,
        load_time_ms: 0.0,
        download_time_ns: None,
        vram_mb: None,
        lease_weight: None,
        lease_dedicated: None,
        performance: Vec::new(),
        lease_ns_held: None,
        lease_ns_waited: None,
        queue_wait_ms_p95: None,
        latency_ms_p95: None,
        first_output_ms_p50: None,
        first_output_ms_p95: None,
        output_interval_ms_p50: None,
        output_interval_ms_p95: None,
        device_ids: None,
        build: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn selected_requirements_and_capacity_blocker_are_reported_while_caching() {
        use crate::serving::preparation::{ModelRequirements, PreparationStage};
        let mut status = empty_status("@a/model".into(), ModelLifecycle::Caching, None);
        status.requirements = Some(ModelRequirements { gpu_count: 2, bin_bytes: Some(123456) });
        apply_preparation(&mut status, Some(PreparationProgress {
            stage: PreparationStage::Waiting, resources_completed: 1, resources_total: Some(2),
            bytes_available: 100, bytes_total: Some(1000), active_resources: vec![],
        }), Some(PreparationFailure {
            stage: FailureStage::Download, code: "insufficient_disk".into(),
            message: "Waiting for sufficient disk space.".into(), retrying: true,
        }), false);
        let wire = serde_json::to_value(status).unwrap();
        assert_eq!(wire["requirements"], json!({ "gpu_count": 2, "bin_bytes": 123456 }));
        assert_eq!(wire["preparation"]["stage"], "waiting");
        assert_eq!(wire["failure"]["code"], "insufficient_disk");
    }

    #[test]
    fn incompatible_resolution_is_ineligible_on_the_wire() {
        let mut status = empty_status("@a/model".into(), ModelLifecycle::Failed, Some("No active implementation".into()));
        apply_preparation(&mut status, None, Some(PreparationFailure::incompatible()), false);
        let wire = serde_json::to_value(status).unwrap();
        assert_eq!(wire["state"], "ineligible");
        assert!(wire.get("disk_ready").is_none());
        assert_eq!(wire["failure"]["code"], "no_compatible_implementation");
        assert_eq!(wire["failure"]["retrying"], false);
    }

    #[test]
    fn load_failure_keeps_disk_readiness_and_preparation_on_the_wire() {
        use crate::serving::preparation::{PreparationStage, PreparationProgress};
        let mut status = empty_status("@a/model".into(), ModelLifecycle::Failed, Some("native diagnostics".into()));
        let progress = PreparationProgress {
            stage: PreparationStage::Cached, resources_completed: 2, resources_total: Some(2),
            bytes_available: 100, bytes_total: Some(100), active_resources: vec![],
        };
        apply_preparation(&mut status, Some(progress), None, true);
        let wire = serde_json::to_value(status).unwrap();
        assert_eq!(wire["state"], "failed");
        assert_eq!(wire["disk_ready"], true);
        assert_eq!(wire["progress_pct"], 100);
        assert_eq!(wire["preparation"]["stage"], "cached");
        assert_eq!(wire["failure"]["stage"], "load");
        assert_eq!(wire["failure"]["code"], "predictor_load_failed");
    }

    /// The node's half of `control-plane/tests/protocol.rs`: the same
    /// descriptor JSON the plane's golden test emits must parse here.
    #[test]
    fn descriptor_devices_and_policy_parse() {
        let response: HeartbeatResponse = serde_json::from_value(json!({
            "models": [
                {
                    "tag": "@muna/qwen-embedding-8b",
                    "residency": "process",
                    "key": "muna_sk_qwen",
                    "devices": [2, 3],
                    "policy": { "value_per_gpu_s": 0.0042, "min_share": 0.05 }
                },
                { "tag": "@muna/nomic-embed-text", "residency": "disk" }
            ],
            "drain": false
        })).unwrap();
        let process = &response.models[0];
        assert_eq!(process.devices, Some(vec![2, 3]));
        assert_eq!(
            process.policy,
            Some(LeasePolicy { dedicated: false, value_per_gpu_s: 0.0042, min_share: 0.05 })
        );
        assert_eq!(response.models[1].devices, None);
        assert_eq!(response.models[1].policy, None);
    }

    /// `device_ids` and `build` serialize as the plane's golden sample
    /// expects, and are elided when absent.
    #[test]
    fn status_device_ids_and_build_serialize() {
        let loading = ModelStatus {
            scheduling: None,
            device_ids: Some(vec![6]),
            ..empty_status("@muna/gemma-4-26b".to_string(), ModelLifecycle::Loading, None)
        };
        assert_eq!(serde_json::to_value(&loading).unwrap(), json!({
            "tag": "@muna/gemma-4-26b",
            "state": "loading",
            "queue_depth": 0,
            "total_predictions": 0,
            "avg_latency_ms": 0.0,
            "load_time_ms": 0.0,
            "device_ids": [6]
        }));
        let ready = ModelStatus {
            scheduling: None,
            build: Some("9f2c41aa".to_string()),
            ..empty_status("@muna/x".to_string(), ModelLifecycle::Ready, None)
        };
        let value = serde_json::to_value(&ready).unwrap();
        assert_eq!(value["build"], json!("9f2c41aa"));
        assert!(value.get("device_ids").is_none());
    }

    #[test]
    fn deployment_fingerprint_is_reported_without_the_credential() {
        let key = "private-deployment-credential";
        let mut status = empty_status("@test/model".into(), ModelLifecycle::Cached, None);
        status.key_hash = Some(crate::client::key_hash(key));
        let body = serde_json::to_value(status).unwrap();
        assert_eq!(body["key_hash"], crate::client::key_hash(key));
        assert!(!body.to_string().contains(key));
    }

}
