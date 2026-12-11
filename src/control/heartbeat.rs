/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Control-plane heartbeat loop.
//!
//! Every `heartbeat_interval` or immediately when reported state changes
//! (`NotificationCenter::status`), POST the full `NodeStatus` (per-model
//! state, GPU metrics) to `{control}/v1/nodes/{node_id}/heartbeat`. The
//! response is a declarative list of goal descriptors (tag, residency
//! `process` | `disk` | `none`, optional download key); the node diffs it
//! against its own actual state and walks the warmth ladder locally. An
//! absent tag means "no opinion", so an empty response (also the
//! parse-failure default) is a guaranteed no-op.

use std::sync::Arc;

use tokio::sync::watch;

use crate::control::protocol::{HeartbeatResponse, HeartbeatVersion, ModelDescriptor, NodeStatus, Residency};
use crate::serving::cache::CachePriority;
use crate::state::AppState;

pub(crate) async fn run(state: Arc<AppState>) {
    let node = state.mode.node().expect("heartbeat requires node context");
    let url = format!(
        "{}/v1/nodes/{}/heartbeat",
        node.control_plane_url.trim_end_matches('/'),
        node.node_id
    );
    let token = std::env::var("MUNA_SERVER_TOKEN").ok();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .expect("failed to build heartbeat client");
    let cache = state.cache_path.clone();
    let session = match tokio::task::spawn_blocking(move || super::session::next(&cache)).await {
        Ok(Ok(session)) => session,
        result => {
            tracing::error!(?result, "cannot allocate heartbeat session; refusing unsequenced reports");
            return;
        }
    };
    let (goals, updates) = watch::channel(None);
    // Goal application can wait for an engine to unload. Keep reporting state
    // throughout that wait; applies remain serialized and are never cancelled.
    tokio::join!(
        async {
            if let Some(events) = &state.load_events {
                events.clone().run(&state.shutdown).await;
            }
        },
        report(&state, &client, &url, token.as_deref(), session, goals),
        reconcile(&state, updates)
    );
}

async fn report(
    state: &Arc<AppState>,
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    session: u64,
    goals: watch::Sender<Option<HeartbeatResponse>>
) {
    use super::reporting::{self, Report};

    let mut version = HeartbeatVersion { session, sequence: 0 };
    let mut interval = tokio::time::interval(state.mode.node().unwrap().heartbeat_interval);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    'reporting: loop {
        tokio::select! {
            biased;
            _ = state.shutdown.cancelled() => break,
            _ = state.notifications.status.notified() => {},
            _ = interval.tick() => {},
        }
        loop {
            version.sequence += 1;
            let request = request(state, client, url, token, version);
            match reporting::exchange(request, version, &state.notifications.status, &state.shutdown).await {
                // The previous HTTP request is dropped. Its server-side work
                // may survive, so the plane must also reject stale versions.
                Report::Changed => continue,
                Report::Stopped => break 'reporting,
                Report::Complete(response) => {
                    if let Some(response) = response {
                        if let Some(events) = &state.load_events {
                            events.acknowledge(&response.event_acks);
                        }
                        // Fence admission even if the previous reconciliation
                        // is still waiting for a native operation to finish.
                        if !state.shutdown.is_cancelled() {
                            let begin_drain = response.drain && !state.is_draining();
                            state.set_draining(response.drain);
                            if begin_drain {
                                let state = state.clone();
                                tokio::spawn(async move { retire_all(&state).await; });
                            }
                        }
                        goals.send_replace(Some(response));
                    }
                    break;
                }
            }
        }
    }
    // Shutdown has already cancelled the token, so send this final draining
    // snapshot directly. Never apply its response or start new loads.
    version.sequence += 1;
    let _ = reporting::send(request(state, client, url, token, version), version).await;
}

fn request(
    state: &AppState,
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    version: HeartbeatVersion
) -> reqwest::RequestBuilder {
    state.cache.disk_changed();
    let mut payload = NodeStatus::collect(state);
    payload.heartbeat = version;
    let mut request = client.post(url).json(&payload);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    request
}

async fn reconcile(
    state: &Arc<AppState>,
    mut updates: watch::Receiver<Option<HeartbeatResponse>>
) {
    loop {
        tokio::select! {
            biased;
            _ = state.shutdown.cancelled() => break,
            changed = updates.changed() => if changed.is_err() { break; },
        }
        // Keep only the newest completed response while a previous apply waits.
        let response = updates.borrow_and_update().clone();
        if let Some(response) = response {
            if state.shutdown.is_cancelled() { break; }
            apply(state, response).await;
        }
    }
}

/// Diff the goal residency map against local state. Every arm is
/// idempotent, so re-applying the same goal each beat is free.
async fn apply(state: &Arc<AppState>, reconcile: HeartbeatResponse) {
    let wildcard = reconcile.models.iter().any(|goal| goal.tag == "*");
    if wildcard && (reconcile.models.len() != 1 ||
        !matches!(reconcile.models[0].residency, Residency::None)) {
        tracing::error!("invalid wildcard residency goal: only a single '*:none' directive is supported");
        return;
    }
    if reconcile.drain { state.set_draining(true); }
    if reconcile.drain || wildcard {
        retire_all(state).await;
        return;
    }
    // A newer response may already have fenced this older application.
    if state.is_draining() || state.shutdown.is_cancelled() { return; }
    // Fence all superseded engines before waiting for any one drain. Status
    // collection remains independent and reports each old attempt's own hash.
    let changed: Vec<_> = reconcile.models.iter().filter(|descriptor| {
        let old = state.keys.get(&descriptor.tag).map(|key| key.value().clone());
        old != descriptor.key
    }).collect();
    for descriptor in &changed {
        state.registry.retire(&descriptor.tag);
        state.dispatcher.remove(&descriptor.tag);
    }
    for descriptor in &changed {
        if !state.registry.unload(&descriptor.tag).await { return; }
        state.cache.forget(&descriptor.tag);
    }
    state.lease.retain_reservations(|tag| state.registry.devices(tag).is_some());
    let mut rejected = std::collections::HashSet::new();
    for descriptor in &reconcile.models {
        if !matches!(descriptor.residency, Residency::Process) || !state.registry.serves(&descriptor.tag) {
            continue;
        }
        let Some(devices) = descriptor.devices.as_deref().filter(|ids| !ids.is_empty() && valid_devices(Some(ids))) else { continue; };
        let dedicated = descriptor.policy.is_some_and(|policy| policy.dedicated);
        let current = state.registry.devices(&descriptor.tag);
        let resident = current.is_some();
        // Retire a moved assignment first; its old reservation cannot be
        // replaced until native work and the old engine have drained.
        if current.as_ref().is_some_and(|ids| ids.as_deref() != Some(devices)) {
            continue;
        }
        // Validate existing peers before loading the dedicated owner. Unknown
        // loading engines are not evidence of cooperative lease support.
        let incompatible_peer = dedicated && state.registry.snapshot().iter().any(|(tag, model)| {
            if tag == &descriptor.tag { return false; }
            match model {
                crate::serving::registry::ModelState::Loading { devices: Some(ids), .. } => ids.iter().any(|id| devices.contains(id)),
                crate::serving::registry::ModelState::Ready(model) => model.devices.as_ref().is_some_and(|ids|
                    ids.iter().any(|id| devices.contains(id)) && !state.lease.supports(tag, ids)),
                _ => false,
            }
        });
        // Unverified new engines must not warm up on a live dedicated GPU.
        // Preload shared peers before admitting its dedicated owner.
        if incompatible_peer || (!dedicated && !resident && state.lease.protected(devices)) ||
            (dedicated && !state.lease.reserve_dedicated(&descriptor.tag, devices)) {
            tracing::error!(tag = %descriptor.tag, "process goal rejected: dedicated reservation or unsupported lease peer");
            rejected.insert(descriptor.tag.clone());
        }
    }
    // Recheck after all dedicated reservations are known; descriptor order
    // must not admit an unverified new shared engine in the same heartbeat.
    for descriptor in &reconcile.models {
        if matches!(descriptor.residency, Residency::Process) &&
            !descriptor.policy.is_some_and(|policy| policy.dedicated) &&
            state.registry.devices(&descriptor.tag).is_none() &&
            descriptor.devices.as_ref().is_some_and(|ids| state.lease.protected(ids)) {
            rejected.insert(descriptor.tag.clone());
        }
    }
    // Store download credentials and device assignments BEFORE acting on
    // residency: the registry loader and cache downloader read them when
    // the directives below trigger a load. Devices and policy mirror the
    // descriptor exactly (absent clears), since both are per-beat goals.
    for descriptor in &reconcile.models {
        let tag = &descriptor.tag;
        if let Some(setting) = &descriptor.scheduling {
            if setting.validate() {
                state.scheduling.entry(tag.clone()).and_modify(|current| {
                    if setting.revision > current.revision { *current = setting.clone(); }
                }).or_insert_with(|| setting.clone());
            } else {
                tracing::warn!(%tag, "ignoring invalid scheduling descriptor");
            }
        }
        if let Some(key) = &descriptor.key {
            state.keys.insert(tag.clone(), key.clone());
        } else {
            state.keys.remove(tag);
        }
        if let Some(devices) = &descriptor.devices {
            state.devices.insert(tag.clone(), devices.clone());
        } else {
            state.devices.remove(tag);
        }
        if let Some(policy) = descriptor.policy {
            state.policies.insert(tag.clone(), policy);
        } else {
            state.policies.remove(tag);
        }
    }
    for descriptor in urgent_first(&reconcile.models) {
        if state.shutdown.is_cancelled() || state.is_draining() {
            return;
        }
        let tag = &descriptor.tag;
        if rejected.contains(tag) {
            continue;
        }
        if let Some(model) = state.registry.ready(tag) {
            let dedicated = descriptor.policy.is_some_and(|policy| policy.dedicated);
            if model.lease.as_ref().is_some_and(|lease| lease.dedicated != dedicated) {
                state.dispatcher.remove(tag);
                state.registry.unload(tag).await;
                continue;
            }
        }
        if matches!(descriptor.residency, Residency::Process) && !valid_devices(descriptor.devices.as_deref()) {
            tracing::error!(tag = %tag, "process goal requires an explicit device list with distinct valid GPU IDs (empty for CPU)");
            state.dispatcher.remove(tag);
            state.registry.unload(tag).await;
            continue;
        }
        // A residency goal for a tag outside the pinned set (`--models`) is
        // a control-plane misconfiguration: neither loaded nor cached.
        if !state.registry.serves(tag) {
            if !matches!(descriptor.residency, Residency::None) {
                tracing::warn!(
                    tag = %tag,
                    "residency goal ignored: tag is not in this server's --models set"
                );
            }
            continue;
        }
        match descriptor.residency {
            Residency::Process => {
                // One predictor per process, so moving a model to other
                // devices means unload then reload. A `Loading` engine
                // defers the unload to its load task; the slot then clears
                // and the next beat reloads on the new devices.
                if let Some(current) = state.registry.devices(tag) {
                    if current != descriptor.devices {
                        tracing::info!(
                            tag = %tag,
                            from = ?current,
                            to = ?descriptor.devices,
                            "device assignment changed; reloading"
                        );
                        state.dispatcher.remove(tag);
                        state.registry.unload(tag).await;
                        continue;
                    }
                }
                // Promote queued files before scheduling background preparations.
                // Process residency also tracks the cached tier for demotion;
                // both paths share one preparation and resource queue.
                state.registry.warm_reconcile(tag);
                state.cache.ensure_cached(tag, CachePriority::Immediate);
            }
            Residency::Disk => {
                // Demote: engine out (idempotent no-op when not loaded),
                // resources on disk. Individual prefetch files queue behind
                // resources needed by process-tier models.
                state.dispatcher.remove(tag);
                if !state.registry.unload(tag).await { continue; }
                if state.shutdown.is_cancelled() || state.is_draining() {
                    return;
                }
                state.cache.ensure_cached(tag, cache_priority(descriptor));
            }
            Residency::None => {
                // Retirement only drops logical residency. Content-addressed
                // resources remain available for a future deployment.
                state.dispatcher.remove(tag);
                if !state.registry.unload(tag).await { continue; }
                state.cache.forget(tag);
                state.keys.remove(tag);
                state.devices.remove(tag);
                state.policies.remove(tag);
            }
        }
    }
}

/// Retire every engine before waiting for any one of them. Dropping logical
/// cache entries cancels staging, but preserves content-addressed files on disk.
pub(crate) async fn retire_all(state: &Arc<AppState>) {
    let mut tags: std::collections::HashSet<_> = state.registry.snapshot().into_iter()
        .map(|(tag, _)| tag).collect();
    tags.extend(state.cache.snapshot().into_iter().map(|(tag, _)| tag));
    tags.extend(state.keys.iter().map(|entry| entry.key().clone()));
    for tag in &tags {
        state.registry.retire(tag);
        state.dispatcher.remove(tag);
        state.cache.forget(tag);
    }
    futures_util::future::join_all(tags.iter().map(|tag| async move {
        if state.registry.unload(tag).await {
            state.keys.remove(tag);
            state.devices.remove(tag);
            state.policies.remove(tag);
        }
    })).await;
    state.lease.retain_reservations(|tag| state.registry.devices(tag).is_some());
}

fn valid_devices(devices: Option<&[u32]>) -> bool {
    let Some(devices) = devices else { return false; };
    devices.iter().all(|id| *id <= i32::MAX as u32) &&
        devices.iter().copied().collect::<std::collections::HashSet<_>>().len() == devices.len()
}

/// Apply inference-driven goals before deployment and background preparation.
///
/// Queue promotion is synchronous, before lower-priority preparations are
/// scheduled later in this reconcile pass.
/// Stable within each group.
fn urgent_first(models: &[ModelDescriptor]) -> impl Iterator<Item = &ModelDescriptor> {
    let (urgent, rest): (Vec<_>, Vec<_>) = models
        .iter()
        .partition(|descriptor| cache_priority(descriptor) == CachePriority::Immediate);
    urgent.into_iter().chain(rest)
}

fn cache_priority(descriptor: &ModelDescriptor) -> CachePriority {
    if descriptor.residency == Residency::Process || descriptor.inference_pending {
        CachePriority::Immediate
    } else if descriptor.deployment_pending {
        CachePriority::Deployment
    } else {
        CachePriority::Prefetch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(tag: &str, residency: Residency) -> ModelDescriptor {
        ModelDescriptor {
            scheduling: None,
            tag: tag.to_string(),
            residency,
            inference_pending: false,
            deployment_pending: false,
            key: None,
            devices: None,
            policy: None
        }
    }

    #[tokio::test]
    async fn empty_goals_are_noop_and_wildcards_only_allow_retirement() {
        let _serial = crate::serving::lease::RUNTIME_TEST_LOCK.lock().unwrap();
        let state = Arc::new(AppState::new(None, crate::state::ServerMode::Standalone).unwrap());
        state.keys.insert("@test/local".into(), "key".into());
        apply(&state, HeartbeatResponse::default()).await;
        assert!(state.keys.contains_key("@test/local"));
        for residency in [Residency::Process, Residency::Disk] {
            apply(&state, HeartbeatResponse { models: vec![descriptor("*", residency)], ..Default::default() }).await;
            assert!(state.registry.snapshot().is_empty());
            assert!(state.cache.snapshot().is_empty());
        }
        apply(&state, HeartbeatResponse { drain: true, models: vec![descriptor("*", Residency::None)], ..Default::default() }).await;
        assert!(state.is_draining());
        assert!(!state.shutdown.is_cancelled(), "managed draining must keep reporting");
        let mut process = descriptor("@test/new", Residency::Process);
        process.devices = Some(vec![]);
        apply(&state, HeartbeatResponse { models: vec![process], ..Default::default() }).await;
        assert!(state.registry.snapshot().is_empty());
        state.lease.shutdown().unwrap();
    }

    #[test]
    fn process_directives_are_applied_first() {
        // The plane listed a disk-tier prefetch ahead of the process-tier
        // load; the load must still be applied first so its gate guard
        // exists before the prefetch is spawned.
        let models = vec![
            descriptor("@a/flux", Residency::Disk),
            descriptor("@a/gemma", Residency::Process),
            descriptor("@a/old", Residency::None),
            descriptor("@a/qwen", Residency::Process),
        ];
        let tags: Vec<&str> = urgent_first(&models).map(|d| d.tag.as_str()).collect();
        assert_eq!(tags, vec!["@a/gemma", "@a/qwen", "@a/flux", "@a/old"]);
    }

    #[test]
    fn inference_demand_promotes_disk_downloads_without_process_residency() {
        let mut model = descriptor("@a/downloading", Residency::Disk);
        model.deployment_pending = true;
        assert_eq!(cache_priority(&model), CachePriority::Deployment);
        model.inference_pending = true;
        assert_eq!(cache_priority(&model), CachePriority::Immediate);
        assert!(matches!(model.residency, Residency::Disk));
        assert!(model.devices.is_none());
        let models = [descriptor("@a/background", Residency::Disk), model];
        assert_eq!(urgent_first(&models).next().unwrap().tag, "@a/downloading");
        let mut model = models[1].clone();
        model.inference_pending = false;
        assert_eq!(cache_priority(&model), CachePriority::Deployment);
        model.deployment_pending = false;
        assert_eq!(cache_priority(&model), CachePriority::Prefetch);
    }
    #[test]
    fn process_devices_must_be_explicit_and_distinct() {
        assert!(!valid_devices(None));
        assert!(valid_devices(Some(&[])));
        assert!(!valid_devices(Some(&[0, 0])));
        assert!(!valid_devices(Some(&[u32::MAX])));
        assert!(valid_devices(Some(&[2, 0])));
    }

    #[tokio::test]
    async fn shutdown_cannot_be_undrained_by_a_pending_goal_response() {
        let _serial = crate::serving::lease::RUNTIME_TEST_LOCK.lock().unwrap();
        let state = Arc::new(AppState::new(None, crate::state::ServerMode::Standalone).unwrap());
        state.set_draining(true);
        state.shutdown.cancel();
        apply(&state, HeartbeatResponse { drain: false, ..Default::default() }).await;
        assert!(state.is_draining());
        assert!(state.registry.snapshot().is_empty());
        state.lease.shutdown().unwrap();
    }

}
