/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! One writer for shared Corby weights. Dedicated tenancy remains independent.
use super::optimizer::Controller;
use super::performance::PerformanceMetric;
use super::registry::{ModelState, ReadyModel};
#[cfg(test)]
use crate::control::protocol::Scheduling;
use crate::control::protocol::SchedulingMode;
use crate::state::AppState;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{atomic::Ordering, Arc};
use std::time::{Duration, Instant};

fn metric(model: &ReadyModel) -> PerformanceMetric {
    if model.adapters.completions().is_ok() || model.adapters.messages().is_ok() {
        PerformanceMetric::OutputTokensPerSecond
    } else if model.adapters.transcriptions().is_ok() || model.adapters.speech().is_ok() {
        PerformanceMetric::AudioSecondsPerSecond
    } else if model.adapters.embeddings().is_ok() {
        PerformanceMetric::EmbeddingTokensPerSecond
    } else if model.adapters.images().is_ok() {
        PerformanceMetric::ImagesPerSecond
    } else {
        PerformanceMetric::JobsPerSecond
    }
}

/// Connected components, rather than independent per-device solvers: a TP group
/// has one atomic Corby weight and must not receive conflicting rank decisions.
fn components(devices: &[Vec<i32>]) -> Vec<Vec<usize>> {
    let mut unseen: HashSet<_> = (0..devices.len()).collect();
    let mut groups = Vec::new();
    while let Some(first) = unseen.iter().min().copied() {
        unseen.remove(&first);
        let mut group = vec![first];
        let mut cursor = 0;
        while cursor < group.len() {
            let i = group[cursor];
            let mut peers: Vec<_> = unseen
                .iter()
                .copied()
                .filter(|j| devices[i].iter().any(|d| devices[*j].contains(d)))
                .collect();
            peers.sort();
            for j in peers {
                unseen.remove(&j);
                group.push(j);
            }
            cursor += 1;
        }
        group.sort();
        groups.push(group);
    }
    groups
}

pub(crate) async fn run(state: Arc<AppState>) {
    let mut interval = tokio::time::interval(Duration::from_secs(1));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut controllers: HashMap<String, Controller> = HashMap::new();
    loop {
        tokio::select! { _=state.shutdown.cancelled()=>return, _=interval.tick()=>{} }
        let now = Instant::now();
        let stats = state.lease.stats();
        let mut models: BTreeMap<String, (Arc<ReadyModel>, Vec<i32>)> = BTreeMap::new();
        for (tag, model) in state.registry.snapshot() {
            if let ModelState::Ready(model) = model {
                let devices: Vec<_> = stats
                    .iter()
                    .filter(|s| s.label == tag)
                    .map(|s| s.device)
                    .collect();
                if !devices.is_empty() {
                    models.insert(tag, (model, devices));
                }
            }
        }
        let entries: Vec<_> = models.into_iter().collect();
        let devices: Vec<_> = entries.iter().map(|(_, (_, d))| d.clone()).collect();
        let mut seen = HashSet::new();
        for indices in components(&devices) {
            let tags: Vec<_> = indices.iter().map(|i| entries[*i].0.clone()).collect();
            let key = tags.join(",");
            seen.insert(key.clone());
            let settings: Vec<_> = tags
                .iter()
                .map(|tag| {
                    state
                        .scheduling
                        .get(tag)
                        .map(|s| s.clone())
                        .unwrap_or_default()
                })
                .collect();
            let dedicated = tags
                .iter()
                .any(|tag| state.policies.get(tag).is_some_and(|p| p.dedicated));
            let manual = settings.iter().any(|s| s.mode == SchedulingMode::Ratio);
            let fingerprint = indices
                .iter()
                .zip(&settings)
                .map(|(i, s)| {
                    format!(
                        "{}:{:?}:{:?}:{:?}:{}:{:?}",
                        entries[*i].0,
                        entries[*i].1 .0.loaded_at,
                        entries[*i].1 .0.build,
                        devices[*i],
                        s.revision,
                        s.mode
                    )
                })
                .collect::<Vec<_>>()
                .join("|");
            let controller = controllers
                .entry(key)
                .or_insert_with(|| Controller::new(fingerprint.clone(), tags.len(), now));
            if controller.fingerprint != fingerprint {
                *controller = Controller::new(fingerprint, tags.len(), now);
            }
            let metrics: Vec<_> = indices.iter().map(|i| metric(&entries[*i].1 .0)).collect();
            let busy: Vec<_> = indices
                .iter()
                .map(|i| {
                    let s = &entries[*i].1 .0.stats;
                    s.active_admissions.load(Ordering::Relaxed) > 0
                        || s.queue_depth.load(Ordering::Relaxed) > 0
                })
                .collect();
            let samples: Vec<_> = indices
                .iter()
                .zip(&metrics)
                .map(|(i, m)| {
                    entries[*i]
                        .1
                         .0
                        .stats
                        .performance
                        .measure_since(controller.since, *m)
                })
                .collect();
            if manual || dedicated {
                controller.weights = settings
                    .iter()
                    .map(|s| (s.ratio.unwrap_or(1.0) * 1000.0).round().max(1.0) as u32)
                    .collect();
                controller.incumbent = controller.weights.clone();
                controller.reason = if manual {
                    "operator ratio override pauses this sharing group"
                } else {
                    "dedicated tenancy; automatic shared-weight search paused"
                }
                .into();
            } else {
                controller.tick(now, &busy, &samples);
            }
            let mut changed = false;
            let mut success = true;
            for (n, i) in indices.iter().enumerate() {
                if stats
                    .iter()
                    .filter(|s| s.label == entries[*i].0)
                    .any(|s| s.weight != controller.weights[n])
                {
                    changed = true;
                    success &= state.lease.set_weight_on(
                        devices[*i][0],
                        &entries[*i].0,
                        controller.weights[n],
                    );
                }
            }
            if changed {
                // Start the epoch after every group update succeeded, never at
                // the first rank/model store in a partially applied allocation.
                controller.applied(Instant::now());
                if !success {
                    controller.pause(
                        Instant::now(),
                        "weight update failed; restoring incumbent on next tick",
                    );
                }
                tracing::info!(?tags, weights=?controller.weights, epoch=controller.epoch, reason=%controller.reason,"Corby allocation epoch");
            }
            for (n, tag) in tags.iter().enumerate() {
                let mut report = controller.report(
                    n,
                    settings[n].revision,
                    &tags,
                    metrics[n],
                    entries[indices[n]]
                        .1
                         .0
                        .stats
                        .performance
                        .measure_since(controller.since, metrics[n]),
                );
                if manual || dedicated {
                    report.mode = if manual { "ratio" } else { "dedicated" };
                    report.phase = "paused";
                }
                state.optimizer_reports.insert(tag.clone(), report);
            }
        }
        controllers.retain(|key, _| seen.contains(key));
        let alive: HashSet<_> = entries.iter().map(|e| e.0.as_str()).collect();
        state
            .optimizer_reports
            .retain(|tag, _| alive.contains(tag.as_str()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tp_connects_sharing_groups_without_duplicate_votes() {
        assert_eq!(
            components(&[vec![0, 1], vec![0], vec![1], vec![2]]),
            vec![vec![0, 1, 2], vec![3]]
        );
    }
    #[test]
    fn unspecified_ratios_use_node_default_one() {
        let policies = [
            Scheduling::default(),
            Scheduling {
                mode: SchedulingMode::Ratio,
                ratio: Some(4.0),
                ..Default::default()
            },
            Scheduling::default(),
        ];
        assert_eq!(
            policies
                .iter()
                .map(|s| s.ratio.unwrap_or(1.0))
                .collect::<Vec<_>>(),
            vec![1.0, 4.0, 1.0]
        );
    }
}
