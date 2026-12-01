/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Isolate GPU load-time memory deltas without serializing independent GPUs.
use dashmap::DashMap;
use std::sync::Arc;
use tokio::sync::{Mutex, OwnedMutexGuard, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock};

#[derive(Default)]
pub(crate) struct LoadGates {
    topology: Arc<RwLock<()>>,
    devices: DashMap<u32, Arc<Mutex<()>>>,
}

pub(crate) enum LoadGuard {
    Unknown {
        _topology: OwnedRwLockWriteGuard<()>,
    },
    Assigned {
        _devices: Vec<OwnedMutexGuard<()>>,
        _topology: OwnedRwLockReadGuard<()>,
    },
}

impl LoadGates {
    pub async fn enter(&self, devices: Option<&[u32]>) -> LoadGuard {
        let Some(devices) = devices else {
            return LoadGuard::Unknown {
                _topology: self.topology.clone().write_owned().await,
            };
        };
        let topology = self.topology.clone().read_owned().await;
        let mut devices = devices.to_vec();
        devices.sort();
        devices.dedup();
        let mut guards = Vec::new();
        for id in devices {
            let gate = self.devices.entry(id).or_default().clone();
            guards.push(gate.lock_owned().await);
        }
        LoadGuard::Assigned {
            _devices: guards,
            _topology: topology,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[tokio::test]
    async fn overlapping_gpu_loads_wait_but_independent_devices_do_not() {
        let gates = Arc::new(LoadGates::default());
        let _first = gates.enter(Some(&[0, 1])).await;
        let _independent =
            tokio::time::timeout(Duration::from_millis(100), gates.enter(Some(&[2])))
                .await
                .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(20), gates.enter(Some(&[1])))
                .await
                .is_err()
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(20), gates.enter(None))
                .await
                .is_err()
        );
        drop(_first);
        let _overlap =
            tokio::time::timeout(Duration::from_millis(100), gates.enter(Some(&[1, 0, 1])))
                .await
                .unwrap();
    }
}
