/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Host-owned Corby scheduler and discardable allocator. Predictors reach
//! both as the process defaults through the Corby client and register under
//! their predictor tag; the host only observes which models attached and
//! applies the control plane's per-tag objectives.

use std::collections::HashMap;
use std::sync::Mutex;

use corby::{Allocator, ClientInfo, Objective, Scheduler};

use crate::platform::default_corby_host_memory_bytes;

pub(crate) struct CorbyHost {
    scheduler: Mutex<Option<Scheduler>>,
    allocator: Mutex<Option<Allocator>>,
    objectives: Mutex<HashMap<String, Vec<Objective>>>,
}

impl CorbyHost {

    pub(crate) fn new() -> Result<Self, String> {
        let host_memory_limit_bytes = match std::env::var("MUNA_CORBY_HOST_MEMORY_LIMIT_BYTES") {
            Ok(value) => value.parse::<u64>().map_err(|e| {
                format!("invalid MUNA_CORBY_HOST_MEMORY_LIMIT_BYTES: {e}")
            })?,
            Err(std::env::VarError::NotPresent) => default_corby_host_memory_bytes(),
            Err(e) => return Err(format!("invalid MUNA_CORBY_HOST_MEMORY_LIMIT_BYTES: {e}")),
        };
        // Without host headroom, models keep their state in device memory.
        let allocator = match host_memory_limit_bytes {
            0 => None,
            limit => {
                let allocator = Allocator::new(limit)
                    .map_err(|e| format!("failed to create Corby allocator: {e}"))?;
                allocator
                    .set_default()
                    .map_err(|e| format!("failed to install Corby allocator: {e}"))?;
                Some(allocator)
            }
        };
        let scheduler = Scheduler::new(&[])
            .map_err(|e| format!("failed to create Corby scheduler: {e}"))?;
        scheduler
            .set_default()
            .map_err(|e| format!("failed to install Corby scheduler: {e}"))?;
        Ok(Self {
            scheduler: Mutex::new(Some(scheduler)),
            allocator: Mutex::new(allocator),
            objectives: Mutex::new(HashMap::new()),
        })
    }

    /// Release the scheduler and allocator once every predictor is deleted.
    /// A handle that native code still uses is left alive for the process.
    pub(crate) fn shutdown(&self) -> Result<(), String> {
        let mut errors = Vec::new();
        if let Some(scheduler) = self.scheduler.lock().unwrap().take() {
            if let Err(error) = Scheduler::unset_default()
                .and_then(|()| scheduler.release().map_err(|(_, error)| error))
            {
                errors.push(format!("scheduler: {error}"));
            }
        }
        if let Some(allocator) = self.allocator.lock().unwrap().take() {
            if let Err(error) = Allocator::unset_default()
                .and_then(|()| allocator.release().map_err(|(_, error)| error))
            {
                errors.push(format!("allocator: {error}"));
            }
        }
        if errors.is_empty() { Ok(()) } else { Err(errors.join("; ")) }
    }

    /// Models attached to the scheduler, in attach order.
    pub(crate) fn clients(&self) -> Vec<ClientInfo> {
        let scheduler = self.scheduler.lock().unwrap();
        let Some(scheduler) = scheduler.as_ref() else {
            return Vec::new();
        };
        scheduler.clients().unwrap_or_else(|error| {
            tracing::warn!(%error, "cannot list Corby clients");
            Vec::new()
        })
    }

    /// Apply a tag's objectives. They persist in the scheduler for models
    /// that attach later, so the goal is applied whether or not it is loaded.
    pub(crate) fn set_objectives(
        &self,
        label: &str,
        objectives: &[Objective]
    ) {
        let mut applied = self.objectives.lock().unwrap();
        if applied.get(label).map_or(objectives.is_empty(), |current| current == objectives) {
            return;
        }
        let scheduler = self.scheduler.lock().unwrap();
        let Some(scheduler) = scheduler.as_ref() else {
            return;
        };
        match scheduler.set_objectives(label, objectives) {
            Ok(()) => {
                tracing::info!(%label, ?objectives, "applied Corby objectives");
                if objectives.is_empty() {
                    applied.remove(label);
                } else {
                    applied.insert(label.to_owned(), objectives.to_vec());
                }
            }
            Err(error) => tracing::warn!(%label, ?objectives, %error, "Corby rejected objectives"),
        }
    }
}

#[cfg(test)]
pub(crate) static RUNTIME_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_installs_defaults_and_applies_objectives() {
        let _serial = RUNTIME_TEST_LOCK.lock().unwrap();
        let host = CorbyHost::new().unwrap();
        assert!(host.clients().is_empty());
        host.set_objectives("@a/model", &[Objective::Rate(30.0)]);
        assert_eq!(
            host.objectives.lock().unwrap().get("@a/model"),
            Some(&vec![Objective::Rate(30.0)])
        );
        host.set_objectives("@a/model", &[Objective::Completion(1.0)]);
        assert_eq!(
            host.objectives.lock().unwrap().get("@a/model"),
            Some(&vec![Objective::Rate(30.0)])
        );
        host.set_objectives("@a/model", &[]);
        assert!(host.objectives.lock().unwrap().is_empty());
        host.shutdown().unwrap();
    }
}
