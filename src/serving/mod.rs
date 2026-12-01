/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Prediction serving: model lifecycle (registry), batching-aware dispatch,
//! blocking FFI execution, and per-model stats. A request first goes through
//! the registry (ensure the model is loaded), then the dispatcher (apply the
//! model's batch plan), which executes through `predict`.

pub(crate) mod adapters;
pub(crate) mod batch;
pub(crate) mod cache;
pub(crate) mod dispatch;
pub(crate) mod downloads;
pub(crate) mod lease;
pub(crate) mod lease_weights;
mod load_gates;
pub(crate) mod performance;
pub(crate) mod optimizer;
pub(crate) mod predict;
pub(crate) mod preparation;
pub(crate) mod prepared;
pub(crate) mod registry;
pub(crate) mod remote_images;
pub(crate) mod stats;
