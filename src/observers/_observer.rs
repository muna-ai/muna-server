/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use serde::Serialize;
use std::time::Duration;

/// A fold over any input type, including raw predictions or adapted chunks.
pub trait Observer<T>: Sized {
    type Observation: Observation;

    fn observe(self, value: &T, elapsed: Duration) -> Self;
    fn finish(self, elapsed: Duration, outcome: Outcome) -> Self::Observation;
}

/// Each result is persisted independently, once per request and observer kind.
pub trait Observation: Serialize {
    fn kind(&self) -> &'static str;
    fn version(&self) -> i16 {
        1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    Failed,
    Incomplete,
}
