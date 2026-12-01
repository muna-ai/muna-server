/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::{Observation, Observer, Outcome};
use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

#[derive(Default)]
pub struct OpenAITranscriptionsObserver {
    observation: TranscriptionObservation,
}

#[derive(Default, Serialize)]
pub struct TranscriptionObservation {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub duration_seconds: Option<f64>,
}

impl Observation for TranscriptionObservation {
    fn kind(&self) -> &'static str {
        "transcription"
    }
}

impl Observer<Value> for OpenAITranscriptionsObserver {
    type Observation = TranscriptionObservation;

    fn observe(mut self, value: &Value, _: Duration) -> Self {
        let usage = &value["usage"];
        match usage["type"].as_str() {
            Some("duration") => {
                self.observation.duration_seconds = usage["seconds"]
                    .as_f64()
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .or(self.observation.duration_seconds)
            }
            Some("tokens") => {
                self.observation.input_tokens = usage["input_tokens"]
                    .as_u64()
                    .or(self.observation.input_tokens);
                self.observation.output_tokens = usage["output_tokens"]
                    .as_u64()
                    .or(self.observation.output_tokens);
            }
            _ => {}
        }
        self
    }

    fn finish(self, _: Duration, _: Outcome) -> TranscriptionObservation {
        self.observation
    }
}
