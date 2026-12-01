/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::_generation::{content, multiple_choices, Generation};
use super::{GenerationObservation, Observer, Outcome};
use serde_json::Value;
use std::time::Duration;

pub struct OpenAICompletionObserver {
    streaming: bool,
    native_deltas: bool,
    generation: Generation,
    input_tokens: Option<u64>,
    cached_input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

impl OpenAICompletionObserver {
    pub fn new(streaming: bool) -> Self {
        Self {
            streaming,
            native_deltas: false,
            generation: Generation::default(),
            input_tokens: None,
            cached_input_tokens: None,
            output_tokens: None,
        }
    }

    /// Predictor chat outputs report token deltas, while the public adapter
    /// emits accumulated usage. Cache details are snapshots in both cases.
    pub(crate) fn native(streaming: bool) -> Self {
        Self {
            native_deltas: streaming,
            ..Self::new(streaming)
        }
    }

    pub fn backpressure(&mut self) {
        self.generation.backpressure();
    }

    pub(crate) fn observe_prediction(mut self, value: &Value, latency_ms: Option<f64>) -> Self {
        if self.streaming {
            self.generation.prediction(value, latency_ms);
        }
        self
    }
}

impl Observer<Value> for OpenAICompletionObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, value: &Value, elapsed: Duration) -> Self {
        if let Some(usage) = value.get("usage") {
            let input = usage["prompt_tokens"].as_u64();
            let output = usage["completion_tokens"].as_u64();
            if self.native_deltas {
                if let Some(input) = input {
                    self.input_tokens = self.input_tokens.unwrap_or(0).checked_add(input);
                }
                if let Some(output) = output {
                    self.output_tokens = self.output_tokens.unwrap_or(0).checked_add(output);
                }
            } else {
                self.input_tokens = input.or(self.input_tokens);
                self.output_tokens = output.or(self.output_tokens);
            }
            self.cached_input_tokens = usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .or(self.cached_input_tokens);
        }
        // Unary completion reveals end time, not first-token time.
        if !self.streaming {
            return self;
        }
        if let Some(choices) = value["choices"].as_array() {
            self.generation.multiple_choices |= multiple_choices(value);
            self.generation.finished |= choices.iter().any(|choice| {
                choice
                    .get("finish_reason")
                    .is_some_and(|reason| !reason.is_null())
            });
            if content(value) {
                self.generation.content(elapsed);
            }
        }
        self
    }

    fn finish(self, _: Duration, outcome: Outcome) -> GenerationObservation {
        self.generation.finish(
            "openai",
            outcome,
            self.input_tokens,
            self.cached_input_tokens,
            self.output_tokens,
        )
    }
}
