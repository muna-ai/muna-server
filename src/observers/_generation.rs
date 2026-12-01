/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::{Observation, Outcome};
use serde::Serialize;
use serde_json::Value;
use std::time::Duration;

/// Shared result of observing either chat protocol. Usage and generation timing
/// describe the same output and are finalized by its protocol observer together.
#[derive(Debug, Serialize)]
pub struct GenerationObservation {
    pub protocol: &'static str,
    pub outcome: Outcome,
    pub input_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub ttft_ms: Option<f64>,
    pub first_output_ms: Option<f64>,
    pub last_output_ms: Option<f64>,
    pub content_chunks: u64,
    pub native_first_output_ms: Option<f64>,
    pub native_last_output_ms: Option<f64>,
    pub native_first_output_tokens: Option<u64>,
    pub native_last_output_tokens: Option<u64>,
    pub generation_tps: Option<f64>,
    pub tps_method: &'static str,
    pub backpressured: bool,
    pub multiple_choices: bool,
    pub finished: bool,
}

impl Observation for GenerationObservation {
    fn kind(&self) -> &'static str {
        "generation"
    }
}

/// Shared generation arithmetic and native checkpoints. Protocol observers
/// supply public output events; no prompt text or fragments are retained.
#[derive(Default)]
pub(super) struct Generation {
    first: Option<Duration>,
    last: Option<Duration>,
    chunks: u64,
    backpressured: bool,
    first_backpressured: bool,
    native: NativeGeneration,
    pub multiple_choices: bool,
    pub finished: bool,
}

impl Generation {
    pub fn content(&mut self, elapsed: Duration) {
        if self.first.is_none() {
            self.first_backpressured = self.backpressured;
        }
        self.first.get_or_insert(elapsed);
        self.last = Some(elapsed);
        self.chunks += 1;
    }

    pub fn backpressure(&mut self) {
        self.backpressured = true;
    }

    /// Raw predictor chunks carry token deltas and cumulative native latency in
    /// milliseconds. Capture these together, before an adapter strips usage or
    /// expands one native chunk into several public protocol events.
    pub fn prediction(&mut self, value: &Value, latency_ms: Option<f64>) {
        self.multiple_choices |= multiple_choices(value);
        self.native.observe(value, latency_ms);
    }

    pub fn finish(
        self,
        protocol: &'static str,
        outcome: Outcome,
        input_tokens: Option<u64>,
        cached_input_tokens: Option<u64>,
        output_tokens: Option<u64>,
    ) -> GenerationObservation {
        // Match the numerator to the native interval: the first commit has
        // already happened at its timestamp, so exclude its tokens as well.
        // Network buffering must never shorten the measured generation span.
        let generation_tps = self.native.tps(output_tokens).filter(|_| {
            self.chunks > 1
                && !self.backpressured
                && !self.multiple_choices
                && self.finished
                && outcome == Outcome::Completed
        });
        GenerationObservation {
            protocol,
            outcome,
            input_tokens,
            cached_input_tokens,
            output_tokens,
            ttft_ms: self
                .first
                .filter(|_| !self.multiple_choices && !self.first_backpressured)
                .map(ms),
            first_output_ms: self.first.map(ms),
            last_output_ms: self.last.map(ms),
            content_chunks: self.chunks,
            native_first_output_ms: self.native.first.map(|(latency, _)| latency),
            native_last_output_ms: self.native.last.map(|(latency, _)| latency),
            native_first_output_tokens: self.native.first.map(|(_, tokens)| tokens),
            native_last_output_tokens: self.native.last.map(|(_, tokens)| tokens),
            generation_tps,
            tps_method: "output_token_delta_over_native_content_span",
            backpressured: self.backpressured,
            multiple_choices: self.multiple_choices,
            finished: self.finished,
        }
    }
}

/// Numeric checkpoints only: no generated content or tool arguments survive
/// observation. Missing per-commit usage cannot be repaired by a final total.
#[derive(Default)]
struct NativeGeneration {
    first: Option<(f64, u64)>,
    last: Option<(f64, u64)>,
    previous_ms: Option<f64>,
    tokens: u64,
    invalid: bool,
}

impl NativeGeneration {
    fn observe(&mut self, value: &Value, latency_ms: Option<f64>) {
        let Some(latency) = latency_ms.filter(|ms| ms.is_finite() && *ms >= 0.0) else {
            self.invalid = true;
            return;
        };
        self.invalid |= self.previous_ms.is_some_and(|previous| latency < previous);
        self.previous_ms = Some(latency);
        let delta = value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64);
        if let Some(delta) = delta {
            let Some(total) = self.tokens.checked_add(delta) else {
                self.invalid = true;
                return;
            };
            self.tokens = total;
        }
        if content(value) {
            // A tokenless text flush has no reliable token/time pairing either.
            self.invalid |= !delta.is_some_and(|tokens| tokens > 0);
            self.first.get_or_insert((latency, self.tokens));
            self.last = Some((latency, self.tokens));
        }
    }

    fn tps(&self, output_tokens: Option<u64>) -> Option<f64> {
        if self.invalid || output_tokens != Some(self.tokens) {
            return None;
        }
        let (first_ms, first_tokens) = self.first?;
        let (last_ms, last_tokens) = self.last?;
        let tokens = last_tokens.checked_sub(first_tokens)?;
        let span_ms = last_ms - first_ms;
        let tps = tokens as f64 * 1000.0 / span_ms;
        (tokens > 0 && span_ms > 0.0 && tps.is_finite()).then_some(tps)
    }
}

pub(super) fn multiple_choices(value: &Value) -> bool {
    value["choices"].as_array().is_some_and(|choices| {
        choices.len() > 1
            || choices
                .iter()
                .any(|c| c["index"].as_u64().unwrap_or(0) != 0)
    })
}

pub(super) fn content(value: &Value) -> bool {
    value["choices"].as_array().is_some_and(|choices| {
        choices.iter().any(|choice| {
            let delta = &choice["delta"];
            ["content", "reasoning_content", "reasoning"]
                .iter()
                .any(|key| nonempty(&delta[*key]))
                || delta["tool_calls"].as_array().is_some_and(|calls| {
                    calls.iter().any(|call| {
                        nonempty(&call["function"]["name"])
                            || nonempty(&call["function"]["arguments"])
                    })
                })
                || nonempty(&delta["function_call"]["name"])
                || nonempty(&delta["function_call"]["arguments"])
        })
    })
}

pub(super) fn nonempty(value: &Value) -> bool {
    value.as_str().is_some_and(|s| !s.is_empty())
}
fn ms(value: Duration) -> f64 {
    value.as_secs_f64() * 1000.0
}
