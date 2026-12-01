/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::_generation::{nonempty, Generation};
use super::{GenerationObservation, Observer, Outcome};
use serde_json::Value;
use std::time::Duration;

pub struct AnthropicMessagesObserver {
    streaming: bool,
    generation: Generation,
    input_tokens: Option<u64>,
    cache_read: Option<u64>,
    cache_creation: Option<u64>,
    output_tokens: Option<u64>,
}

impl AnthropicMessagesObserver {
    pub fn new(streaming: bool) -> Self {
        Self {
            streaming,
            generation: Generation::default(),
            input_tokens: None,
            cache_read: None,
            cache_creation: None,
            output_tokens: None,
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

impl Observer<Value> for AnthropicMessagesObserver {
    type Observation = GenerationObservation;

    fn observe(mut self, value: &Value, elapsed: Duration) -> Self {
        // Start carries input usage; delta carries cumulative output usage.
        // Missing fields must not erase earlier snapshots, including zeroes.
        let usage = value
            .pointer("/message/usage")
            .or_else(|| value.get("usage"));
        if let Some(usage) = usage {
            self.input_tokens = usage["input_tokens"].as_u64().or(self.input_tokens);
            self.cache_read = usage["cache_read_input_tokens"]
                .as_u64()
                .or(self.cache_read);
            self.cache_creation = usage["cache_creation_input_tokens"]
                .as_u64()
                .or(self.cache_creation);
            self.output_tokens = usage["output_tokens"].as_u64().or(self.output_tokens);
        }
        if !self.streaming {
            return self;
        }
        self.generation.finished |= value["type"] == "message_stop"
            || value
                .pointer("/delta/stop_reason")
                .is_some_and(|reason| !reason.is_null());
        let content = match value["type"].as_str() {
            Some("content_block_start") => {
                let block = &value["content_block"];
                nonempty(&block["text"])
                    || nonempty(&block["thinking"])
                    || (block["type"] == "tool_use" && nonempty(&block["name"]))
            }
            Some("content_block_delta") => {
                let delta = &value["delta"];
                match delta["type"].as_str() {
                    Some("text_delta") => nonempty(&delta["text"]),
                    Some("thinking_delta") => nonempty(&delta["thinking"]),
                    Some("input_json_delta") => nonempty(&delta["partial_json"]),
                    _ => false,
                }
            }
            _ => false,
        };
        if content {
            self.generation.content(elapsed);
        }
        self
    }

    fn finish(self, _: Duration, outcome: Outcome) -> GenerationObservation {
        // Anthropic's input field excludes cache reads and cache creation.
        let input = self
            .input_tokens
            .and_then(|input| input.checked_add(self.cache_read.unwrap_or(0)))
            .and_then(|input| input.checked_add(self.cache_creation.unwrap_or(0)));
        self.generation.finish(
            "anthropic",
            outcome,
            input,
            self.cache_read,
            self.output_tokens,
        )
    }
}
