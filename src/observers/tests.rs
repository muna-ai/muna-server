/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use super::*;
use serde_json::{json, Value};
use std::time::Duration;

fn at(ms: u64) -> Duration {
    Duration::from_millis(ms)
}
fn chunk(delta: Value) -> Value {
    json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}]})
}
fn commit(tokens: u64, finished: bool) -> Value {
    json!({"choices":[{"index":0,"delta":{"content":"generated"},
        "finish_reason":if finished { json!("stop") } else { Value::Null }}],
        "usage":{"completion_tokens":tokens}})
}

#[test]
fn adapted_chat_measures_ttft_but_needs_native_samples_for_tps() {
    let result = OpenAICompletionObserver::new(true)
        .observe(&chunk(json!({"role":"assistant", "content":""})), at(10))
        .observe(
            &chunk(json!({"reasoning_content":"private reasoning"})),
            at(100),
        )
        // One speculative commit contains several tokens; its text is not retained.
        .observe(
            &chunk(json!({"content":"five tokens in one chunk"})),
            at(300),
        )
        .observe(
            &json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
            at(400),
        )
        .observe(
            &json!({"choices":[],"usage":{"completion_tokens":12}}),
            at(900),
        )
        .finish(at(1000), Outcome::Completed);
    assert_eq!(result.ttft_ms, Some(100.0));
    assert_eq!(result.last_output_ms, Some(300.0));
    assert_eq!(result.content_chunks, 2);
    // Adapted arrivals alone do not reveal how long native generation took.
    assert_eq!(result.generation_tps, None);
    let persisted = serde_json::to_string(&result).unwrap();
    assert!(!persisted.contains("private reasoning"));
    assert!(!persisted.contains("five tokens"));
    assert!(!persisted.contains("tpot"));
}

#[test]
fn anthropic_merges_usage_without_losing_cache_creation_or_counting_control_events() {
    let events = [
        json!({"type":"message_start","message":{"usage":{"input_tokens":10,
            "cache_read_input_tokens":20,"cache_creation_input_tokens":30,"output_tokens":0}}}),
        json!({"type":"content_block_start","content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"reason"}}),
        json!({"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{}"}}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":8}}),
        json!({"type":"message_stop"}),
    ];
    let mut generation = AnthropicMessagesObserver::new(true);
    for (index, event) in events.iter().enumerate() {
        generation = generation.observe(event, at(index as u64 * 100));
    }
    let generation = generation.finish(at(600), Outcome::Completed);
    assert_eq!(generation.input_tokens, Some(60));
    assert_eq!(generation.cached_input_tokens, Some(20));
    assert_eq!(generation.output_tokens, Some(8));
    assert_eq!(generation.ttft_ms, Some(200.0));
    assert_eq!(generation.generation_tps, None);
}

#[test]
fn tools_are_output_but_role_only_and_signature_events_are_not() {
    let result = OpenAICompletionObserver::new(true)
        .observe(&chunk(json!({"role":"assistant"})), at(10))
        .observe(
            &chunk(json!({"tool_calls":[{"function":{"name":"search"}}]})),
            at(50),
        )
        .finish(at(100), Outcome::Completed);
    assert_eq!(result.ttft_ms, Some(50.0));
    assert_eq!(result.generation_tps, None);
    let result = AnthropicMessagesObserver::new(true)
        .observe(&json!({"type":"content_block_delta","delta":{"type":"signature_delta","signature":"x"}}), at(10))
        .finish(at(100), Outcome::Completed);
    assert_eq!(result.ttft_ms, None);
}

#[test]
fn missing_usage_and_unary_responses_do_not_invent_metrics() {
    let usage = OpenAICompletionObserver::new(false).finish(at(0), Outcome::Completed);
    assert_eq!(usage.input_tokens, None);
    let usage = OpenAICompletionObserver::new(false)
        .observe(
            &json!({"usage":{"prompt_tokens":0,"completion_tokens":0}}),
            at(0),
        )
        .finish(at(0), Outcome::Completed);
    assert_eq!(usage.input_tokens, Some(0));
    let unary = OpenAICompletionObserver::new(false)
        .observe(&json!({"choices":[{"message":{"content":"finished response"}}],"usage":{"completion_tokens":20}}), at(100))
        .finish(at(100), Outcome::Completed);
    assert_eq!(unary.ttft_ms, None);
    assert_eq!(unary.generation_tps, None);
    assert_eq!(unary.output_tokens, Some(20));
}

#[test]
fn incomplete_multiple_choice_and_backpressured_streams_have_no_tps() {
    let make = || {
        OpenAICompletionObserver::new(true)
            .observe_prediction(&commit(1, false), Some(100.0))
            .observe_prediction(&commit(9, true), Some(200.0))
            .observe(&chunk(json!({"content":"a"})), at(100))
            .observe(
                &json!({"choices":[{"index":0,"delta":{"content":"b"},"finish_reason":"stop"}],
            "usage":{"completion_tokens":10}}),
                at(200),
            )
    };
    assert_eq!(make().finish(at(300), Outcome::Completed).generation_tps, Some(90.0));
    assert_eq!(make().finish(at(300), Outcome::Failed).generation_tps, None);
    assert_eq!(
        make().finish(at(300), Outcome::Incomplete).generation_tps,
        None
    );
    let mut blocked = make();
    blocked.backpressure();
    let blocked = blocked.finish(at(300), Outcome::Completed);
    assert_eq!(blocked.generation_tps, None);
    assert_eq!(blocked.ttft_ms, Some(100.0));
    let mut blocked = OpenAICompletionObserver::new(true);
    blocked.backpressure();
    assert_eq!(
        blocked
            .observe(&chunk(json!({"content":"a"})), at(100))
            .finish(at(200), Outcome::Completed)
            .ttft_ms,
        None
    );
    let multiple = make()
        .observe(
            &json!({"choices":[{"index":1,"delta":{"content":"other"}}]}),
            at(300),
        )
        .finish(at(400), Outcome::Completed);
    assert_eq!(multiple.generation_tps, None);
    assert_eq!(multiple.ttft_ms, None);
}

#[test]
fn single_commit_zero_span_or_unfinished_stream_has_no_tps() {
    for end in [at(100), at(200)] {
        let result = OpenAICompletionObserver::new(true)
            .observe_prediction(&commit(3, false), Some(100.0))
            .observe_prediction(&commit(5, false), Some(end.as_secs_f64() * 1000.0))
            .observe(&chunk(json!({"content":"a"})), at(100))
            .observe(&chunk(json!({"content":"b"})), end)
            .observe(&json!({"usage":{"completion_tokens":8}}), at(300))
            .finish(at(400), Outcome::Completed);
        assert_eq!(result.generation_tps, None);
    }
}

#[test]
fn audio_duration_is_reported_usage_not_request_or_prediction_latency() {
    let usage = OpenAITranscriptionsObserver::default()
        .observe(
            &json!({"usage":{"type":"duration","seconds":14.5}}),
            at(100),
        )
        .finish(at(500), Outcome::Completed);
    assert_eq!(usage.duration_seconds, Some(14.5));
    assert_eq!(usage.input_tokens, None);
    let tokens = OpenAITranscriptionsObserver::default()
        .observe(
            &json!({"usage": {
                "type":"tokens", "input_tokens":120, "output_tokens":20
            }}),
            at(100),
        )
        .finish(at(500), Outcome::Completed);
    assert_eq!(tokens.input_tokens, Some(120));
    assert_eq!(tokens.output_tokens, Some(20));
}

#[test]
fn native_token_deltas_and_adapted_usage_snapshots_produce_the_same_chat_facts() {
    let native = OpenAICompletionObserver::native(true)
        .observe_prediction(&commit(1, false), Some(100.0))
        .observe_prediction(&commit(5, true), Some(200.0))
        .observe(
            &json!({"choices":[{"delta":{"content":"a"}}],"usage":{
                "prompt_tokens":10,"completion_tokens":1,
                "prompt_tokens_details":{"cached_tokens":5}
            }}),
            at(100),
        )
        .observe(
            &json!({"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}],"usage":{
                "prompt_tokens":0,"completion_tokens":5,
                "prompt_tokens_details":{"cached_tokens":5}
            }}),
            at(200),
        )
        .finish(at(300), Outcome::Completed);
    let adapted = OpenAICompletionObserver::new(true)
        .observe_prediction(&commit(1, false), Some(100.0))
        .observe_prediction(&commit(5, true), Some(200.0))
        .observe(&chunk(json!({"content":"a"})), at(100))
        .observe(
            &json!({"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}],"usage":{
                "prompt_tokens":10,"completion_tokens":6,
                "prompt_tokens_details":{"cached_tokens":5}
            }}),
            at(200),
        )
        .finish(at(300), Outcome::Completed);
    assert_eq!(native.input_tokens, adapted.input_tokens);
    assert_eq!(native.cached_input_tokens, adapted.cached_input_tokens);
    assert_eq!(native.output_tokens, adapted.output_tokens);
    assert_eq!(native.generation_tps, Some(50.0));
    assert_eq!(native.generation_tps, adapted.generation_tps);
}

#[test]
fn native_generation_ignores_network_bunching_and_excludes_the_first_speculative_commit() {
    let first = commit(5, false);
    let last = commit(12, true);
    for arrivals in [[100, 100], [100, 101], [100, 4000]] {
        let result = OpenAICompletionObserver::native(true)
            .observe_prediction(&first, Some(800.0))
            .observe(&first, at(arrivals[0]))
            .observe_prediction(&last, Some(1000.0))
            .observe(&last, at(arrivals[1]))
            .finish(at(5000), Outcome::Completed);
        assert_eq!(result.generation_tps, Some(60.0));
        assert_eq!(result.output_tokens, Some(17));
        assert_eq!(result.ttft_ms, Some(100.0));
        assert_eq!(result.native_first_output_tokens, Some(5));
        assert_eq!(result.native_last_output_tokens, Some(17));
        assert_eq!(result.native_first_output_ms, Some(800.0));
        assert_eq!(result.native_last_output_ms, Some(1000.0));
    }
}

#[test]
fn anthropic_uses_the_same_native_commits_even_when_protocol_events_fan_out() {
    let result = AnthropicMessagesObserver::new(true)
        .observe_prediction(&commit(5, false), Some(800.0))
        .observe_prediction(&commit(12, true), Some(1000.0))
        .observe(&json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"a"}}), at(1500))
        .observe(&json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"b"}}), at(1500))
        .observe(&json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":17}}), at(1501))
        .finish(at(1502), Outcome::Completed);
    assert_eq!(result.generation_tps, Some(60.0));
    assert_eq!(result.ttft_ms, Some(1500.0));
}

#[test]
fn unusable_native_clocks_or_commit_counts_never_fall_back_to_arrival_speed() {
    for end in [None, Some(-1.0), Some(f64::NAN), Some(f64::INFINITY), Some(99.0), Some(100.0)] {
        let result = OpenAICompletionObserver::native(true)
            .observe_prediction(&commit(2, false), Some(100.0))
            .observe_prediction(&commit(5, true), end)
            .observe(&commit(2, false), at(100))
            .observe(&commit(5, true), at(101))
            .finish(at(200), Outcome::Completed);
        assert_eq!(result.generation_tps, None);
    }
    // Final-only totals, missing deltas, zero-token text, and mismatched totals
    // all leave the interval's numerator unknown.
    for first in [chunk(json!({"content":"a"})), commit(0, false), commit(4, false), commit(u64::MAX, false)] {
        let result = OpenAICompletionObserver::new(true)
            .observe_prediction(&first, Some(100.0))
            .observe_prediction(&commit(5, true), Some(200.0))
            .observe(&chunk(json!({"content":"a"})), at(100))
            .observe(&commit(7, true), at(101))
            .finish(at(200), Outcome::Completed);
        assert_eq!(result.generation_tps, None);
    }
    let single = OpenAICompletionObserver::native(true)
        .observe_prediction(&commit(12, true), Some(100.0))
        .observe(&commit(12, true), at(100))
        .finish(at(200), Outcome::Completed);
    assert_eq!(single.generation_tps, None);
    let unary = OpenAICompletionObserver::new(false)
        .observe_prediction(&commit(2, false), Some(100.0))
        .observe_prediction(&commit(5, true), Some(200.0))
        .observe(&commit(7, true), at(300))
        .finish(at(400), Outcome::Completed);
    assert_eq!(unary.generation_tps, None);
}

#[test]
fn embeddings_and_images_have_focused_observation_types() {
    let embeddings: EmbeddingObservation = OpenAIEmbeddingsObserver::default()
        .observe(&json!({"usage":{"prompt_tokens":7}}), at(5))
        .finish(at(5), Outcome::Completed);
    assert_eq!(embeddings.input_tokens, Some(7));
    assert!(serde_json::to_value(&embeddings)
        .unwrap()
        .get("ttft_ms")
        .is_none());
    let images: ImageObservation = OpenAIImagesObserver::default()
        .observe(&json!({"data":[]}), at(5))
        .finish(at(5), Outcome::Completed);
    assert_eq!(images.output_count, Some(0));
}
