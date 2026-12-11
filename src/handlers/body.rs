/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use muna::beta::adapters::Extra;
use serde::Deserialize;

/// A chat request body: muna-rs's request params plus the transport-level
/// `stream` flag that muna-rs deliberately ignores.
///
/// Handlers deserialize straight into muna-rs's `ChatCompletionCreateParams`
/// / `MessageCreateParams` rather than a hand-copied local struct, so a
/// field added in muna-rs is forwarded here (and hashed identically by the
/// control plane's router sidecar) with no server change.
#[derive(Deserialize)]
pub(crate) struct ChatBody<T> {
    #[serde(flatten)]
    _device_selection: DeviceSelection,
    /// Whether to stream the response as server-sent events.
    #[serde(default)]
    pub stream: bool,
    /// The muna-rs request params.
    #[serde(flatten)]
    pub params: T,
    /// SDK extra_body contents are merged into the top-level JSON body on the wire.
    #[serde(flatten)]
    pub extra: Extra,
}

#[cfg(test)]
mod tests {
    use super::*;
    use muna::beta::anthropic::{MessageCreateParams, ThinkingConfig};
    use muna::beta::openai::{ChatCompletionCreateParams, ChatCompletionReasoningEffort};

    #[test]
    fn chat_collects_top_level_extras_for_both_protocols_and_response_modes() {
        use muna::beta::adapters::{AnthropicMessagesAdapter, OpenAICompletionsAdapter};
        use muna::{Signature, TensorData, Value};
        use serde_json::json;
        let signature: Signature = serde_json::from_value(json!({
            "inputs":[
                {"name":"conversation","dtype":"list","denotation":"openai.chat.completions.messages"},
                {"name":"budget","dtype":"int32","min":1,"max":128}
            ],
            "outputs":[{"name":"chunk","dtype":"dict","schema":{"title":"ChatCompletionChunk"}}]
        })).unwrap();
        for stream in [false, true] {
            let wire = json!({"model":"@test/chat", "messages":[{"role":"user","content":"hello"}],
                "stream":stream,"max_tokens":8,"budget":96});
            let body: ChatBody<ChatCompletionCreateParams> =
                serde_json::from_value(wire.clone()).unwrap();
            assert_eq!(body.stream, stream);
            assert_eq!(body.params.max_completion_tokens, Some(8));
            assert_eq!(
                body.extra,
                json!({"budget":96}).as_object().unwrap().clone()
            );
            let inputs = OpenAICompletionsAdapter::from_signature(&signature)
                .unwrap()
                .inputs(&body.params, Some(&body.extra))
                .unwrap();
            assert!(
                matches!(&inputs["budget"], Value::Tensor(tensor) if matches!(&tensor.data,TensorData::Int32(values) if values == &[96]))
            );
            let body: ChatBody<MessageCreateParams> = serde_json::from_value(wire).unwrap();
            assert_eq!(body.stream, stream);
            assert_eq!(body.params.max_tokens, 8);
            assert_eq!(
                body.extra,
                json!({"budget":96}).as_object().unwrap().clone()
            );
            let inputs = AnthropicMessagesAdapter::from_signature(&signature)
                .unwrap()
                .inputs(&body.params, Some(&body.extra))
                .unwrap();
            assert!(
                matches!(&inputs["budget"], Value::Tensor(tensor) if matches!(&tensor.data,TensorData::Int32(values) if values == &[96]))
            );
        }
    }

    #[test]
    fn inference_device_fields_are_rejected_even_when_null() {
        for key in ["devices", "device_ids"] {
            for value in [serde_json::json!([0]), serde_json::Value::Null] {
                let mut chat = serde_json::json!({
                    "model": "@a/x", "messages": [{"role": "user", "content": "hi"}]
                });
                chat[key] = value.clone();
                assert!(
                    serde_json::from_value::<ChatBody<ChatCompletionCreateParams>>(chat.clone())
                        .is_err()
                );
                chat["max_tokens"] = serde_json::json!(8);
                assert!(serde_json::from_value::<ChatBody<MessageCreateParams>>(chat).is_err());
                let mut raw = serde_json::json!({"tag": "@a/x", "inputs": {}});
                raw[key] = value.clone();
                assert!(serde_json::from_value::<
                    crate::handlers::predictions::CreatePredictionRequest,
                >(raw)
                .is_err());
                let mut embedding = serde_json::json!({"model": "@a/x", "input": "hi"});
                embedding[key] = value.clone();
                assert!(serde_json::from_value::<DeviceSelection>(embedding).is_err());
            }
        }
    }

    #[test]
    fn openai_body_forwards_sampling_and_reasoning_knobs() {
        let body: ChatBody<ChatCompletionCreateParams> =
            serde_json::from_value(serde_json::json!({
                "model": "@a/x",
                "messages": [{ "role": "user", "content": "hi" }],
                "stream": true,
                "temperature": 0.2,
                "top_p": 0.9,
                "seed": 7,
                "reasoning_effort": "high",
                "max_completion_tokens": 32,
            }))
            .unwrap();
        assert!(body.stream);
        assert_eq!(body.params.model, "@a/x");
        assert_eq!(body.params.messages.len(), 1);
        assert_eq!(body.params.temperature, Some(0.2));
        assert_eq!(body.params.top_p, Some(0.9));
        assert_eq!(body.params.seed, Some(7));
        assert_eq!(
            body.params.reasoning_effort,
            Some(ChatCompletionReasoningEffort::High)
        );
        assert_eq!(body.params.max_completion_tokens, Some(32));
        // `acceleration` is not a wire field; the handler sets it post-parse.
        assert!(body.params.acceleration.is_none());
    }

    #[test]
    fn max_tokens_alias_survives_flatten() {
        // serde's `flatten` filters the buffered map by the inner struct's
        // generated `FIELDS`, which must include aliases for the deprecated
        // OpenAI spelling to keep working through the wrapper.
        let body: ChatBody<ChatCompletionCreateParams> =
            serde_json::from_value(serde_json::json!({
                "model": "@a/x",
                "messages": [],
                "max_tokens": 64,
            }))
            .unwrap();
        assert!(!body.stream);
        assert_eq!(body.params.max_completion_tokens, Some(64));
    }

    #[test]
    fn anthropic_body_forwards_thinking_and_requires_max_tokens() {
        let body: ChatBody<MessageCreateParams> = serde_json::from_value(serde_json::json!({
            "model": "@a/x",
            "max_tokens": 1024,
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
            "top_k": 40,
            "thinking": { "type": "enabled", "budget_tokens": 2048 },
        }))
        .unwrap();
        assert!(body.stream);
        assert_eq!(body.params.max_tokens, 1024);
        assert_eq!(body.params.top_k, Some(40));
        assert!(matches!(
            body.params.thinking,
            Some(ThinkingConfig::Enabled {
                budget_tokens: 2048,
                ..
            })
        ));
        // Missing `max_tokens` is still a deserialization error (400), as before.
        let missing = serde_json::from_value::<ChatBody<MessageCreateParams>>(serde_json::json!({
            "model": "@a/x",
            "messages": [{ "role": "user", "content": "hi" }],
        }));
        assert!(missing.is_err());
    }
}

/// Device assignment is loader policy in both managed and standalone mode.
#[derive(Default, Deserialize)]
pub(crate) struct DeviceSelection {
    #[serde(default, rename = "devices", deserialize_with = "reject_devices")]
    _devices: (),
    #[serde(default, rename = "device_ids", deserialize_with = "reject_devices")]
    _device_ids: (),
}

fn reject_devices<'de, D: serde::Deserializer<'de>>(_: D) -> Result<(), D::Error> {
    Err(serde::de::Error::custom("Device selection is not supported on inference requests; devices are assigned when loading the model."))
}

pub(crate) async fn reject_device_headers(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if request.method() == axum::http::Method::POST
        && request.uri().path().starts_with("/v1/")
        && request.headers().contains_key("x-muna-device-ids")
    {
        return super::error::AppError::bad_request(
            "Device selection is not supported on inference requests.".into(),
        )
        .into_response();
    }
    next.run(request).await
}
