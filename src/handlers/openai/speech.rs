/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Buffered text-to-speech. The SDK owns input binding, audio encoding and observations.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use muna::beta::adapters::{
    Adapter, Extra, OpenAISpeechOptions, SpeechAdapterResponse, SpeechResponseFormat,
    SpeechStreamFormat,
};
use muna::beta::observers::{Observer, OpenAISpeechObserver, Outcome};
use serde::Deserialize;

use crate::handlers::body::DeviceSelection;
use crate::handlers::error::{AppError, Json};
use crate::serving::predict;
use crate::serving::stats::{PredictionSample, SampleDetail};
use crate::state::AppState;

#[derive(Deserialize)]
pub(crate) struct SpeechRequest {
    #[serde(flatten)]
    _device_selection: DeviceSelection,
    model: String,
    input: String,
    voice: Option<String>,
    instructions: Option<String>,
    response_format: Option<SpeechResponseFormat>,
    speed: Option<f64>,
    stream_format: Option<SpeechStreamFormat>,
    #[serde(flatten)]
    extra: Extra,
}

impl SpeechRequest {
    fn validate(mut self) -> Result<Self, AppError> {
        if self.model.trim().is_empty() {
            return Err(AppError::bad_request("The model must not be empty.".into()));
        }
        if self.input.trim().is_empty() {
            return Err(AppError::bad_request("The input must not be empty.".into()));
        }
        if self.stream_format == Some(SpeechStreamFormat::Sse) {
            return Err(AppError::bad_request(
                "Only the audio speech stream format is supported.".into(),
            ));
        }
        if self
            .speed
            .is_some_and(|speed| !speed.is_finite() || !(0.25..=4.0).contains(&speed))
        {
            return Err(AppError::bad_request(
                "Speech speed must be between 0.25 and 4.0.".into(),
            ));
        }
        if !self.model.starts_with('@') && self.model.contains('/') {
            self.model.insert(0, '@');
        }
        Ok(self)
    }
}

pub(crate) async fn speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, AppError> {
    if state.is_draining() {
        return Err(AppError::unavailable("node is draining".into(), 30));
    }
    let req = req.validate()?;
    let model = state.inference_model(&req.model).await?;
    let adapter = model.adapters.speech()?;
    let inputs = adapter.inputs(
        req.input,
        req.voice,
        req.speed,
        req.instructions,
        Some(&req.extra),
    )?;
    let devices = model.device_handles()?;
    let acceleration = model.acceleration();
    state.check_in_if_due(&req.model).await;
    state.mark_model_loaded(req.model.clone()).await;
    let admitted = Instant::now();
    let _admission = model.admit().await?;
    let guard = state.dispatcher.acquire(&req.model, &model).await;
    let queue_wait = admitted.elapsed();
    let muna = model.muna.clone();
    let dispatched = Instant::now();
    let response = predict::run_model(model.clone(), guard, move || async move {
        let prediction = muna
            .predictions
            .create(
                &req.model,
                Some(inputs),
                Some(acceleration),
                devices.as_deref(),
                None,
                None,
                None,
                Some(true),
            )
            .await?;
        adapter
            .adapt(
                prediction,
                Some(OpenAISpeechOptions {
                    response_format: req.response_format.unwrap_or_default(),
                    stream_format: req.stream_format.unwrap_or_default(),
                }),
            )
            .await
    })
    .await?;
    let elapsed = dispatched.elapsed();
    let observed = OpenAISpeechObserver::default()
        .observe(&response, elapsed)
        .finish(elapsed, Outcome::Completed);
    model.stats.performance.speech(observed, dispatched);
    model.stats.telemetry.record(PredictionSample {
        at: Instant::now(),
        queue_wait,
        latency: elapsed,
        detail: SampleDetail::Unary,
    });
    Ok(binary_response(response))
}

fn binary_response(response: SpeechAdapterResponse) -> Response {
    (
        [
            (header::CONTENT_TYPE, response.mime),
            (header::CONTENT_LENGTH, response.content.len().to_string()),
        ],
        response.content,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use muna::beta::adapters::OpenAISpeechAdapter;
    use muna::{Signature, TensorData, Value};
    use serde_json::json;

    #[test]
    fn speech_extras_reach_sdk_validation_with_declared_dtype() {
        let signature: Signature = serde_json::from_value(json!({
            "inputs":[
                {"name":"text","dtype":"string","denotation":"openai.audio.speech.input"},
                {"name":"max_new_tokens","dtype":"int32","min":1,"max":2047},
                {"name":"label","dtype":"string","optional":true}
            ],
            "outputs":[{"name":"audio","dtype":"float32","denotation":"audio","sampleRate":24000}]
        }))
        .unwrap();
        let adapter = OpenAISpeechAdapter::from_signature(&signature).unwrap();
        let wire = json!({"model":"@test/speech","input":"hello","response_format":"wav",
            "max_new_tokens":96,"label":"00123"});
        let req: SpeechRequest = serde_json::from_value(wire.clone()).unwrap();
        let inputs = adapter
            .inputs(
                req.input,
                req.voice,
                req.speed,
                req.instructions,
                Some(&req.extra),
            )
            .unwrap();
        assert!(
            matches!(&inputs["max_new_tokens"],Value::Tensor(tensor) if matches!(&tensor.data,TensorData::Int32(values) if values == &[96]))
        );
        assert!(matches!(&inputs["label"],Value::String(value) if value == "00123"));
        assert!(!inputs.contains_key("response_format"));
        for (key, value) in [
            ("max_new_tokens", json!(0)),
            ("max_new_tokens", json!("96")),
            ("unknown", json!(1)),
            ("acceleration", json!("remote_auto")),
        ] {
            let mut invalid = wire.clone();
            invalid[key] = value;
            let req: SpeechRequest = serde_json::from_value(invalid).unwrap();
            let error = adapter
                .inputs(
                    req.input,
                    req.voice,
                    req.speed,
                    req.instructions,
                    Some(&req.extra),
                )
                .unwrap_err();
            assert_eq!(
                AppError::from(error).into_response().status(),
                StatusCode::BAD_REQUEST
            );
        }
        for key in ["devices", "device_ids"] {
            let mut invalid = wire.clone();
            invalid[key] = serde_json::Value::Null;
            assert!(serde_json::from_value::<SpeechRequest>(invalid).is_err());
        }
    }
}
