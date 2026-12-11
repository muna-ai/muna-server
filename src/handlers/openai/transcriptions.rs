/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Multipart speech-to-text uploads. Only non-streaming JSON is supported.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::multipart::MultipartRejection;
use axum::extract::{Multipart, State};
use axum::response::{IntoResponse, Response};
use muna::beta::adapters::{Adapter, Extra, OpenAITranscriptionsOptions};
use muna::beta::openai::TranscriptionCreateParams;

use crate::handlers::error::{AppError, Json};
use crate::handlers::multipart;
use crate::serving::predict;
use crate::serving::stats::{PredictionSample, SampleDetail};
use crate::state::AppState;

pub(crate) async fn transcriptions(
    State(state): State<Arc<AppState>>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, AppError> {
    if state.is_draining() {
        return Err(AppError::unavailable("node is draining".into(), 30));
    }
    let multipart = multipart.map_err(|error| AppError::bad_request(error.to_string()))?;
    let mut params = parse(multipart).await?;
    let model = state.inference_model(&params.model).await?;
    params.extra_body = Some(multipart::decode_extra(
        params.extra_body.take().unwrap_or_default(),
        &model.signature,
    )?);
    params.devices = model.device_handles()?;
    state.check_in_if_due(&params.model).await;
    state.mark_model_loaded(params.model.clone()).await;
    let admitted = Instant::now();
    let _admission = model.admit().await?;
    let guard = state.dispatcher.acquire(&params.model, &model).await;
    let queue_wait = admitted.elapsed();
    params.acceleration = Some(model.acceleration());
    let adapter = model.adapters.transcriptions()?;
    let muna = model.muna.clone();
    let dispatched = Instant::now();
    let response = predict::run_model(model.clone(), guard, move || async move {
        let inputs = adapter.inputs(
            params.file,
            params.language,
            params.prompt,
            params.temperature,
            params.extra_body.as_ref(),
        )?;
        let duration = adapter.duration(&inputs)?;
        let prediction = muna
            .predictions
            .create(
                &params.model,
                Some(inputs),
                params.acceleration,
                params.devices.as_deref(),
                None,
                None,
                None,
                Some(true),
            )
            .await?;
        adapter
            .adapt(
                prediction,
                Some(OpenAITranscriptionsOptions {
                    duration: Some(duration),
                }),
            )
            .await
    })
    .await?;
    model.stats.performance.unary(
        "/v1/audio/transcriptions",
        &serde_json::json!({"usage": &response.usage}),
        dispatched.elapsed(),
    );
    model.stats.telemetry.record(PredictionSample {
        at: Instant::now(),
        queue_wait,
        latency: dispatched.elapsed(),
        detail: SampleDetail::Unary,
    });
    Ok(Json(response).into_response())
}

async fn parse(mut multipart: Multipart) -> Result<TranscriptionCreateParams, AppError> {
    let mut params = TranscriptionCreateParams::default();
    let mut seen = HashSet::new();
    let mut extra = Extra::new();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::multipart(e.status(), e.body_text()))?
    {
        let name = field.name().unwrap_or_default().to_owned();
        let standard = matches!(
            name.as_str(),
            "file" | "model" | "language" | "prompt" | "temperature" | "response_format" | "stream"
        );
        if standard && !seen.insert(name.clone()) {
            return Err(AppError::bad_request(format!(
                "Duplicate transcription field `{name}`."
            )));
        }
        if name == "file" {
            let bytes = field
                .bytes()
                .await
                .map_err(|e| AppError::multipart(e.status(), e.body_text()))?;
            if bytes.is_empty() {
                return Err(AppError::bad_request("Audio file is empty.".into()));
            }
            params.file = bytes.to_vec().into();
            continue;
        }
        if field.file_name().is_some() {
            return Err(AppError::bad_request(format!(
                "Only the transcription `file` field accepts an upload, received `{name}`."
            )));
        }
        let value = field
            .text()
            .await
            .map_err(|e| AppError::multipart(e.status(), e.body_text()))?;
        match name.as_str() {
            "model" => {
                if value.trim().is_empty() {
                    return Err(AppError::bad_request("The model must not be empty.".into()));
                }
                // Match the control plane's accepted owner/name alias.
                params.model = if !value.starts_with('@') && value.contains('/') {
                    format!("@{value}")
                } else {
                    value
                };
            }
            "language" => params.language = Some(value),
            "prompt" => params.prompt = Some(value),
            "temperature" => {
                let temperature = value.parse::<f64>().map_err(|_| {
                    AppError::bad_request("Temperature must be between 0 and 1.".into())
                })?;
                if !temperature.is_finite() || !(0.0..=1.0).contains(&temperature) {
                    return Err(AppError::bad_request(
                        "Temperature must be between 0 and 1.".into(),
                    ));
                }
                params.temperature = Some(temperature);
            }
            "response_format" if value != "json" => {
                return Err(AppError::bad_request(
                    "Only the JSON transcription response format is supported.".into(),
                ));
            }
            "stream" if value != "false" => {
                return Err(AppError::bad_request(
                    "Only non-streaming transcription is supported (`stream=false`).".into(),
                ));
            }
            "response_format" | "stream" => {}
            _ => multipart::insert_extra(&mut extra, &name, value)?,
        }
    }
    if !seen.contains("file") || !seen.contains("model") {
        return Err(AppError::bad_request(
            "Transcription requires `file` and `model` fields.".into(),
        ));
    }
    params.extra_body = (!extra.is_empty()).then_some(extra);
    Ok(params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::extract::{FromRequest, Request};
    use serde_json::json;

    async fn fields(fields: &[(&str, &str)]) -> Result<TranscriptionCreateParams, AppError> {
        let mut body=String::from("--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\naudio bytes\r\n");
        for (name, value) in fields {
            body.push_str(&format!(
                "--test\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            ));
        }
        body.push_str("--test--\r\n");
        let request = Request::builder()
            .header("content-type", "multipart/form-data; boundary=test")
            .body(Body::from(body))
            .unwrap();
        let multipart = Multipart::from_request(request, &())
            .await
            .map_err(|error| AppError::bad_request(error.to_string()))?;
        parse(multipart).await
    }

    #[tokio::test]
    async fn multipart_custom_fields_keep_types_and_standard_options_separate() {
        let params = fields(&[
            ("model", "owner/asr"),
            ("response_format", "json"),
            ("stream", "false"),
            ("budget", "96"),
            ("label", "00123"),
            ("enabled", "true"),
            ("tags[]", "en"),
            ("tags[]", "fr"),
        ])
        .await
        .ok()
        .unwrap();
        assert_eq!(params.model, "@owner/asr");
        let signature: muna::Signature = serde_json::from_value(json!({"inputs":[
            {"name":"budget","dtype":"int32"},{"name":"label","dtype":"string"},
            {"name":"enabled","dtype":"bool"},{"name":"tags","dtype":"list"}
        ],"outputs":[]}))
        .unwrap();
        let extra = multipart::decode_extra(params.extra_body.unwrap(), &signature)
            .ok()
            .unwrap();
        assert_eq!(
            serde_json::Value::Object(extra),
            json!({"budget":96,"label":"00123","enabled":true,"tags":["en","fr"]})
        );
        for invalid in [
            vec![("model", "a"), ("budget", "1"), ("budget", "2")],
            vec![("model", "a"), ("devices", "null")],
            vec![("model", "a"), ("temperature", "bad")],
            vec![("model", "a"), ("stream", "true")],
        ] {
            assert!(fields(&invalid).await.is_err());
        }
    }
}
