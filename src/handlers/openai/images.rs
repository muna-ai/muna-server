/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use muna::beta::adapters::{Adapter, OpenAIImageOptions};
use muna::beta::openai::ImageSize;
use serde::Deserialize;

use crate::handlers::error::{AppError, Json};
use crate::serving::predict;
use crate::serving::stats::{PredictionSample, SampleDetail};
use crate::state::AppState;

#[derive(Deserialize)]
pub(crate) struct ImageGenerationsRequest {
    #[serde(flatten)]
    _device_selection: crate::handlers::body::DeviceSelection,
    model: String,
    prompt: String,
    #[serde(default)]
    n: Option<i32>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    #[serde(rename = "background")]
    _background: Option<String>,
    #[serde(default)]
    output_compression: Option<i32>,
}

/// OpenAI-compatible image generations via muna-rs `images.generate`.
pub(crate) async fn image_generations(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ImageGenerationsRequest>,
) -> Result<Response, AppError> {
    if state.is_draining() {
        return Err(AppError::unavailable("node is draining".into(), 30));
    }
    let size = parse_size(req.size.as_deref())?;
    let model = state.inference_model(&req.model).await?;
    state.check_in_if_due(&req.model).await;
    state.mark_model_loaded(req.model.clone()).await;
    // Time spent acquiring the sequential guard is this surface's
    // admission wait (zero for continuous models).
    let admitted = Instant::now();
    let _admission = model.admit().await?;
    let guard = state.dispatcher.acquire(&req.model, &model).await;
    let queue_wait = admitted.elapsed();
    let adapter = model.adapters.images()?;
    let (width, height) = size.unwrap_or(ImageSize::Auto).dimensions();
    let inputs = adapter.inputs(req.prompt, req.n, width, height);
    let devices = model.device_handles()?;
    let acceleration = model.acceleration();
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
                Some(OpenAIImageOptions {
                    output_format: req.output_format.unwrap_or_else(|| "png".into()),
                    output_compression: req.output_compression,
                }),
            )
            .await
    })
    .await?;
    let images = response.data.as_ref().map_or(0, |data| data.len()) as u32;
    model.stats.performance.unary("/v1/images/generations", &serde_json::json!({"data": vec![serde_json::Value::Null; images as usize]}), dispatched.elapsed());
    model.stats.telemetry.record(PredictionSample {
        at: Instant::now(),
        queue_wait,
        latency: dispatched.elapsed(),
        detail: SampleDetail::Image { images },
    });
    Ok(Json(response).into_response())
}

pub(super) fn parse_size(value: Option<&str>) -> Result<Option<ImageSize>, AppError> {
    match value {
        None => Ok(None),
        Some("auto") => Ok(None),
        Some("256x256") => Ok(Some(ImageSize::Size256x256)),
        Some("512x512") => Ok(Some(ImageSize::Size512x512)),
        Some("1024x1024") => Ok(Some(ImageSize::Size1024x1024)),
        Some("1536x1024") => Ok(Some(ImageSize::Size1536x1024)),
        Some("1024x1536") => Ok(Some(ImageSize::Size1024x1536)),
        Some("1792x1024") => Ok(Some(ImageSize::Size1792x1024)),
        Some("1024x1792") => Ok(Some(ImageSize::Size1024x1792)),
        Some(value) => Err(AppError::bad_request(format!("unsupported size `{value}`"))),
    }
}
