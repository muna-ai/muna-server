/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use muna::beta::adapters::{Adapter, EmbeddingInputs, EncodingFormat, OpenAIEmbeddingsOptions};
use serde::Deserialize;
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use muna::beta::adapters::{EmbeddingContentPart, EmbeddingInput};

use crate::handlers::error::{AppError, Json};
use crate::state::AppState;

#[derive(Deserialize)]
pub(crate) struct EmbeddingsRequest {
    #[serde(flatten)]
    _device_selection: crate::handlers::body::DeviceSelection,
    input: EmbeddingInputs,
    model: String,
    dimensions: Option<i32>,
    encoding_format: Option<String>,
}

pub(crate) async fn embeddings(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Response, AppError> {
    if state.is_draining() {
        return Err(AppError::unavailable("node is draining".into(), 30));
    }
    let mut input = req.input.into_vec();
    let encoding_format = parse_encoding_format(req.encoding_format.as_deref())?;
    let model = state.inference_model(&req.model).await?;
    state.check_in_if_due(&req.model).await;
    state.mark_model_loaded(req.model.clone()).await;
    let adapter = model.adapters.embeddings()?;
    // Resolve URL content parts through the existing public-address fetcher.
    // Inline image data URLs go directly to the ordinary image decoder.
    let targets: Vec<_> = input.iter_mut().filter_map(|item| match item {
        EmbeddingInput::Part(EmbeddingContentPart::Image { image_url })
            if !image_url.url.starts_with("data:") => Some(&mut image_url.url),
        _ => None,
    }).collect();
    if !targets.is_empty() {
        let urls = targets.iter().map(|url| url.to_string()).collect();
        let images = state.image_fetcher.resolve_images(urls).await.map_err(AppError::bad_request)?;
        for (target, image) in targets.into_iter().zip(images) {
            *target = format!("data:image/*;base64,{}", BASE64.encode(image));
        }
    }
    let inputs = adapter.inputs(input, req.dimensions)?;
    let dispatched = Instant::now();
    let prediction = state.dispatcher.create(
        &req.model,
        &model,
        inputs,
        model.acceleration()
    ).await?;
    let response = adapter.adapt(prediction, Some(OpenAIEmbeddingsOptions {
        encoding_format: encoding_format.unwrap_or_default(),
    })).await?;
    model.stats.performance.unary("/v1/embeddings", &serde_json::json!({"usage": &response.usage}), dispatched.elapsed());
    Ok(Json(response).into_response())
}

fn parse_encoding_format(value: Option<&str>) -> Result<Option<EncodingFormat>, AppError> {
    match value {
        Some("float") => Ok(Some(EncodingFormat::Float)),
        Some("base64") => Ok(Some(EncodingFormat::Base64)),
        Some(value) => Err(AppError::bad_request(format!(
            "unsupported encoding_format `{value}`"
        ))),
        None => Ok(None),
    }
}
