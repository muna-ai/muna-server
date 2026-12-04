/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Validate bounded HTTP ranges before publishing any resource.

use std::fs::File;
use std::sync::Arc;
use std::time::Duration;

use muna::DownloadProgressFn;
use reqwest::header::{
    HeaderName, HeaderValue, ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_RANGE, ETAG, IF_RANGE,
    LAST_MODIFIED, RANGE,
};
use reqwest::{Client, Response, StatusCode};

use super::file;

const MAX_ATTEMPTS: u32 = 4;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone)]
pub(super) struct Validator {
    header: HeaderName,
    value: HeaderValue,
}

pub(super) fn validator(response: &Response) -> Option<Validator> {
    let header = if response
        .headers()
        .get(ETAG)
        .is_some_and(|value| !value.as_bytes().starts_with(b"W/"))
    { ETAG } else { LAST_MODIFIED };
    response.headers().get(&header).cloned().map(|value| Validator { header, value })
}

pub(super) fn content_range(response: &Response) -> Option<(u64, u64, u64)> {
    let value = response.headers().get(CONTENT_RANGE)?.to_str().ok()?;
    let (range, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    Some((start.parse().ok()?, end.parse().ok()?, total.parse().ok()?))
}

pub(super) fn identity(response: &Response) -> Result<(), String> {
    if response
        .headers()
        .get(CONTENT_ENCODING)
        .is_some_and(|value| value != "identity")
    {
        return Err("Resource response must use identity content encoding.".into());
    }
    Ok(())
}

pub(super) async fn download(
    http: &Client,
    url: &str,
    file: Arc<File>,
    range: std::ops::Range<u64>,
    total: u64,
    validator: Option<Validator>,
    progress: DownloadProgressFn,
) -> Result<(), String> {
    // A retry owns only this range. Other slots keep transferring and completed
    // ranges stay written; progress is counted once, after a successful read.
    let mut attempt = 0;
    let bytes = loop {
        match read(http, url, &range, total, validator.as_ref()).await {
            Ok(bytes) => break bytes,
            Err(Failure::Retry(message)) if attempt + 1 < MAX_ATTEMPTS => {
                tracing::debug!(attempt = attempt + 1, start = range.start,
                    end = range.end, error = %message, "retrying resource range");
                tokio::time::sleep(Duration::from_millis(250 << attempt)).await;
                attempt += 1;
            }
            Err(Failure::Retry(message) | Failure::Invalid(message)) => return Err(message),
        }
    };
    let written = file::write(file, bytes, range.start).await?;
    progress(written, Some(total));
    Ok(())
}

enum Failure {
    Retry(String),
    Invalid(String),
}

async fn read(
    http: &Client,
    url: &str,
    range: &std::ops::Range<u64>,
    total: u64,
    validator: Option<&Validator>,
) -> Result<Vec<u8>, Failure> {
    let mut request = http
        .get(url)
        // A stalled response must not hold the node's transfer slot forever.
        .timeout(REQUEST_TIMEOUT)
        .header(ACCEPT_ENCODING, "identity")
        .header(RANGE, format!("bytes={}-{}", range.start, range.end - 1));
    if let Some(validator) = validator {
        request = request.header(IF_RANGE, validator.value.clone());
    }
    let mut response = request
        .send()
        .await
        .map_err(|error| Failure::Retry(error.without_url().to_string()))?;
    let status = response.status();
    if matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504) {
        return Err(Failure::Retry(format!("Resource range returned HTTP {status}.")));
    }
    identity(&response).map_err(Failure::Invalid)?;
    if response.status() != StatusCode::PARTIAL_CONTENT
        || content_range(&response) != Some((range.start, range.end - 1, total))
    {
        return Err(Failure::Invalid(
            "Resource returned an unexpected byte range or changed during download.".into(),
        ));
    }
    if validator.is_some_and(|validator| response.headers().get(&validator.header)
        .is_some_and(|value| *value != validator.value)) {
        return Err(Failure::Invalid("Resource changed during download.".into()));
    }
    let expected = range.end - range.start;
    if response
        .content_length()
        .is_some_and(|length| length != expected)
    {
        return Err(Failure::Invalid("Resource range has an unexpected length.".into()));
    }
    // One bounded buffer and one blocking write per range, rather than a
    // blocking task per network packet. Buffers are bounded by the range window.
    let mut bytes = Vec::with_capacity(expected as usize);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| Failure::Retry(error.without_url().to_string()))?
    {
        if chunk.len() as u64 > expected.saturating_sub(bytes.len() as u64) {
            return Err(Failure::Invalid("Resource range exceeded its declared length.".into()));
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() as u64 != expected {
        return Err(Failure::Retry("Resource range ended before its declared length.".into()));
    }
    Ok(bytes)
}
