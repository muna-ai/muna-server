/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Node-local observations. Native token commits are inspected before protocol
//! adaptation; no prompts, text, tensors or network objects enter the window.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::{Stream, StreamExt};
use muna::types::{Prediction, Value as NativeValue};
use muna::MunaError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::observers::{
    GenerationObservation, Observer, OpenAICompletionObserver, OpenAIEmbeddingsObserver,
    OpenAIImagesObserver, OpenAITranscriptionsObserver, Outcome,
};

const CAPACITY: usize = 512;
const HORIZON: Duration = Duration::from_secs(300);
const MIN_SAMPLES: usize = 5;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PerformanceMetric {
    GenerationTokensPerSecond,
    OutputTokensPerSecond,
    AudioSecondsPerSecond,
    ImagesPerSecond,
    EmbeddingTokensPerSecond,
    JobsPerSecond,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct PerformanceSummary {
    pub metric: PerformanceMetric,
    pub samples: usize,
    pub p10: f64,
    pub p50: f64,
    pub p95: f64,
}

struct Sample {
    started: Instant,
    latency_ms: f64,
    ttft_ms: Option<f64>,
    work: f64,
    at: Instant,
    metric: PerformanceMetric,
    rate: f64,
}

#[derive(Default)]
pub(crate) struct PerformanceWindow {
    samples: Mutex<VecDeque<Sample>>,
    failures: Mutex<VecDeque<Instant>>,
}

impl PerformanceWindow {
    #[cfg(test)]
    fn record(&self, metric: PerformanceMetric, rate: f64) {
        self.record_since(metric, rate, Instant::now(), 0.0, None, 1.0);
    }

    fn record_since(
        &self,
        metric: PerformanceMetric,
        rate: f64,
        started: Instant,
        latency_ms: f64,
        ttft_ms: Option<f64>,
        work: f64,
    ) {
        if !rate.is_finite() || rate <= 0.0 {
            return;
        }
        let mut samples = self.samples.lock().unwrap();
        if samples.len() == CAPACITY {
            samples.pop_front();
        }
        samples.push_back(Sample {
            at: Instant::now(),
            started,
            latency_ms,
            ttft_ms,
            work,
            metric,
            rate,
        });
    }

    pub(crate) fn summarize(&self) -> Vec<PerformanceSummary> {
        let samples = self.samples.lock().unwrap();
        let now = Instant::now();
        let mut by_metric: BTreeMap<PerformanceMetric, Vec<f64>> = BTreeMap::new();
        for sample in samples
            .iter()
            .filter(|sample| now.duration_since(sample.at) <= HORIZON)
        {
            by_metric
                .entry(sample.metric)
                .or_default()
                .push(sample.rate);
        }
        by_metric
            .into_iter()
            .filter_map(|(metric, mut values)| {
                if values.len() < MIN_SAMPLES {
                    return None;
                }
                values.sort_by(f64::total_cmp);
                let percentile = |p: f64| values[((values.len() - 1) as f64 * p).round() as usize];
                Some(PerformanceSummary {
                    metric,
                    samples: values.len(),
                    p10: percentile(0.1),
                    p50: percentile(0.5),
                    p95: percentile(0.95),
                })
            })
            .collect()
    }

    pub(crate) fn work(&self, metric: PerformanceMetric, work: f64, elapsed: Duration) {
        self.record_since(
            metric,
            work / elapsed.as_secs_f64(),
            Instant::now() - elapsed,
            elapsed.as_secs_f64() * 1000.0,
            None,
            work,
        );
    }

    /// Successful unary requests have completion rate, never invented TTFT/TPS.
    pub(crate) fn unary(&self, path: &str, value: &Value, elapsed: Duration) {
        self.jobs(elapsed);
        let seconds = elapsed.as_secs_f64();
        let started = Instant::now() - elapsed;
        let record = |metric, rate, work| {
            self.record_since(metric, rate, started, seconds * 1000.0, None, work)
        };
        match path {
            "/v1/embeddings" => {
                let observed = OpenAIEmbeddingsObserver::default()
                    .observe(value, elapsed)
                    .finish(elapsed, Outcome::Completed);
                if let Some(tokens) = observed.input_tokens {
                    record(
                        PerformanceMetric::EmbeddingTokensPerSecond,
                        tokens as f64 / seconds,
                        tokens as f64,
                    );
                }
            }
            "/v1/images/generations" => {
                let observed = OpenAIImagesObserver::default()
                    .observe(value, elapsed)
                    .finish(elapsed, Outcome::Completed);
                if let Some(images) = observed.output_count {
                    record(
                        PerformanceMetric::ImagesPerSecond,
                        images as f64 / seconds,
                        images as f64,
                    );
                }
            }
            "/v1/audio/transcriptions" => {
                let observed = OpenAITranscriptionsObserver::default()
                    .observe(value, elapsed)
                    .finish(elapsed, Outcome::Completed);
                if let Some(audio_seconds) = observed.duration_seconds {
                    record(
                        PerformanceMetric::AudioSecondsPerSecond,
                        audio_seconds / seconds,
                        audio_seconds,
                    );
                }
            }
            _ => {}
        }
    }

    fn jobs(&self, elapsed: Duration) {
        self.record_since(
            PerformanceMetric::JobsPerSecond,
            1.0 / elapsed.as_secs_f64(),
            Instant::now() - elapsed,
            elapsed.as_secs_f64() * 1000.0,
            None,
            1.0,
        );
    }

    fn generation_since(
        &self,
        observation: GenerationObservation,
        started: Instant,
        elapsed: Duration,
    ) {
        // A final usage total is sufficient for exact request output throughput,
        // including prefill/lease wait. It cannot establish decode-only TPS:
        // text chunks may commit several tokens and lack per-commit usage.
        if observation.outcome == Outcome::Completed
            && observation.finished
            && !observation.multiple_choices
            && !observation.backpressured
        {
            if let Some(tokens) = observation.output_tokens.filter(|tokens| *tokens > 0) {
                self.record_since(
                    PerformanceMetric::OutputTokensPerSecond,
                    tokens as f64 / elapsed.as_secs_f64(),
                    started,
                    elapsed.as_secs_f64() * 1000.0,
                    observation.ttft_ms,
                    tokens as f64,
                );
            }
        }
        if let Some(tps) = observation.generation_tps {
            self.record_since(
                PerformanceMetric::GenerationTokensPerSecond,
                tps,
                started,
                elapsed.as_secs_f64() * 1000.0,
                observation.ttft_ms,
                observation.output_tokens.unwrap_or(0) as f64,
            );
        }
    }

    pub(crate) fn failure(&self, started: Instant) {
        let mut failures = self.failures.lock().unwrap();
        if failures.len() == CAPACITY {
            failures.pop_front();
        }
        failures.push_back(started);
    }

    /// Controller windows are allocation-local. A completion of a request that
    /// straddled a weight change is deliberately excluded, even after a long gap.
    pub(crate) fn measure_since(&self, since: Instant, metric: PerformanceMetric) -> Measurement {
        let samples = self.samples.lock().unwrap();
        let fresh: Vec<_> = samples
            .iter()
            .filter(|s| s.started >= since && s.metric == metric)
            .collect();
        let pct = |mut values: Vec<f64>, p: f64| {
            values.sort_by(f64::total_cmp);
            if values.is_empty() {
                0.0
            } else {
                values[((values.len() - 1) as f64 * p).round() as usize]
            }
        };
        Measurement {
            samples: fresh.len(),
            rate: pct(fresh.iter().map(|s| s.rate).collect(), 0.5),
            latency_ms: pct(fresh.iter().map(|s| s.latency_ms).collect(), 0.95),
            ttft_ms: pct(fresh.iter().filter_map(|s| s.ttft_ms).collect(), 0.95),
            work: pct(fresh.iter().map(|s| s.work).collect(), 0.5),
            failures: self
                .failures
                .lock()
                .unwrap()
                .iter()
                .filter(|&&at| at >= since)
                .count(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct Measurement {
    pub samples: usize,
    pub rate: f64,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub work: f64,
    pub failures: usize,
}

/// Lives on the producer thread. An adapter/client abandoning the native stream
/// drops this without a successful outcome, so partial generations cannot win.
pub(crate) struct NativeObservation {
    stats: Arc<super::stats::ModelStats>,
    backpressured: Arc<AtomicBool>,
    started: Instant,
    observer: Option<OpenAICompletionObserver>,
    complete: bool,
    failed: bool,
}

impl NativeObservation {
    pub(crate) fn new(
        stats: Arc<super::stats::ModelStats>,
        backpressured: Arc<AtomicBool>,
    ) -> Self {
        Self {
            stats,
            backpressured,
            started: Instant::now(),
            observer: None,
            complete: false,
            failed: false,
        }
    }

    pub(crate) fn wrap<S>(self, predictions: S) -> impl Stream<Item = Result<Prediction, MunaError>>
    where
        S: Stream<Item = Result<Prediction, MunaError>>,
    {
        futures_util::stream::unfold(
            (Box::pin(predictions), self),
            |(mut predictions, mut observation)| async move {
                match predictions.next().await {
                    Some(item) => {
                        match &item {
                            Ok(prediction) => observation.observe(prediction),
                            Err(_) => observation.failed = true,
                        }
                        Some((item, (predictions, observation)))
                    }
                    None => {
                        observation.complete = true;
                        drop(observation);
                        None
                    }
                }
            },
        )
    }

    fn observe(&mut self, prediction: &Prediction) {
        self.failed |= prediction.error.is_some();
        for result in prediction.results.iter().flatten() {
            let NativeValue::Dict(map) = result else {
                continue;
            };
            if !matches!(
                map.get("object").and_then(Value::as_str),
                Some("chat.completion.chunk" | "chat.completion")
            ) {
                continue;
            }
            // Only the small protocol metadata is cloned, never embeddings,
            // image buffers, or arbitrary output tensors.
            let value = json!({
                "object": map.get("object"),
                "choices": map.get("choices"),
                "usage": map.get("usage"),
            });
            let observer = self
                .observer
                .take()
                .unwrap_or_else(|| OpenAICompletionObserver::native(true));
            self.observer = Some(
                observer
                    .observe_prediction(&value, prediction.latency)
                    .observe(&value, self.started.elapsed()),
            );
        }
    }
}

impl Drop for NativeObservation {
    fn drop(&mut self) {
        let outcome = if self.failed {
            Outcome::Failed
        } else if self.complete {
            Outcome::Completed
        } else {
            Outcome::Incomplete
        };
        if outcome == Outcome::Completed {
            self.stats.performance.jobs(self.started.elapsed());
        } else {
            self.stats.performance.failure(self.started);
        }
        if let Some(mut observer) = self.observer.take() {
            if self.backpressured.load(Ordering::Relaxed) {
                observer.backpressure();
            }
            self.stats.performance.generation_since(
                observer.finish(self.started.elapsed(), outcome),
                self.started,
                self.started.elapsed(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_have_independent_sample_floors_and_units() {
        let window = PerformanceWindow::default();
        for _ in 0..5 {
            window.unary(
                "/v1/embeddings",
                &json!({"usage":{"prompt_tokens":100}}),
                Duration::from_secs(2),
            );
        }
        for _ in 0..4 {
            window.unary(
                "/v1/images/generations",
                &json!({"data":[{},{}]}),
                Duration::from_secs(4),
            );
        }
        let metrics = window.summarize();
        assert_eq!(
            metrics
                .iter()
                .find(|m| m.metric == PerformanceMetric::EmbeddingTokensPerSecond)
                .unwrap()
                .p50,
            50.0
        );
        assert!(!metrics
            .iter()
            .any(|m| m.metric == PerformanceMetric::ImagesPerSecond));
        assert!(!metrics
            .iter()
            .any(|m| m.metric == PerformanceMetric::GenerationTokensPerSecond));
    }

    #[test]
    fn invalid_and_expired_measurements_do_not_enter_percentiles() {
        let window = PerformanceWindow::default();
        for value in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            window.record(PerformanceMetric::JobsPerSecond, value);
        }
        for _ in 0..5 {
            window.samples.lock().unwrap().push_back(Sample {
                started: Instant::now() - HORIZON - Duration::from_secs(2),
                latency_ms: 1.0,
                ttft_ms: None,
                work: 1.0,
                at: Instant::now() - HORIZON - Duration::from_secs(1),
                metric: PerformanceMetric::JobsPerSecond,
                rate: 1.0,
            });
        }
        assert!(window.summarize().is_empty());
    }

    fn prediction(tokens: u64, latency: f64, finished: bool) -> Prediction {
        let mut prediction: Prediction = serde_json::from_value(json!({
            "id":"test", "tag":"@test/model", "created":"2026-11-30T00:00:00Z", "latency":latency
        }))
        .unwrap();
        let value = json!({
            "object":"chat.completion.chunk",
            "choices":[{"index":0,"delta":{"content":"not retained"},
                "finish_reason":if finished { json!("stop") } else { Value::Null }}],
            "usage":{"completion_tokens":tokens}
        });
        prediction.results = Some(vec![NativeValue::Dict(value.as_object().unwrap().clone())]);
        prediction
    }

    #[tokio::test]
    async fn native_streams_record_exact_commit_tps_and_never_retain_text() {
        let stats = Arc::new(super::super::stats::ModelStats::new());
        for _ in 0..5 {
            let observed = NativeObservation::new(stats.clone(), Arc::new(AtomicBool::new(false)));
            let stream = observed.wrap(futures_util::stream::iter([
                Ok(prediction(5, 100.0, false)),
                Ok(prediction(12, 200.0, true)),
            ]));
            let _ = stream.collect::<Vec<_>>().await;
        }
        let summary = stats.performance.summarize();
        let generated = summary
            .iter()
            .find(|item| item.metric == PerformanceMetric::GenerationTokensPerSecond)
            .unwrap();
        assert_eq!(generated.samples, 5);
        assert_eq!(generated.p50, 120.0);
        assert!(!serde_json::to_string(&summary)
            .unwrap()
            .contains("not retained"));
    }

    #[tokio::test]
    async fn cancelled_failed_and_backpressured_streams_cannot_report_healthy_tps() {
        let stats = Arc::new(super::super::stats::ModelStats::new());
        for _ in 0..5 {
            let mut stream = Box::pin(
                NativeObservation::new(stats.clone(), Arc::new(AtomicBool::new(false))).wrap(
                    futures_util::stream::iter([
                        Ok(prediction(5, 100.0, false)),
                        Ok(prediction(12, 200.0, true)),
                    ]),
                ),
            );
            let _ = stream.next().await;
            drop(stream);
            let stream = NativeObservation::new(stats.clone(), Arc::new(AtomicBool::new(false)))
                .wrap(futures_util::stream::iter([
                    Ok(prediction(5, 100.0, false)),
                    Err(MunaError::Native("failed".into())),
                ]));
            let _ = stream.collect::<Vec<_>>().await;
            let stream = NativeObservation::new(stats.clone(), Arc::new(AtomicBool::new(true)))
                .wrap(futures_util::stream::iter([
                    Ok(prediction(5, 100.0, false)),
                    Ok(prediction(12, 200.0, true)),
                ]));
            let _ = stream.collect::<Vec<_>>().await;
        }
        assert!(!stats
            .performance
            .summarize()
            .iter()
            .any(|item| item.metric == PerformanceMetric::GenerationTokensPerSecond));
        let jobs = stats
            .performance
            .summarize()
            .into_iter()
            .find(|item| item.metric == PerformanceMetric::JobsPerSecond)
            .unwrap();
        assert_eq!(jobs.samples, 5); // Only the completed, backpressured requests.
    }

    #[test]
    fn final_only_usage_measures_request_throughput_without_inventing_decode_tps() {
        let elapsed = Duration::from_secs(2);
        let observer = OpenAICompletionObserver::native(true)
            .observe_prediction(&json!({"choices":[{"index":0,"delta":{"content":"several tokens"}}]}), Some(100.0))
            .observe(&json!({"choices":[{"index":0,"delta":{"content":"several tokens"}}]}), Duration::from_millis(100))
            .observe_prediction(&json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":120}}), Some(2000.0))
            .observe(&json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":120}}), elapsed);
        let observation = observer.finish(elapsed, Outcome::Completed);
        assert!(observation.generation_tps.is_none());
        let window = PerformanceWindow::default();
        let started = Instant::now() - elapsed;
        window.generation_since(observation, started, elapsed);
        let measured = window.measure_since(started, PerformanceMetric::OutputTokensPerSecond);
        assert_eq!(measured.samples, 1);
        assert_eq!(measured.rate, 60.0);
        assert_eq!(measured.work, 120.0);
        assert_eq!(measured.ttft_ms, 100.0);
        assert_eq!(
            window
                .measure_since(started, PerformanceMetric::GenerationTokensPerSecond)
                .samples,
            0
        );
    }

    #[test]
    fn allocation_epoch_excludes_requests_that_started_under_old_weights() {
        let window = PerformanceWindow::default();
        let now = Instant::now();
        window.record_since(
            PerformanceMetric::GenerationTokensPerSecond,
            100.0,
            now - Duration::from_secs(20),
            100.0,
            Some(10.0),
            100.0,
        );
        window.record_since(
            PerformanceMetric::GenerationTokensPerSecond,
            50.0,
            now,
            100.0,
            Some(10.0),
            100.0,
        );
        let m = window.measure_since(now, PerformanceMetric::GenerationTokensPerSecond);
        assert_eq!(m.samples, 1);
        assert_eq!(m.rate, 50.0);
        assert_eq!(
            window
                .measure_since(now, PerformanceMetric::AudioSecondsPerSecond)
                .samples,
            0
        );
    }
}
