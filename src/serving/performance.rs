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
use muna::types::Prediction;
use muna::MunaError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use muna::beta::observers::{
    GenerationObservation, Observer, OpenAICompletionObserver,
    OpenAIEmbeddingsObserver, OpenAIImagesObserver,
    OpenAITranscriptionsObserver, Outcome, SpeechObservation,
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

    /// Speech throughput uses native prediction time; service latency remains
    /// the caller's elapsed time, including encoding. No buffered clip has TTFA.
    pub(crate) fn speech(&self, observation: SpeechObservation, started: Instant) {
        if observation.outcome != Outcome::Completed {
            self.failure(started);
            return;
        }
        self.record_since(
            PerformanceMetric::JobsPerSecond,
            1000.0 / observation.elapsed_ms,
            started,
            observation.elapsed_ms,
            None,
            1.0,
        );
        if let (Some(seconds), Some(rate)) = (
            observation.duration_seconds,
            observation.audio_seconds_per_second,
        ) {
            self.record_since(
                PerformanceMetric::AudioSecondsPerSecond,
                rate,
                started,
                observation.elapsed_ms,
                None,
                seconds,
            );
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
        // Whole-request throughput includes prefill/lease wait. The SDK also
        // measures approximate generation TPS over the native content span,
        // including when usage is only reported in the final frame.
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

/// Native progress shared with the HTTP body for routed stream diagnostics.
#[derive(Default)]
pub(crate) struct NativeStreamProgress {
    pub first_frame: Option<Instant>,
    pub last_frame: Option<Instant>,
    pub completion_id: Option<String>,
    pub outcome: Option<Outcome>,
}

impl NativeStreamProgress {
    fn observe(&mut self, prediction: &Prediction) {
        let now = Instant::now();
        self.first_frame.get_or_insert(now);
        self.last_frame = Some(now);
        if self.completion_id.is_some() {
            return;
        }
        self.completion_id = prediction.results.iter().flatten().find_map(|value| {
            let muna::Value::Dict(fields) = value else {
                return None;
            };
            let id = fields.get("id")?.as_str()?;
            uuid::Uuid::parse_str(id.strip_prefix("chatcmpl-")?).ok()?;
            Some(id.to_owned())
        });
    }
}

/// Lives on the producer thread. An adapter/client abandoning the native stream
/// drops this without a successful outcome, so partial generations cannot win.
pub(crate) struct NativeObservation {
    stats: Arc<super::stats::ModelStats>,
    backpressured: Arc<AtomicBool>,
    started: Instant,
    observer: OpenAICompletionObserver,
    progress: Option<Arc<Mutex<NativeStreamProgress>>>,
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
            observer: OpenAICompletionObserver::default(),
            progress: None,
            complete: false,
            failed: false,
        }
    }

    pub(crate) fn track_stream(mut self, progress: Arc<Mutex<NativeStreamProgress>>) -> Self {
        self.progress = Some(progress);
        self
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
        if let Some(progress) = &self.progress {
            progress.lock().unwrap().observe(prediction);
        }
        self.observer =
            std::mem::take(&mut self.observer).observe(prediction, self.started.elapsed());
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
        if let Some(progress) = &self.progress {
            progress.lock().unwrap().outcome = Some(outcome);
        }
        if outcome == Outcome::Completed {
            self.stats.performance.jobs(self.started.elapsed());
        } else {
            self.stats.performance.failure(self.started);
        }
        let mut observer = std::mem::take(&mut self.observer);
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

#[cfg(test)]
mod tests {
    use super::*;
    use muna::types::Value as NativeValue;
    use serde_json::json;

    fn speech_observation(outcome: Outcome) -> SpeechObservation {
        SpeechObservation {
            outcome,
            duration_seconds: Some(4.0),
            native_latency_ms: Some(1000.0),
            elapsed_ms: 2000.0,
            rtf: Some(0.25),
            audio_seconds_per_second: Some(4.0),
        }
    }

    #[test]
    fn speech_records_native_audio_rate_and_separate_service_latency() {
        let window = PerformanceWindow::default();
        let started = Instant::now() - Duration::from_secs(2);
        for _ in 0..5 {
            window.speech(speech_observation(Outcome::Completed), started);
        }
        let measured = window.measure_since(started, PerformanceMetric::AudioSecondsPerSecond);
        assert_eq!(measured.samples, 5);
        assert_eq!(measured.rate, 4.0);
        assert_eq!(measured.work, 4.0);
        assert_eq!(measured.latency_ms, 2000.0);
        assert_eq!(measured.ttft_ms, 0.0);
        let jobs = window.measure_since(started, PerformanceMetric::JobsPerSecond);
        assert_eq!(jobs.samples, 5);
        assert_eq!(jobs.rate, 0.5);
        assert_eq!(window.summarize().len(), 2);
        assert!(!window.summarize().iter().any(|sample| {
            sample.metric == PerformanceMetric::GenerationTokensPerSecond
        }));
        assert_eq!(window.measure_since(started + Duration::from_millis(1),
            PerformanceMetric::AudioSecondsPerSecond).samples, 0);
    }

    #[test]
    fn speech_failures_and_missing_native_timing_never_report_healthy_audio_rates() {
        let window = PerformanceWindow::default();
        let started = Instant::now();
        for outcome in [Outcome::Failed, Outcome::Incomplete] {
            window.speech(speech_observation(outcome), started);
        }
        let mut missing = speech_observation(Outcome::Completed);
        missing.native_latency_ms = None;
        missing.audio_seconds_per_second = None;
        missing.rtf = None;
        window.speech(missing, started);
        let measured = window.measure_since(started, PerformanceMetric::AudioSecondsPerSecond);
        assert_eq!(measured.samples, 0);
        assert_eq!(measured.failures, 2);
        assert_eq!(window.measure_since(started, PerformanceMetric::JobsPerSecond).samples, 1);
    }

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
    async fn native_streams_record_approximate_generation_tps_and_never_retain_text() {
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
        assert_eq!(generated.p50, 170.0);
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
    fn final_only_usage_measures_generation_and_whole_request_throughput() {
        let elapsed = Duration::from_secs(2);
        let mut terminal = prediction(120, 2000.0, true);
        if let NativeValue::Dict(value) = &mut terminal.results.as_mut().unwrap()[0] {
            value["choices"][0]["delta"] = json!({});
        }
        let mut first = prediction(0, 100.0, false);
        let mut last = prediction(0, 1100.0, false);
        for frame in [&mut first, &mut last] {
            if let NativeValue::Dict(value) = &mut frame.results.as_mut().unwrap()[0] {
                value.remove("usage");
            }
        }
        let observer = OpenAICompletionObserver::default()
            .observe(&first, Duration::from_millis(100))
            .observe(&last, Duration::from_millis(1100))
            .observe(&terminal, elapsed);
        let observation = observer.finish(elapsed, Outcome::Completed);
        assert_eq!(observation.generation_tps, Some(120.0));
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
                .rate,
            120.0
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
