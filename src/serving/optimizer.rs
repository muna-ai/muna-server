/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Conservative, node-local coordinate search. Every comparison is A-B-A-B,
//! with fresh native observations for each allocation. No traffic is generated.

use super::performance::{Measurement, PerformanceMetric};
use serde::Serialize;
use std::time::{Duration, Instant};

const MIN_ACTIVE: f64 = 30.0;
const MAX_ACTIVE: f64 = 300.0;
const IDLE_RESET: Duration = Duration::from_secs(30);
const RETRY: Duration = Duration::from_secs(300);
const MIN_SAMPLES: usize = 5;
const GAIN: f64 = 1.02;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ControllerReport {
    pub revision: u64,
    pub mode: &'static str,
    pub phase: &'static str,
    pub reason: String,
    pub group: Vec<String>,
    pub epoch: u64,
    pub active_seconds: f64,
    pub trials: u64,
    pub accepted: u64,
    pub incumbent_weight: u32,
    pub metric: PerformanceMetric,
    pub measurement: Measurement,
    pub reference_rate: Option<f64>,
    pub score: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Reference,
    Trial,
    Recheck,
    Confirm,
    Settled,
}
impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Trial => "trial",
            Self::Recheck => "recheck",
            Self::Confirm => "confirm",
            Self::Settled => "settled",
        }
    }
}

pub(crate) struct Controller {
    pub fingerprint: String,
    pub weights: Vec<u32>,
    pub incumbent: Vec<u32>,
    pub since: Instant,
    phase: Phase,
    last_tick: Instant,
    last_busy: Instant,
    active: f64,
    occupancy: Vec<f64>,
    base_occupancy: Vec<f64>,
    anchor: Option<Vec<Measurement>>,
    reference: Vec<Measurement>,
    first_trial: Vec<Measurement>,
    recheck: Vec<Measurement>,
    neighbor: usize,
    retry_at: Instant,
    pub reason: String,
    pub epoch: u64,
    pub trials: u64,
    pub accepted: u64,
}

pub(crate) fn geomean(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<_> = values.collect();
    if values.is_empty() || values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return 0.0;
    }
    (values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp()
}

/// Keep a common TP-group weight; floors are weights, not reservations. Corby
/// remains work-conserving when a group is idle. Manual ratios bypass this floor.
fn normalize(weights: &[f64]) -> Vec<u32> {
    let total: f64 = weights.iter().sum();
    weights
        .iter()
        .map(|w| {
            (w / total * weights.len() as f64 * 1000.0)
                .round()
                .max(100.0) as u32
        })
        .collect()
}

fn neighbor(weights: &[u32], index: usize) -> Vec<u32> {
    let n = weights.len();
    let receiver = index / (n - 1);
    let offset = index % (n - 1);
    let donor = if offset >= receiver {
        offset + 1
    } else {
        offset
    };
    let mut next: Vec<_> = weights.iter().map(|w| *w as f64).collect();
    next[receiver] *= 1.25;
    next[donor] /= 1.25;
    normalize(&next)
}

impl Controller {
    pub fn new(fingerprint: String, n: usize, now: Instant) -> Self {
        Self {
            fingerprint,
            weights: vec![1000; n],
            incumbent: vec![1000; n],
            since: now,
            phase: Phase::Reference,
            last_tick: now,
            last_busy: now,
            active: 0.0,
            occupancy: vec![0.0; n],
            base_occupancy: vec![0.0; n],
            anchor: None,
            reference: vec![],
            first_trial: vec![],
            recheck: vec![],
            neighbor: 0,
            retry_at: now,
            reason: "collecting equal-weight reference".into(),
            epoch: 1,
            trials: 0,
            accepted: 0,
        }
    }

    pub fn applied(&mut self, now: Instant) {
        self.since = now;
        self.last_tick = now;
        self.active = 0.0;
        self.occupancy.fill(0.0);
        self.epoch += 1;
    }

    fn transition(&mut self, phase: Phase, weights: Vec<u32>, now: Instant, reason: &str) {
        self.phase = phase;
        self.weights = weights;
        self.reason = reason.into();
        self.applied(now);
    }

    pub fn pause(&mut self, now: Instant, reason: &str) {
        if self.neighbor >= self.weights.len() * self.weights.len().saturating_sub(1) {
            self.neighbor = 0;
        }
        self.transition(Phase::Reference, self.incumbent.clone(), now, reason);
    }

    fn reject(&mut self, now: Instant, reason: &str) {
        self.neighbor += 1;
        self.next(now, reason);
    }

    fn next(&mut self, now: Instant, reason: &str) {
        if self.neighbor >= self.weights.len() * self.weights.len().saturating_sub(1) {
            self.retry_at = now + RETRY;
            self.transition(Phase::Settled, self.incumbent.clone(), now, reason);
        } else {
            self.transition(Phase::Reference, self.incumbent.clone(), now, reason);
        }
    }

    fn safe(&self, trial: &[Measurement], reference: &[Measurement]) -> bool {
        let Some(anchor) = &self.anchor else {
            return false;
        };
        trial.iter().zip(reference).zip(anchor).all(|((t, r), a)| {
            t.failures == 0
                && t.rate >= a.rate * 0.90
                && (a.ttft_ms <= 0.0 || t.ttft_ms <= a.ttft_ms * 1.25 + 5.0)
                && (r.ttft_ms <= 0.0 || t.ttft_ms <= r.ttft_ms * 1.25 + 5.0)
                && (a.latency_ms <= 0.0 || t.latency_ms <= a.latency_ms * 1.25 + 5.0)
                && (r.work <= 0.0 || (0.75..=1.25).contains(&(t.work / r.work)))
        })
    }

    /// No samples is unknown, never zero. Busy time without completions still
    /// advances the bounded trial watchdog; wall time spent idle does not.
    pub fn tick(&mut self, now: Instant, busy: &[bool], samples: &[Measurement]) {
        let dt = now
            .saturating_duration_since(self.last_tick)
            .as_secs_f64()
            .min(2.0);
        self.last_tick = now;
        if !busy.iter().any(|b| *b) {
            // A completed search keeps its cooldown across quiet traffic. Do
            // not turn the exhausted neighbor cursor into a new trial index.
            if self.phase == Phase::Settled {
                return;
            }
            if self.weights != self.incumbent
                || (self.active > 0.0 && now.duration_since(self.last_busy) >= IDLE_RESET)
            {
                self.pause(
                    now,
                    "idle; retaining incumbent and discarding unfinished comparison",
                );
            }
            return;
        }
        self.last_busy = now;
        if self.phase == Phase::Settled {
            if now >= self.retry_at {
                self.neighbor = 0;
                self.pause(now, "periodic exploration under load");
            }
            return;
        }
        self.active += dt;
        for (occupied, busy) in self.occupancy.iter_mut().zip(busy) {
            if *busy {
                *occupied += dt;
            }
        }
        if self.active >= MAX_ACTIVE {
            if self.phase == Phase::Reference {
                self.retry_at = now + RETRY;
                self.transition(
                    Phase::Settled,
                    self.incumbent.clone(),
                    now,
                    "insufficient fresh evidence after five active minutes; retaining incumbent",
                );
            } else {
                self.reject(now, "trial timed out; restored incumbent");
            }
            return;
        }
        if self.weights.len() < 2
            || self.occupancy.iter().any(|active| *active < MIN_ACTIVE)
            || samples
                .iter()
                .any(|m| m.samples < MIN_SAMPLES || m.rate <= 0.0)
        {
            return;
        }
        match self.phase {
            Phase::Reference => {
                if samples.iter().any(|m| m.failures > 0) {
                    self.pause(now, "reference has failures; waiting for a clean window");
                    return;
                }
                self.anchor.get_or_insert_with(|| samples.to_vec());
                self.reference = samples.to_vec();
                self.base_occupancy = self.occupancy.iter().map(|o| o / self.active).collect();
                self.trials += 1;
                self.transition(
                    Phase::Trial,
                    neighbor(&self.incumbent, self.neighbor),
                    now,
                    "evaluating candidate",
                );
            }
            Phase::Trial | Phase::Confirm => {
                let comparable_load = self
                    .occupancy
                    .iter()
                    .zip(&self.base_occupancy)
                    .all(|(o, b)| (o / self.active - b).abs() <= 0.25);
                let reference = if self.phase == Phase::Trial {
                    &self.reference
                } else {
                    &self.recheck
                };
                let gain = geomean(samples.iter().zip(reference).map(|(m, r)| m.rate / r.rate));
                if !comparable_load || !self.safe(samples, reference) || gain < GAIN {
                    self.reject(
                        now,
                        "candidate failed gain, workload, or regression guard; restored incumbent",
                    );
                } else if self.phase == Phase::Trial {
                    self.first_trial = samples.to_vec();
                    self.transition(
                        Phase::Recheck,
                        self.incumbent.clone(),
                        now,
                        "rechecking incumbent to detect workload drift",
                    );
                } else {
                    self.incumbent = self.weights.clone();
                    self.accepted += 1;
                    self.neighbor = 0;
                    tracing::info!(weights = ?self.incumbent, gain, accepted = self.accepted, "accepted Corby allocation");
                    self.next(now, "confirmed geometric-mean improvement");
                }
            }
            Phase::Recheck => {
                let stable = samples
                    .iter()
                    .zip(&self.reference)
                    .all(|(m, r)| m.failures == 0 && (0.9..=1.1).contains(&(m.rate / r.rate)));
                let gain = geomean(
                    self.first_trial
                        .iter()
                        .zip(samples)
                        .map(|(m, r)| m.rate / r.rate),
                );
                if !stable || !self.safe(&self.first_trial, samples) || gain < GAIN {
                    self.reject(
                        now,
                        "reference drifted or gain disappeared; restored incumbent",
                    );
                } else {
                    self.recheck = samples.to_vec();
                    self.transition(
                        Phase::Confirm,
                        neighbor(&self.incumbent, self.neighbor),
                        now,
                        "confirming candidate in a second fresh window",
                    );
                }
            }
            Phase::Settled => {}
        }
    }

    pub fn report(
        &self,
        index: usize,
        revision: u64,
        group: &[String],
        metric: PerformanceMetric,
        measurement: Measurement,
    ) -> ControllerReport {
        ControllerReport {
            revision,
            mode: "automatic",
            phase: self.phase.name(),
            reason: self.reason.clone(),
            group: group.to_vec(),
            epoch: self.epoch,
            active_seconds: self.active,
            trials: self.trials,
            accepted: self.accepted,
            incumbent_weight: self.incumbent[index],
            metric,
            measurement,
            reference_rate: self.anchor.as_ref().map(|a| a[index].rate),
            score: self.anchor.as_ref().map(|anchor| {
                geomean(
                    self.reference
                        .iter()
                        .zip(anchor)
                        .map(|(m, a)| m.rate / a.rate),
                )
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn measurements(rates: &[f64]) -> Vec<Measurement> {
        rates
            .iter()
            .map(|rate| Measurement {
                samples: 5,
                rate: *rate,
                work: 100.0,
                ..Default::default()
            })
            .collect()
    }
    fn window(c: &mut Controller, clock: &mut Instant, rates: &[f64]) {
        for _ in 0..31 {
            *clock += Duration::from_secs(1);
            c.tick(*clock, &vec![true; rates.len()], &measurements(rates));
        }
    }
    #[test]
    fn settled_search_survives_idle_and_restarts_from_a_valid_neighbor() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        for _ in 0..4 {
            window(&mut c, &mut now, &[100.0, 100.0]);
        }
        assert_eq!(c.phase, Phase::Settled);
        assert_eq!(c.trials, 2);
        let epoch = c.epoch;
        for _ in 0..600 {
            now += Duration::from_secs(1);
            c.tick(now, &[false, false], &[]);
        }
        assert_eq!(c.phase, Phase::Settled);
        assert_eq!(c.epoch, epoch);
        window(&mut c, &mut now, &[100.0, 100.0]);
        assert_eq!(c.phase, Phase::Trial);
        assert_eq!(c.trials, 3);
        assert_eq!(c.neighbor, 0);
    }

    #[test]
    fn idle_and_missing_samples_never_count_as_zero_throughput() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        for _ in 0..600 {
            now += Duration::from_secs(1);
            c.tick(now, &[false, false], &[]);
        }
        assert_eq!(c.trials, 0);
        assert_eq!(c.weights, vec![1000, 1000]);
        for _ in 0..40 {
            now += Duration::from_secs(1);
            c.tick(
                now,
                &[true, true],
                &[Measurement::default(), Measurement::default()],
            );
        }
        assert_eq!(c.trials, 0);
        assert!(c.active >= 30.0);
    }
    #[test]
    fn requires_two_candidate_windows_and_interleaved_reference() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        window(&mut c, &mut now, &[100.0, 100.0]);
        assert_eq!(c.phase, Phase::Trial);
        window(&mut c, &mut now, &[120.0, 95.0]);
        assert_eq!(c.phase, Phase::Recheck);
        assert_eq!(c.accepted, 0);
        window(&mut c, &mut now, &[100.0, 100.0]);
        assert_eq!(c.phase, Phase::Confirm);
        window(&mut c, &mut now, &[120.0, 95.0]);
        assert_eq!(c.accepted, 1);
        assert!(c.incumbent[0] > c.incumbent[1]);
    }
    #[test]
    fn rejects_ratcheting_degradation_against_fixed_reference() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        window(&mut c, &mut now, &[100.0, 100.0]);
        window(&mut c, &mut now, &[200.0, 89.0]);
        assert_eq!(c.accepted, 0);
        assert_eq!(c.weights, c.incumbent);
    }
    #[test]
    fn busy_without_completions_times_out_and_restores() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        window(&mut c, &mut now, &[100.0, 100.0]);
        for _ in 0..301 {
            now += Duration::from_secs(1);
            c.tick(
                now,
                &[true, true],
                &[Measurement::default(), Measurement::default()],
            );
        }
        assert_eq!(c.weights, c.incumbent);
        assert_eq!(c.accepted, 0);
    }
    #[test]
    fn reference_drift_and_errors_cannot_win() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        window(&mut c, &mut now, &[100.0, 100.0]);
        window(&mut c, &mut now, &[120.0, 100.0]);
        window(&mut c, &mut now, &[120.0, 120.0]);
        assert_eq!(c.accepted, 0);
        assert_eq!(c.weights, c.incumbent);
        let mut m = measurements(&[150.0, 150.0]);
        m[0].failures = 1;
        assert!(!c.safe(&m, &measurements(&[100.0, 100.0])));
    }
    #[test]
    fn heterogeneous_units_cancel_and_all_weights_stay_positive() {
        assert!((geomean([1.2, 1.0, 0.9].into_iter()) - (1.08_f64).powf(1.0 / 3.0)).abs() < 1e-10);
        for index in 0..6 {
            assert!(neighbor(&[100, 1000, 10000], index)
                .iter()
                .all(|w| *w >= 100));
        }
    }
    #[test]
    fn search_finds_a_sensitive_model_without_model_specific_hints() {
        let mut now = Instant::now();
        let mut c = Controller::new("simulation".into(), 3, now);
        let initial = measurements(&[
            100.0 * (1.0 - (-1.0_f64).exp()),
            100.0 * (1.0 - (-4.0_f64).exp()),
            100.0 * (1.0 - (-5.0_f64).exp()),
        ]);
        for _ in 0..1800 {
            let sum = c.weights.iter().sum::<u32>() as f64;
            let rates: Vec<_> = c
                .weights
                .iter()
                .zip([3.0, 12.0, 15.0])
                .map(|(w, sensitivity)| 100.0 * (1.0 - (-sensitivity * (*w as f64) / sum).exp()))
                .collect();
            now += Duration::from_secs(1);
            c.tick(now, &[true, true, true], &measurements(&rates));
        }
        assert!(c.accepted > 0);
        assert!(c.incumbent[0] > c.incumbent[1]);
        let total = c.incumbent.iter().sum::<u32>() as f64;
        let score = geomean(
            c.incumbent
                .iter()
                .zip([3.0, 12.0, 15.0])
                .zip(&initial)
                .map(|((w, k), a)| 100.0 * (1.0 - (-k * (*w as f64) / total).exp()) / a.rate),
        );
        assert!(score > 1.02, "score={score}, weights={:?}", c.incumbent);
    }

    #[test]
    fn short_activity_in_one_model_cannot_be_padded_with_other_models_traffic() {
        let mut now = Instant::now();
        let mut c = Controller::new("a".into(), 2, now);
        for second in 0..40 {
            now += Duration::from_secs(1);
            c.tick(now, &[true, second < 5], &measurements(&[100.0, 100.0]));
        }
        assert_eq!(c.trials, 0);
    }
}
