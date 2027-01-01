//! One admitted queue/worker and presentation policy for typed executors.
use super::pending::ServingHost as HostPool;
use super::pending::{CancelToken, Pop, ServingCharge, WorkerQueue};
use super::statistics::{Counters, WorkStats};
use super::waves::{Phase, Ready};
use super::*;
use crate::model_instance::execution::*;
use crate::state_cache::PrefixSharingScope;
use std::result::Result;
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

mod cohorts;
mod prefixes;

#[derive(Clone, Debug, serde::Serialize)]
pub struct SchedulerSnapshot {
    pub config: WorkerConfig,
    pub queue: super::pending::QueueSnapshot,
    pub host: Option<super::pending::HostBudgetSnapshot>,
    pub active_limit: usize,
    pub cohort_width: usize,
    pub counters: Counters,
}
pub(crate) struct ActiveCharge {
    stats: Arc<WorkStats>,
    blocked_since: Option<Instant>,
}
impl WorkStats {
    pub(crate) fn enter(self: &Arc<Self>) -> ActiveCharge {
        let active = self.active.fetch_add(1, Ordering::AcqRel) + 1;
        self.peak.fetch_max(active, Ordering::AcqRel);
        ActiveCharge {
            stats: self.clone(),
            blocked_since: None,
        }
    }
}
impl ActiveCharge {
    fn park(&mut self) -> Instant {
        *self.blocked_since.get_or_insert_with(|| {
            self.stats.parked.fetch_add(1, Ordering::Relaxed);
            Instant::now()
        })
    }
    fn resume(&mut self) {
        if self.blocked_since.take().is_some() {
            self.stats.parked.fetch_sub(1, Ordering::Relaxed);
        }
    }
}
impl Drop for ActiveCharge {
    fn drop(&mut self) {
        self.resume();
        self.stats.active.fetch_sub(1, Ordering::AcqRel);
    }
}
/// Executor-private physical state is dropped first; its source-reader lease
/// remains until presentation, prompt and transport owners have retired.
pub struct Active<A: Executor> {
    pub state: A::State,
    pub model: A::Model,
    pub cancelled: Arc<AtomicBool>,
    pub errors: event_channel::mpsc::SyncSender<ResponseEvent>,
    pub output: GeneratedText,
    pub prompt: Vec<u32>,
    pub cursor: usize,
    request_id: u64,
    cold_prefix: prefixes::ColdPrefix,
    pub prefix_sharing: Option<PrefixSharingScope>,
    pub packet_presented: bool,
    /// Eligible prefill rounds deferred by decode protection.
    pub prefill_wait_rounds: usize,
    pub token_commit_observed_at: Option<Instant>,
    pub token_observation: Option<GpuTokenObservation>,
    context: usize,
    policy: WorkPolicy,
    active: ActiveCharge,
    _prompt_charge: Option<ServingCharge>,
    _transport: Option<Arc<ServingCharge>>,
    _source_lease: A::Lease,
    _cancel: CancelToken,
    _model_reader: Option<ModelRead>,
    _scope_producer: Option<super::prefix_scope::ScopedProducer>,
}
impl<A: Executor> Active<A> {
    pub fn new(
        job: Scheduled,
        model: A::Model,
        config: WorkerConfig,
        host: &HostPool,
        stats: Arc<WorkStats>,
    ) -> Result<Self, ServiceError> {
        Self::new_at_admission(job, model, config, host, stats, false)
    }
    fn new_at_admission(
        mut job: Scheduled,
        model: A::Model,
        config: WorkerConfig,
        host: &HostPool,
        stats: Arc<WorkStats>,
        idle: bool,
    ) -> Result<Self, ServiceError> {
        // Declared before all other local owners: also last on open/restore
        // refusal, not merely on successful Active construction.
        let scope_producer = job.scope_producer.take();
        let Scheduled {
            id,
            payload,
            metrics,
            events,
            cancelled,
            cancel,
            prompt_admission,
            transport,
            model_reader,
            scope_producer: _,
        } = job;
        let lease = payload.ok_or_else(|| {
            ServiceError::new(
                500,
                "scheduled_payload",
                "scheduled request lost its payload",
            )
        })?;
        let request = &lease.request;
        let prefix_sharing = lease.prefix_sharing;
        let tokenizer = model.model().tokenizer();
        let prompt = if let Some(admission) = &prompt_admission {
            admission.tokenize(
                host,
                &request.model,
                tokenizer.as_ref(),
                &request.input,
                &cancelled,
            )?
        } else {
            // The existing direct diagnostic Scheduled fixtures own their
            // storage outside router admission.
            tokenizer
                .semantic_prompt_tokens(&request.input)
                .map_err(ServiceError::inference)?
        };
        if request.max_tokens == 0
            || request.max_tokens > config.output
            || prompt.is_empty()
            || prompt.len() > config.context
            || prompt
                .len()
                .checked_add(request.max_tokens - 1)
                .is_none_or(|n| n > config.context)
        {
            return Err(ServiceError::new(
                400,
                "context_overflow",
                "request exceeds bounded model context",
            ));
        }
        let close = tokenizer.reasoning_close(&request.input);
        let output = GeneratedText::new(
            tokenizer,
            events.clone(),
            request.stream,
            request.max_tokens,
            prompt.len(),
        )
        .observed_charged(
            metrics.metrics,
            model.model().vocabulary_size(),
            metrics._charges,
        )
        .with_reasoning_close(close)?;
        let (mut state, source_lease) = A::open(&model, &request.model, &cancelled, host)?;
        let cursor = if idle {
            A::restore_idle_prefix(&model, &mut state, &prompt, prefix_sharing, &cancelled)?
        } else {
            A::restore_prefix(&model, &mut state, &prompt, prefix_sharing)?
        };
        Self::validate_restored(&state, prompt.len(), cursor)?;
        let cold_prefix = prefixes::ColdPrefix::initial::<A>(
            &model,
            &state,
            prompt.len(),
            cursor,
            prefix_sharing,
            config.policy,
        );
        let output = output.with_cached_prefix(cursor);
        drop(lease);
        let active = stats.enter();
        Ok(Self {
            state,
            model,
            cancelled,
            errors: events,
            output,
            prompt,
            cursor,
            request_id: id,
            cold_prefix,
            prefix_sharing,
            packet_presented: false,
            prefill_wait_rounds: 0,
            token_commit_observed_at: None,
            token_observation: None,
            context: config.context,
            policy: config.policy,
            active,
            _prompt_charge: prompt_admission.map(|admission| admission.retained),
            _transport: transport,
            _source_lease: source_lease,
            _cancel: cancel,
            _model_reader: model_reader,
            _scope_producer: scope_producer,
        })
    }
    fn validate_restored(
        state: &A::State,
        prompt_len: usize,
        cursor: usize,
    ) -> Result<(), ServiceError> {
        if cursor > prompt_len
            || A::frontier(state) != cursor
            || (cursor == prompt_len && !A::has_feedback(state))
        {
            return Err(ServiceError::new(
                500,
                "prefix_restore",
                "restored prefix differs from executor frontier/feedback",
            ));
        }
        Ok(())
    }
    fn refresh_prefix(&mut self) -> Result<(), ServiceError> {
        if self.cursor == 0
            && self.prefix_sharing.is_some()
            && A::fresh_prefix_reuse(&self.model, &self.state)
        {
            if self.cancelled.load(Ordering::Acquire) {
                return Err(super::dispatch::cancelled_error());
            }
            let cursor = A::restore_prefix(
                &self.model,
                &mut self.state,
                &self.prompt,
                self.prefix_sharing,
            )?;
            Self::validate_restored(&self.state, self.prompt.len(), cursor)?;
            self.cursor = cursor;
            self.output.set_cached_prefix(cursor);
        }
        Ok(())
    }
    pub fn prefill_count(&self) -> usize {
        let remaining = self.prompt.len().saturating_sub(self.cursor);
        match A::prefill(&self.model) {
            Prefill::Chunks(n) => remaining.min(n),
            Prefill::Atomic => remaining,
        }
    }
    /// Whether the current admitted prefill span is followed by another
    /// prefill span. This is scheduler semantics, independent of model/backend.
    pub fn prefill_has_successor(&self) -> bool {
        self.prompt.len().saturating_sub(self.cursor) > self.prefill_count()
    }
    pub fn ready(&self) -> Ready {
        Ready {
            source: A::group(&self.model),
            phase: if self.cursor < self.prompt.len() {
                Phase::Prefill
            } else {
                Phase::Decode
            },
            frontier: A::frontier(&self.state),
            capacity: self.context,
            tokens: if self.cursor < self.prompt.len() {
                self.prefill_count()
            } else {
                1
            },
            // Finite scheduler credit, never a physical workspace quote.
            scratch_bytes: waves::ROW_SCRATCH_CREDIT,
        }
    }
    fn observe_output(&mut self, before: usize, committed: Instant) {
        if self.output.generated_token_count() > before
            && let Some(reader) = &mut self._model_reader
        {
            reader.observe_token(committed);
        }
    }
    fn complete_output(&mut self) {
        if self.prefix_sharing.is_some() && !self.cancelled.load(Ordering::Acquire) {
            // Completion is already published. Optional retention must not
            // change a successful response into an error.
            let _ = A::cache_completed(
                &self.model,
                &self.state,
                &self.prompt,
                self.output.generated_tokens(),
                self.prefix_sharing,
            );
        }
        if let Some(reader) = &mut self._model_reader {
            reader.complete();
        }
    }
    pub fn is_parked(&self) -> bool {
        self.active.blocked_since.is_some()
    }
    pub fn present(&mut self, stats: &WorkStats) -> Result<Presentation, ServiceError> {
        let shown = if self.packet_presented {
            self.output.resume()?
        } else {
            let id = A::selected(&mut self.state)?;
            let before = self.output.generated_token_count();
            let committed = self
                .token_commit_observed_at
                .ok_or_else(missing_observation)?;
            let shown = self
                .output
                .present_observed(id, committed, self.token_observation);
            self.observe_output(before, committed);
            stats.output_tokens.fetch_add(
                (self.output.generated_token_count() - before) as u64,
                Ordering::Relaxed,
            );
            let shown = shown?;
            self.packet_presented = true;
            shown
        };
        if shown == Presentation::Finished {
            self.complete_output();
        }
        if shown == Presentation::Blocked {
            if self.active.park().elapsed() >= Duration::from_secs(30) {
                return Err(ServiceError::new(
                    503,
                    "backpressure_timeout",
                    "client output credit deadline expired",
                ));
            }
        } else {
            self.active.resume();
        }
        Ok(shown)
    }
    /// One existing source quantum, including bounded presentation. Caller
    /// owns fair ordering/attempt accounting; no in-flight future may escape.
    pub fn step(&mut self, stats: &WorkStats) -> Result<Progress, ServiceError> {
        if self.cursor >= self.prompt.len() && (!self.packet_presented || self.is_parked()) {
            match self.present(stats)? {
                Presentation::Finished => return Ok(Progress::Finished),
                Presentation::Blocked => return Ok(Progress::Parked),
                Presentation::Ready => {}
            }
        }
        if self.cancelled.load(Ordering::Acquire) {
            return Ok(Progress::Cancelled);
        }
        let completed = A::single(self)?;
        stats.record(completed.completion);
        self.install(completed.published?, None)?;
        Ok(Progress::Forwarded)
    }
    pub fn install(
        &mut self,
        mut published: Published,
        cohort: Option<FusedCohortObservation>,
    ) -> Result<(), ServiceError> {
        let cache_prefix = if self.cursor < self.prompt.len() {
            let end = self
                .cursor
                .checked_add(published.consumed)
                .filter(|&end| published.consumed != 0 && end <= self.prompt.len())
                .ok_or_else(|| {
                    ServiceError::new(
                        500,
                        "source_progress",
                        "published prompt progress exceeds its original input",
                    )
                })?;
            self.cursor = end;
            !published.readout
        } else if published.consumed != 1 {
            return Err(ServiceError::new(
                500,
                "source_progress",
                "feedback publication must consume one original token",
            ));
        } else {
            false
        };
        if cache_prefix && self.prefix_sharing.is_some() {
            A::cache_prefix(
                &self.model,
                &self.state,
                &self.prompt[..self.cursor],
                self.prompt.len() - self.cursor,
                self.cold_prefix.demands(self.cursor),
                self.prefix_sharing,
            )?;
        }
        if published.readout {
            if let Some(observation) = &mut published.observation {
                observation.fused_cohort = cohort;
            }
            self.token_observation = published.observation;
            self.token_commit_observed_at = Some(published.observed_at);
            self.packet_presented = false;
            debug_assert!(!self.is_parked());
        }
        Ok(())
    }
}
fn missing_observation() -> ServiceError {
    ServiceError::new(
        500,
        "missing_commit_observation",
        "committed packet has no publication observation",
    )
}
fn terminal_error(events: &event_channel::mpsc::SyncSender<ResponseEvent>, error: ServiceError) {
    events.fail_terminal(ResponseEvent::Error(error));
}

pub fn fail<A: Executor>(row: &Active<A>, stats: &WorkStats, error: ServiceError) {
    if error.status == 499 && error.code == "cancelled" {
        stats.cancelled.fetch_add(1, Ordering::Relaxed);
    } else {
        stats.failed.fetch_add(1, Ordering::Relaxed);
    }
    terminal_error(&row.errors, error);
}
fn eligible<A: Executor>(
    mut row: Active<A>,
    parked: &mut VecDeque<Active<A>>,
    stats: &WorkStats,
) -> Option<Active<A>> {
    if row.cancelled.load(Ordering::Acquire) {
        terminal_error(&row.errors, super::dispatch::cancelled_error());
        stats.cancelled.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if row.cursor < row.prompt.len() || (row.packet_presented && !row.is_parked()) {
        return Some(row);
    }
    match row.present(stats) {
        Ok(Presentation::Ready) => Some(row),
        Ok(Presentation::Blocked) => {
            parked.push_back(row);
            None
        }
        Ok(Presentation::Finished) => {
            stats.attempted.fetch_add(1, Ordering::Relaxed);
            stats.completed.fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(error) => {
            stats.attempted.fetch_add(1, Ordering::Relaxed);
            fail(&row, stats, error);
            None
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Forwarded,
    Finished,
    Parked,
    Cancelled,
}
pub fn advance_single<A: Executor>(
    row: Active<A>,
    active: &mut VecDeque<Active<A>>,
    stats: &WorkStats,
) {
    let Some(mut row) = eligible(row, active, stats) else {
        return;
    };
    if matches!(row.policy, WorkPolicy::Sequential)
        && let Err(error) = row.refresh_prefix()
    {
        fail(&row, stats, error);
        return;
    }
    stats.attempted.fetch_add(1, Ordering::Relaxed);
    match row.step(stats) {
        Ok(Progress::Parked) => active.push_back(row),
        Ok(Progress::Cancelled) => {
            terminal_error(&row.errors, super::dispatch::cancelled_error());
            stats.cancelled.fetch_add(1, Ordering::Relaxed);
        }
        Ok(progress) => {
            stats.completed.fetch_add(1, Ordering::Relaxed);
            if progress == Progress::Forwarded {
                // Independent rows can deliver before a slow peer runs. Keep
                // cohort members and their retries at the same round boundary.
                let next = match row.policy {
                    WorkPolicy::Sequential
                    | WorkPolicy::Waves(WavePolicy {
                        cohorts: Cohorts::None,
                        ..
                    }) => eligible(row, active, stats),
                    WorkPolicy::Waves(_) => Some(row),
                };
                if let Some(row) = next {
                    active.push_back(row);
                }
            }
        }
        Err(error) => fail(&row, stats, error),
    }
}

pub(super) struct ActiveFinite {
    job: super::FiniteJob,
    _active: ActiveCharge,
}

pub(super) struct WorkerGroup<A: Executor> {
    pub(super) models: Arc<super::registry::Registry<A>>,
    pub(super) host: HostPool,
    pub(super) stats: Arc<WorkStats>,
    pub(super) config: WorkerConfig,
    pub(super) _inventory: Arc<super::dispatch::WorkerInventory>,
}
pub(super) struct WorkerCaptures<A: Executor> {
    pub(super) queue: WorkerQueue<Work>,
    pub(super) group: Arc<WorkerGroup<A>>,
}
impl<A: Executor> WorkerCaptures<A> {
    pub(super) fn run(self) {
        let _worker = super::WorkerScope::enter();
        let group = self.group;
        run(self.queue, &group);
        // All rows and consumer handles are gone. Keep device retirement on
        // the last worker, not the joining caller or a synchronous waker.
        if let Some(group) = Arc::into_inner(group)
            && let Err(error) = group.models.retire_all()
        {
            group.stats.failed.fetch_add(1, Ordering::Relaxed);
            group
                .stats
                .retirement_error
                .get_or_init(|| error.to_string());
        }
    }
}
fn run<A: Executor>(queue: WorkerQueue<Work>, group: &WorkerGroup<A>) {
    let WorkerGroup {
        models,
        host,
        stats,
        ..
    } = group;
    let config = group.config;
    let mut active = VecDeque::<Active<A>>::with_capacity(config.active);
    let mut finite = VecDeque::<ActiveFinite>::with_capacity(if models.has_finite_tasks() {
        config.active
    } else {
        0
    });
    let wave_capacity = if matches!(config.policy, WorkPolicy::Waves(_)) {
        config.active
    } else {
        0
    };
    let mut eligible_rows = VecDeque::with_capacity(wave_capacity);
    let mut parked = VecDeque::with_capacity(wave_capacity);
    let mut closing = false;
    let cancelled = Work::is_cancelled;
    loop {
        let _ = queue.sweep(cancelled);
        active.retain(|row| {
            if row.cancelled.load(Ordering::Acquire) {
                terminal_error(&row.errors, super::dispatch::cancelled_error());
                stats.cancelled.fetch_add(1, Ordering::Relaxed);
                false
            } else {
                true
            }
        });
        if !closing {
            // Collect an initial burst only when no existing work is ready.
            // Singleton and live-decode paths never wait for new arrivals.
            let initial_fill = match config.policy {
                WorkPolicy::Waves(policy) if active.is_empty() && finite.is_empty() => {
                    policy.initial_fill
                }
                _ => None,
            };
            let mut fill_until: Option<Instant> = None;
            let mut filling = initial_fill.is_some();
            // Refused opens also spend a turn. Continuous invalid ingress
            // must not starve active rows or their output deadlines.
            for _ in active.len() + finite.len()..config.active {
                let next = if active.is_empty() && finite.is_empty() {
                    let wait = if matches!(config.policy, WorkPolicy::Sequential) {
                        30
                    } else {
                        25
                    };
                    queue.pop_wait(Duration::from_millis(wait), cancelled)
                } else if let (Some(fill), Some(until)) = (initial_fill, fill_until)
                    && filling
                {
                    let wait = fill
                        .quiet
                        .min(until.saturating_duration_since(Instant::now()));
                    queue.pop_wait(wait, cancelled)
                } else {
                    queue.try_pop(cancelled)
                };
                let job = match next {
                    Pop::Item(job) => job,
                    Pop::Empty => break,
                    Pop::Closed => {
                        closing = true;
                        break;
                    }
                };
                let job = match job {
                    Work::Text(job) => {
                        if let Some(fill) = initial_fill {
                            fill_until.get_or_insert_with(|| Instant::now() + fill.limit);
                        }
                        job
                    }
                    Work::Finite(job) => {
                        filling = false;
                        finite.push_back(ActiveFinite {
                            job,
                            _active: stats.enter(),
                        });
                        continue;
                    }
                };
                if job.cancelled.load(Ordering::Acquire) {
                    terminal_error(&job.events, super::dispatch::cancelled_error());
                    stats.cancelled.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let alias = &job
                    .payload
                    .as_ref()
                    .expect("scheduled payload")
                    .request
                    .model;
                let errors = job.events.clone();
                let model = job
                    .model_reader
                    .as_ref()
                    .ok_or_else(|| {
                        ServiceError::new(
                            500,
                            "model_reader",
                            "queued request lacks its registry owner",
                        )
                    })
                    .and_then(|reader| models.model_for_job(alias, reader));
                match model.and_then(|model| {
                    Active::<A>::new_at_admission(
                        job,
                        model,
                        config,
                        host,
                        stats.clone(),
                        active.is_empty()
                            && finite.is_empty()
                            && stats.active.load(Ordering::Acquire) == 0,
                    )
                }) {
                    Ok(row) => {
                        // Restored-prefix work keeps its existing latency
                        // semantics. Only collect fresh prefill ingress.
                        filling &= row.cursor == 0;
                        active.push_back(row);
                    }
                    Err(error) => {
                        if error.status == 499 && error.code == "cancelled" {
                            stats.cancelled.fetch_add(1, Ordering::Relaxed);
                        } else {
                            stats.failed.fetch_add(1, Ordering::Relaxed);
                        }
                        terminal_error(&errors, error);
                    }
                }
            }
        }
        if active.is_empty() && finite.is_empty() {
            if closing {
                return;
            }
            continue;
        }
        if let Some(mut task) = finite.pop_front()
            && task.job.step(stats)
        {
            finite.push_back(task);
        }
        if active.is_empty() {
            continue;
        }
        match config.policy {
            WorkPolicy::Sequential => {
                let row = active.pop_front().expect("nonempty active queue");
                advance_single(row, &mut active, stats);
                if finite.is_empty() && !active.is_empty() && active.iter().all(Active::is_parked) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            WorkPolicy::Waves(policy) => {
                let progressed =
                    advance_wave(&mut active, &mut eligible_rows, &mut parked, stats, policy);
                if !progressed && !active.is_empty() {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        }
    }
}

/// One complete fair wave, including credit parking, membership and retries.
/// Both the real worker and physical diagnostics use this same primitive.
/// Caller admits the bounded active and scratch containers before entry.
pub fn advance_wave<A: Executor>(
    active: &mut VecDeque<Active<A>>,
    ready: &mut VecDeque<Active<A>>,
    parked: &mut VecDeque<Active<A>>,
    stats: &WorkStats,
    policy: WavePolicy,
) -> bool {
    ready.clear();
    parked.clear();
    for row in active.drain(..) {
        if let Some(row) = eligible(row, parked, stats) {
            ready.push_back(row);
        }
    }
    std::mem::swap(active, parked);
    if ready.is_empty() {
        return false;
    }
    advance_round(ready, active, stats, policy);
    true
}

/// Shared work-forming primitive used by the worker and physical diagnostics.
/// Callers admit their bounded row/reference storage before entering it.
pub fn advance_round<A: Executor>(
    eligible_rows: &mut VecDeque<Active<A>>,
    active: &mut VecDeque<Active<A>>,
    stats: &WorkStats,
    policy: WavePolicy,
) {
    prefixes::refresh_and_defer(eligible_rows, active, stats, policy.fairness);
    if eligible_rows.is_empty() {
        return;
    }
    let ready = eligible_rows.iter().map(Active::ready).collect::<Vec<_>>();
    let paced = policy.max_members == 1
        && matches!(policy.cohorts, Cohorts::None)
        && policy.prefill_quantum > waves::SMALL_PREFILL;
    let ages = eligible_rows
        .iter()
        .map(|row| row.prefill_wait_rounds)
        .collect::<Vec<_>>();
    let bounds = waves::Limits {
        max_members: policy.max_members,
        max_tokens: policy.max_tokens,
        max_scratch: policy.max_scratch,
    };
    let planned = waves::form_with_frontiers(
        &ready,
        bounds,
        policy.unequal_decode,
        policy.unequal_prefill,
        policy.prefill_quantum,
    )
    .and_then(|waves| waves::fair_round(&ready, &ages, waves, policy.fairness, paced));
    let round = match planned {
        Ok(round) => round,
        Err(error) => {
            for row in eligible_rows.drain(..) {
                fail(&row, stats, error.clone());
            }
            return;
        }
    };
    let mut pending = eligible_rows.drain(..).map(Some).collect::<Vec<_>>();
    // Deferred work keeps its original state/source owners and goes before rows
    // that consume this round, so equal-age prefills cannot be perpetually
    // overtaken by the same younger wave.
    for index in round.deferred {
        let mut row = pending[index].take().expect("deferred scheduler row");
        debug_assert!(row.cursor < row.prompt.len());
        row.prefill_wait_rounds = if round.reset_prefill_age {
            0
        } else {
            row.prefill_wait_rounds.saturating_add(1)
        };
        active.push_back(row);
    }
    let mut promotion_attempted = false;
    for wave in round.waves {
        for &index in &wave.indices {
            pending[index]
                .as_mut()
                .expect("selected scheduler row")
                .prefill_wait_rounds = 0;
        }
        let admitted = wave
            .indices
            .iter()
            .filter_map(|&i| pending[i].as_ref())
            .filter(|r| !r.cancelled.load(Ordering::Acquire))
            .collect::<Vec<_>>();
        if let Err(error) = A::validate_wave(&admitted) {
            stats
                .failed
                .fetch_add(admitted.len() as u64, Ordering::Relaxed);
            for index in wave.indices {
                if let Some(row) = pending[index].take() {
                    terminal_error(&row.errors, error.clone());
                }
            }
            continue;
        }
        let mut rows = wave
            .indices
            .iter()
            .map(|&i| pending[i].take().expect("unique scheduler wave row"))
            .collect::<Vec<_>>();
        // Decode waves have already been selected first by fair_round.
        // A successful promotion consumes this row's selected quantum;
        // its private prompt tail is planned afresh in the next round.
        if !promotion_attempted {
            for index in 0..rows.len() {
                let row = &mut rows[index];
                if row.cursor != 0
                    || row.prefix_sharing.is_none()
                    || row.cancelled.load(Ordering::Acquire)
                {
                    continue;
                }
                let result = A::restore_selected_prefix(
                    &row.model,
                    &mut row.state,
                    &row.prompt,
                    row.prefix_sharing,
                    &row.cancelled,
                )
                .and_then(|cursor| {
                    if let Some(cursor) = cursor {
                        Active::<A>::validate_restored(&row.state, row.prompt.len(), cursor)?;
                    }
                    Ok(cursor)
                });
                match result {
                    Ok(None) => continue,
                    Ok(Some(0)) => {}
                    Ok(Some(cursor)) => {
                        row.cursor = cursor;
                        row.output.set_cached_prefix(cursor);
                        row.cold_prefix = prefixes::ColdPrefix::Off;
                        active.push_back(rows.remove(index));
                    }
                    Err(error) => {
                        let row = rows.remove(index);
                        fail(&row, stats, error);
                    }
                }
                promotion_attempted = true;
                break;
            }
        }
        if rows.is_empty() {
            continue;
        }
        stats.groups.fetch_add(1, Ordering::Relaxed);
        if rows.len() > 1 {
            stats
                .co_scheduled
                .fetch_add(rows.len() as u64, Ordering::Relaxed);
        }
        cohorts::advance(rows, active, stats, policy.cohorts, policy.cohort_width);
    }
    debug_assert!(pending.iter().all(Option::is_none));
}

#[cfg(test)]
mod tests;
