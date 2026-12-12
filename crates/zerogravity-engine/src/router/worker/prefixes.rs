//! Reuse the existing ready/active queues and original checkpoint owner.
//! Wait only on a live producer of an identical scoped cold prompt.
use super::*;

// Prefer real-workload prefill savings over changing short-request latency.
const MIN_PROMPT: usize = 1024;

#[derive(Clone, Copy)]
pub(super) enum ColdPrefix {
    Off,
    Candidate,
    Producer,
    Waiting {
        producer: u64,
        frontier: usize,
        stalled: usize,
    },
}
impl ColdPrefix {
    pub(super) fn initial<A: Executor>(
        model: &A::Model,
        state: &A::State,
        prompt_len: usize,
        cursor: usize,
        scope: Option<PrefixSharingScope>,
        policy: WorkPolicy,
    ) -> Self {
        if matches!(policy, WorkPolicy::Waves(_))
            && scope.is_some()
            && cursor == 0
            && prompt_len >= MIN_PROMPT
            && matches!(A::prefill(model),Prefill::Chunks(n) if n!=0 && n<prompt_len)
            && A::coalesce_cold_prefix(model, state)
        {
            Self::Candidate
        } else {
            Self::Off
        }
    }
    fn waiting(self) -> bool {
        matches!(self, Self::Waiting { .. })
    }
}
/// Only a full, nonterminal chunk of the original cold producer. Restored
/// histories (even aligned ones) are not nominated as cold producers.
fn can_produce<A: Executor>(row: &Active<A>) -> bool {
    matches!(row.cold_prefix, ColdPrefix::Producer)
        && !row.cancelled.load(Ordering::Acquire)
        && matches!(A::prefill(&row.model),Prefill::Chunks(n)
            if n!=0 && row.cursor.is_multiple_of(n)
            && row.prefill_count()==n && row.prefill_has_successor())
}
pub(super) fn refresh_and_defer<A: Executor>(
    ready: &mut VecDeque<Active<A>>,
    active: &mut VecDeque<Active<A>>,
    stats: &WorkStats,
    fairness: Fairness,
) {
    // Preserve the existing first-prefill refresh for all adapters. A
    // waiting row tries once when released, not after every publication.
    if ready
        .iter()
        .any(|row| row.cursor == 0 && row.prefix_sharing.is_some())
    {
        ready.retain_mut(|row| {
            if row.cold_prefix.waiting() {
                if row.cancelled.load(Ordering::Acquire) {
                    fail(row, stats, super::super::dispatch::cancelled_error());
                    return false;
                }
                return true;
            }
            let pristine = row.cursor == 0;
            match row.refresh_prefix() {
                Ok(()) => {
                    if pristine && row.cursor != 0 {
                        // A late ordinary hit is not a cold producer.
                        row.cold_prefix = ColdPrefix::Off;
                    }
                    true
                }
                Err(error) => {
                    fail(row, stats, error);
                    false
                }
            }
        });
    }
    if !ready.iter().any(|row| {
        matches!(
            row.cold_prefix,
            ColdPrefix::Candidate | ColdPrefix::Waiting { .. }
        )
    }) {
        return;
    }

    // The fair planner already bounds prefill ageing. Also bound lack of
    // progress across the ready population; a progress-making producer has
    // a finite original prompt. No external reference keeps a producer alive.
    let stall_limit = fairness.prefill_age_rounds.saturating_add(ready.len());
    let mut i = 0;
    while i < ready.len() {
        let old = ready[i].cold_prefix;
        let next = match old {
            ColdPrefix::Candidate => {
                let follower = &ready[i];
                // Acyclic: only previously nominated producers, never a
                // follower. Exact full prompt comparison happens once.
                match ready.iter().take(i).find(|leader| {
                    can_produce(leader)
                        && leader.prefix_sharing == follower.prefix_sharing
                        && std::ptr::eq(leader.model.model(), follower.model.model())
                        && leader.prompt == follower.prompt
                }) {
                    Some(leader) => {
                        stats.cold_prefix_waits.fetch_add(1, Ordering::Relaxed);
                        ColdPrefix::Waiting {
                            producer: leader.request_id,
                            frontier: leader.cursor,
                            stalled: 0,
                        }
                    }
                    None => ColdPrefix::Producer,
                }
            }
            ColdPrefix::Waiting {
                producer,
                frontier,
                stalled,
            } => {
                let leader = ready.iter().find(|row| row.request_id == producer);
                match leader {
                    Some(leader) if can_produce(leader) && leader.cursor >= frontier => {
                        let stalled = if leader.cursor > frontier {
                            0
                        } else {
                            stalled.saturating_add(1)
                        };
                        if stalled < stall_limit {
                            ColdPrefix::Waiting {
                                producer,
                                frontier: leader.cursor,
                                stalled,
                            }
                        } else {
                            ColdPrefix::Off
                        }
                    }
                    _ => ColdPrefix::Off,
                }
            }
            other => other,
        };
        let row = &mut ready[i];
        row.cold_prefix = next;
        if old.waiting() && !next.waiting() {
            // Missing publication, cancellation, expiry or pressure: the
            // original row resumes independently. Never elect another wait.
            if let Err(error) = row.refresh_prefix() {
                fail(row, stats, error);
                ready.remove(i);
                continue;
            }
            if row.cursor != 0 {
                stats.cold_prefix_hits.fetch_add(1, Ordering::Relaxed);
            }
            row.prefill_wait_rounds = row.prefill_wait_rounds.max(fairness.prefill_age_rounds);
        }
        i += 1;
    }
    // Move waiting rows back to the original active deque. Unrelated and
    // decode rows go through the unchanged fair planner in their order.
    for _ in 0..ready.len() {
        let row = ready.pop_front().expect("original ready population");
        if row.cold_prefix.waiting() {
            active.push_back(row);
        } else {
            ready.push_back(row);
        }
    }
}
