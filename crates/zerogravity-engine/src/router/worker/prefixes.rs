//! Reuse the existing ready/active queues and original checkpoint owner.
//! Wait only on a live producer of an exact scoped common cold frontier.
use super::*;

// Prefer real-workload prefill savings over changing short-request latency.
const MIN_PROMPT: usize = 1024;

#[derive(Clone, Copy)]
pub(super) enum ColdPrefix {
    Off,
    Candidate,
    Producer {
        checkpoint: Option<usize>,
    },
    Waiting {
        producer: u64,
        target: usize,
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
    /// The next original committed state-only chunk is demanded by a peer.
    pub(super) fn demands(self, frontier: usize) -> bool {
        matches!(self,Self::Producer{checkpoint:Some(target)} if frontier==target)
    }
    fn waiting(self) -> bool {
        matches!(self, Self::Waiting { .. })
    }
}
/// Only a full, nonterminal chunk of the original cold producer. Restored
/// histories (even aligned ones) are not nominated as cold producers.
fn can_produce<A: Executor>(row: &Active<A>) -> bool {
    matches!(row.cold_prefix, ColdPrefix::Producer { .. })
        && !row.cancelled.load(Ordering::Acquire)
        && matches!(A::prefill(&row.model),Prefill::Chunks(n)
            if n!=0 && row.cursor.is_multiple_of(n)
            && row.prefill_count()==n && row.prefill_has_successor())
}
fn same_owner_scope<A: Executor>(a: &Active<A>, b: &Active<A>) -> bool {
    a.prefix_sharing == b.prefix_sharing && std::ptr::eq(a.model.model(), b.model.model())
}

/// Largest future full chunk common to both prompts, leaving at least
/// one private token on each side. Exact token comparisons only.
fn common_target<A: Executor>(leader: &Active<A>, follower: &Active<A>) -> Option<usize> {
    if !can_produce(leader) || !same_owner_scope(leader, follower) {
        return None;
    }
    let Prefill::Chunks(chunk) = A::prefill(&leader.model) else {
        return None;
    };
    let cap = leader
        .prompt
        .len()
        .min(follower.prompt.len())
        .saturating_sub(1);
    let common = leader
        .prompt
        .iter()
        .zip(&follower.prompt)
        .take(cap)
        .take_while(|(a, b)| a == b)
        .count();
    let target = common - common % chunk;
    (target >= MIN_PROMPT && target > leader.cursor).then_some(target)
}
pub(super) fn refresh_and_defer<A: Executor>(
    ready: &mut VecDeque<Active<A>>,
    active: &mut VecDeque<Active<A>>,
    stats: &WorkStats,
    fairness: Fairness,
) {
    for row in ready.iter_mut() {
        if let ColdPrefix::Producer { checkpoint } = &mut row.cold_prefix {
            *checkpoint = None;
        }
    }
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
                // Preserve existing identical-prompt groups. A distinct
                // history with identical cold peers must not lose suffix
                // sharing by making all of them wait on another branch.
                let identical_peer = ready.iter().any(|peer| {
                    peer.request_id != follower.request_id
                        && !matches!(peer.cold_prefix, ColdPrefix::Off)
                        && peer.cursor < peer.prompt.len()
                        && !peer.cancelled.load(Ordering::Acquire)
                        && same_owner_scope(peer, follower)
                        && peer.prompt == follower.prompt
                });
                // Acyclic: only previously nominated producers, never a
                // follower. Prefer the largest useful exact frontier.
                let best = ready
                    .iter()
                    .take(i)
                    .filter(|leader| !identical_peer || leader.prompt == follower.prompt)
                    .filter_map(|leader| {
                        common_target(leader, follower).map(|target| (leader, target))
                    })
                    .max_by_key(|(_, target)| *target);
                match best {
                    Some((leader, target)) => {
                        stats.cold_prefix_waits.fetch_add(1, Ordering::Relaxed);
                        ColdPrefix::Waiting {
                            producer: leader.request_id,
                            target,
                            frontier: leader.cursor,
                            stalled: 0,
                        }
                    }
                    None => ColdPrefix::Producer { checkpoint: None },
                }
            }
            ColdPrefix::Waiting {
                producer,
                target,
                frontier,
                stalled,
            } => {
                let leader = ready.iter().find(|row| row.request_id == producer);
                match leader {
                    Some(leader)
                        if can_produce(leader)
                            && leader.cursor >= frontier
                            && leader.cursor < target =>
                    {
                        let stalled = if leader.cursor > frontier {
                            0
                        } else {
                            stalled.saturating_add(1)
                        };
                        if stalled < stall_limit {
                            ColdPrefix::Waiting {
                                producer,
                                target,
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
    // Only live dependencies at the next full-chunk boundary demand
    // publication. Multiple followers at that frontier cost one checkpoint.
    // If fair scheduling defers the producer, recompute next round.
    for index in 0..ready.len() {
        let ColdPrefix::Waiting {
            producer, target, ..
        } = ready[index].cold_prefix
        else {
            continue;
        };
        if let Some(leader) = ready.iter_mut().find(|row| row.request_id == producer)
            && can_produce(leader)
            && leader.cursor.checked_add(leader.prefill_count()) == Some(target)
        {
            leader.cold_prefix = ColdPrefix::Producer {
                checkpoint: Some(target),
            };
        }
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
