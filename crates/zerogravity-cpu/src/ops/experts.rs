//! Group sparse work by expert without changing the router's reduction order.
use super::{GgmlBatch, check, descending};
use crate::{Error, Result};

impl GgmlBatch {
    /// GGML CPU argsort_top_k ranks the full row before taking k. A tie
    /// *inside* the prefix also affects ranked floating-point accumulation.
    pub fn argsort_top_k(self, scores: &[f32], k: usize) -> Result<Vec<usize>> {
        check(k > 0 && k <= scores.len(), "top-k size")?;
        check(
            scores.iter().all(|x| x.is_finite()),
            "top-k requires finite logits",
        )?;
        let mut rank: Vec<usize> = (0..scores.len()).collect();
        if self == Self::Reference {
            rank.sort_unstable_by(descending(scores));
        } else {
            sort_prefix(&mut rank, scores, k, 2 * scores.len().ilog2());
        }
        rank.truncate(k);
        Ok(rank)
    }
}

// GGML 1.1.1 ggml-cpu/ops.cpp uses std::sort with a score-only
// comparator. Reproduce the Haswell build's libstdc++ 16 partition
// order, not an ID tiebreak. Disjoint partitions past k need no work.
fn sort_prefix(ids: &mut [usize], scores: &[f32], k: usize, depth: u32) {
    let cmp = |a: &usize, b: &usize| scores[*b].partial_cmp(&scores[*a]).expect("finite");
    if ids.len() <= 16 {
        ids.sort_by(cmp);
        return;
    }
    if depth == 0 {
        heap_rank(ids, scores);
        return;
    }

    // Median of three, in preference order for equal candidates.
    let mut candidates = [ids.len() - 1, ids.len() / 2, 1];
    candidates.sort_by(|&a, &b| cmp(&ids[a], &ids[b]));
    ids.swap(0, candidates[1]);
    let pivot = scores[ids[0]];
    let (mut left, mut right) = (1, ids.len() - 1);
    while left <= right {
        if scores[ids[left]] > pivot {
            left += 1;
        } else if scores[ids[right]] < pivot {
            right -= 1;
        } else if left == right {
            break;
        } else {
            ids.swap(left, right);
            left += 1;
            right -= 1;
        }
    }
    let (high, low) = ids.split_at_mut(left);
    sort_prefix(high, scores, k.min(left), depth - 1);
    if k > left {
        sort_prefix(low, scores, k - left, depth - 1);
    }
}

// Introsort depth guard: extract a min-heap, preferring the right
// child on ties. Promote the path to a leaf before inserting the key.
fn heap_rank(ids: &mut [usize], scores: &[f32]) {
    let sift = |heap: &mut [usize], start: usize| {
        let id = heap[start];
        let mut pos = start;
        while 2 * pos + 1 < heap.len() {
            let left = 2 * pos + 1;
            let right = left + 1;
            let child = if right < heap.len() && scores[heap[right]] <= scores[heap[left]] {
                right
            } else {
                left
            };
            heap[pos] = heap[child];
            pos = child;
        }
        while pos > start && scores[id] < scores[heap[(pos - 1) / 2]] {
            heap[pos] = heap[(pos - 1) / 2];
            pos = (pos - 1) / 2;
        }
        heap[pos] = id;
    };
    for start in (0..ids.len() / 2).rev() {
        sift(ids, start);
    }
    for end in (1..ids.len()).rev() {
        ids.swap(0, end);
        sift(&mut ids[..end], 0);
    }
}

/// One set of `k` distinct (expert ID, weight) pairs per input row, in
/// accumulation order. Project each expert once over its borrowed input
/// rows. The caller owns routing and expert math. See
/// [`try_grouped_experts_tiled`] for explicit scratch admission.
pub fn grouped_experts<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    grouped_experts_tiled(input, k, routes, usize::MAX, project)
}

/// Group before tiling so rows from different input tiles share a projection.
/// The projection limit does not change dispatch size or accumulation order.
pub fn grouped_experts_tiled<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    tile: usize,
    project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    try_grouped_experts_tiled(input, k, routes, tile, usize::MAX, project)?
        .ok_or_else(|| Error::Limit("ranked expert workspace".into()))
}

type Route = (usize, usize, f32);

fn route_slots(tokens: usize, k: usize) -> Result<usize> {
    tokens
        .checked_mul(k)
        .ok_or_else(|| Error::Limit("expert dispatch".into()))
}

/// Scratch for [`ranked_expert_rows`] or [`ranked_expert_batches`] with a
/// serial fallback: one record per rank and one borrowed row per token.
/// Excludes routes, projection buffers and destinations.
pub fn grouped_expert_dispatch_bytes(tokens: usize, k: usize) -> Result<usize> {
    let bytes = route_slots(tokens, k)? as u128 * size_of::<Route>() as u128
        + tokens as u128 * size_of::<&[f32]>() as u128;
    usize::try_from(bytes).map_err(|_| Error::Limit("expert dispatch".into()))
}

fn batch_shape(input: &[f32], tokens: usize, k: usize, tile: usize) -> Result<(usize, usize)> {
    if tile == 0 || tokens == 0 || k == 0 || input.is_empty() || !input.len().is_multiple_of(tokens)
    {
        return Err(Error::Malformed("expert batch geometry".into()));
    }
    Ok((input.len() / tokens, route_slots(tokens, k)?))
}

fn group_routes<I: ExactSizeIterator<Item = (usize, f32)>>(
    k: usize,
    slots: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
) -> Result<Vec<Route>> {
    let mut dispatch = Vec::new();
    dispatch
        .try_reserve_exact(slots)
        .map_err(|_| Error::Limit("expert dispatch".into()))?;
    for choices in routes {
        let choices = choices?;
        if choices.len() != k {
            return Err(Error::Malformed("expert choices per row".into()));
        }
        for (expert, weight) in choices {
            if !weight.is_finite() || dispatch.len() == slots {
                return Err(Error::Malformed("invalid expert route".into()));
            }
            dispatch.push((expert, dispatch.len(), weight));
        }
    }
    if dispatch.len() != slots {
        return Err(Error::Malformed("expert route count".into()));
    }
    dispatch.sort_unstable_by_key(|&(expert, slot, _)| (expert, slot));
    if dispatch
        .windows(2)
        .any(|p| p[0].0 == p[1].0 && p[0].1 / k == p[1].1 / k)
    {
        return Err(Error::Malformed("duplicate expert choice".into()));
    }
    Ok(dispatch)
}

/// One expert's input rows in token order, with their original rank slots.
#[derive(Clone, Copy)]
pub struct ExpertGroup<'a> {
    input: &'a [f32],
    routes: &'a [Route],
    k: usize,
    width: usize,
}

impl<'a> ExpertGroup<'a> {
    pub fn id(self) -> usize {
        self.routes[0].0
    }

    pub fn inputs(self) -> impl ExactSizeIterator<Item = &'a [f32]> {
        self.routes
            .iter()
            .map(move |&(_, slot, _)| &self.input[slot / self.k * self.width..][..self.width])
    }

    /// Original token/rank slot and weight for each row in `inputs()` order.
    pub fn destinations(self) -> impl ExactSizeIterator<Item = (usize, f32)> + 'a {
        self.routes.iter().map(|&(_, slot, weight)| (slot, weight))
    }

    /// Borrow the whole activation when the selected tokens are consecutive.
    pub fn contiguous_input(self) -> Option<&'a [f32]> {
        // Per-token uniqueness and slot order make the endpoints sufficient.
        let first = self.routes[0].1 / self.k;
        let end = self.routes.last()?.1 / self.k + 1;
        (end - first == self.routes.len())
            .then(|| &self.input[first * self.width..end * self.width])
    }

    fn visit(
        self,
        output: &[f32],
        mut visit: impl FnMut(usize, f32, &[f32]) -> Result<()>,
    ) -> Result<()> {
        if output.len() != self.routes.len() * self.width {
            return Err(Error::Malformed("expert output geometry".into()));
        }
        for (&(_, slot, weight), row) in self.routes.iter().zip(output.chunks_exact(self.width)) {
            visit(slot, weight, row)?;
        }
        Ok(())
    }

    /// Scatter unweighted output and routing weights into token-rank order.
    pub fn scatter(self, output: &[f32], rows: &mut [f32], weights: &mut [f32]) -> Result<()> {
        if self.input.len().checked_mul(self.k) != Some(rows.len())
            || weights.len().checked_mul(self.width) != Some(rows.len())
        {
            return Err(Error::Malformed("ranked expert geometry".into()));
        }
        self.visit(output, |slot, weight, row| {
            rows[slot * self.width..][..self.width].copy_from_slice(row);
            weights[slot] = weight;
            Ok(())
        })
    }
}

fn expert_groups<'a>(
    input: &'a [f32],
    k: usize,
    width: usize,
    tile: usize,
    dispatch: &'a [Route],
) -> impl Iterator<Item = ExpertGroup<'a>> {
    dispatch
        .chunk_by(|a, b| a.0 == b.0)
        .flat_map(move |group| group.chunks(tile))
        .map(move |routes| ExpertGroup {
            input,
            routes,
            k,
            width,
        })
}

// Project in expert-major, then token order. The slot is always token * k + rank.
fn project_groups(
    input: &[f32],
    k: usize,
    width: usize,
    tile: usize,
    dispatch: &[Route],
    mut project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
    mut visit: impl FnMut(usize, f32, &[f32]) -> Result<()>,
) -> Result<()> {
    let mut selected = Vec::with_capacity(tile);
    for group in expert_groups(input, k, width, tile, dispatch) {
        selected.clear();
        selected.extend(group.inputs());
        let output = project(group.id(), &selected)?;
        group.visit(&output, &mut visit)?;
    }
    Ok(())
}

/// Validate and sort once, then visit up to `N` distinct experts at a time.
/// Groups borrow the dispatch records; the caller owns projection scratch and
/// scatters each result with [`ExpertGroup::scatter`] before reducing ranks.
pub fn ranked_expert_batches<const N: usize, I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    visit: impl FnMut(&[ExpertGroup<'_>]) -> Result<()>,
) -> Result<()> {
    let tokens = routes.len();
    let (width, slots) = batch_shape(input, tokens, k, N)?;
    let dispatch = group_routes(k, slots, routes)?;
    visit_batches::<N>(
        expert_groups(input, k, width, tokens, &dispatch),
        usize::MAX,
        visit,
    )
}

// Keep each group intact: both the aggregate activation rows and the
// number of independently staged weight windows are bounded.
fn visit_batches<'a, const N: usize>(
    groups: impl Iterator<Item = ExpertGroup<'a>>,
    rows: usize,
    mut visit: impl FnMut(&[ExpertGroup<'a>]) -> Result<()>,
) -> Result<()> {
    let mut groups = groups.peekable();
    while let Some(first) = groups.next() {
        let mut batch = [first; N];
        let mut len = 1;
        let mut left = rows - first.routes.len();
        while len < N
            && let Some(group) = groups.next_if(|g| g.routes.len() <= left)
        {
            left -= group.routes.len();
            batch[len] = group;
            len += 1;
        }
        visit(&batch[..len])?;
    }
    Ok(())
}

/// Materialize unweighted rows and separate weights in token-rank order for
/// an external reduction. Admit [`grouped_expert_dispatch_bytes`] and one
/// full projection tile separately from the caller-owned destinations.
pub fn ranked_expert_rows<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    rows: &mut [f32],
    weights: &mut [f32],
    project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
) -> Result<()> {
    let tokens = routes.len();
    let (width, slots) = batch_shape(input, tokens, k, tokens)?;
    if weights.len() != slots || slots.checked_mul(width) != Some(rows.len()) {
        return Err(Error::Malformed("ranked expert geometry".into()));
    }
    let dispatch = group_routes(k, slots, routes)?;
    project_groups(
        input,
        k,
        width,
        tokens,
        &dispatch,
        project,
        |slot, weight, row| {
            rows[slot * width..][..width].copy_from_slice(row);
            weights[slot] = weight;
            Ok(())
        },
    )
}

/// The caller admits `workspace` and one projection tile separately. A shape
/// needing more scratch returns `None` before invoking any projection.
pub fn try_grouped_experts_tiled<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    tile: usize,
    workspace: usize,
    project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
) -> Result<Option<Vec<f32>>> {
    try_reduce_groups(
        input,
        k,
        routes,
        tile,
        workspace,
        |dispatch, width, tile, visit| {
            project_groups(input, k, width, tile, dispatch, project, visit)
        },
    )
}

/// Maximum simultaneous projection windows for [`try_parallel_experts`].
pub const PARALLEL_EXPERTS: usize = 16;

/// Project independent groups on the projection pool. The caller admits a
/// full input tile of activations and `PARALLEL_EXPERTS` weight readers.
/// Retire in dispatch order, so the serial pending-row bound still holds.
pub fn try_parallel_experts<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    workspace: usize,
    project: impl Fn(usize, &[&[f32]]) -> Result<Vec<f32>> + Sync,
) -> Result<Option<Vec<f32>>> {
    use rayon::prelude::*;
    let tokens = routes.len();
    try_reduce_groups(
        input,
        k,
        routes,
        tokens,
        workspace,
        |dispatch, width, tile, mut visit| {
            let groups = expert_groups(input, k, width, tile, dispatch);
            crate::runtime::record_generic_rayon();
            visit_batches::<PARALLEL_EXPERTS>(groups, tile, |batch| {
                let mut outputs = [const { Ok(Vec::new()) }; PARALLEL_EXPERTS];
                outputs[..batch.len()]
                    .par_iter_mut()
                    .zip(batch)
                    .for_each(|(dst, group)| {
                        *dst = project(group.id(), &group.inputs().collect::<Vec<_>>());
                    });
                for (group, output) in batch.iter().zip(outputs) {
                    group.visit(&output?, &mut visit)?;
                }
                Ok(())
            })
        },
    )
}

type VisitRow<'a> = dyn FnMut(usize, f32, &[f32]) -> Result<()> + 'a;

fn try_reduce_groups<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    tile: usize,
    workspace: usize,
    run: impl FnOnce(&[Route], usize, usize, &mut VisitRow<'_>) -> Result<()>,
) -> Result<Option<Vec<f32>>> {
    let tokens = routes.len();
    let tile = tokens.min(tile);
    let (width, slots) = batch_shape(input, tokens, k, tile)?;
    let index = size_of::<usize>() as u128;
    let dispatch_bytes = slots as u128 * size_of::<Route>() as u128;
    if dispatch_bytes + 2 * index * slots as u128 > workspace as u128 {
        return Ok(None);
    }
    let dispatch = group_routes(k, slots, routes)?;
    let pending = pending_peak(&dispatch, k);
    let vectors =
        (input.len() as u128 + pending as u128 * width as u128) * size_of::<f32>() as u128;
    let indices = (slots as u128 + tokens as u128 + pending as u128) * index;
    let refs = tile as u128 * size_of::<&[f32]>() as u128;
    if dispatch_bytes + vectors + indices + refs > workspace as u128 {
        return Ok(None);
    }

    let mut saved = vec![usize::MAX; slots];
    let mut next = vec![0; tokens];
    let mut free: Vec<_> = (0..pending).rev().collect();
    let mut waiting = Vec::new();
    waiting
        .try_reserve_exact(pending * width)
        .map_err(|_| Error::Limit("ranked expert rows".into()))?;
    waiting.resize(pending * width, 0.);
    let mut result = vec![0.; input.len()];
    run(&dispatch, width, tile, &mut |slot, weight, row| {
        let (token, rank) = (slot / k, slot % k);
        if rank != next[token] {
            let block = free
                .pop()
                .ok_or_else(|| Error::State("expert pending row bound".into()))?;
            saved[slot] = block;
            for (dst, &x) in waiting[block * width..][..width].iter_mut().zip(row) {
                *dst = x * weight;
            }
            return Ok(());
        }
        let dst = &mut result[token * width..][..width];
        for (sum, &x) in dst.iter_mut().zip(row) {
            *sum += x * weight;
        }
        next[token] += 1;
        while next[token] < k {
            let block = saved[token * k + next[token]];
            if block == usize::MAX {
                break;
            }
            for (sum, &x) in dst.iter_mut().zip(&waiting[block * width..][..width]) {
                *sum += x;
            }
            free.push(block);
            next[token] += 1;
        }
        Ok(())
    })?;
    if !zerogravity_core::numerics::all_finite_f32(&result) {
        return Err(Error::Malformed("nonfinite expert reduction".into()));
    }
    Ok(Some(result))
}

// A contribution waits only until the last of its earlier ranks arrives.
fn pending_peak(dispatch: &[Route], k: usize) -> usize {
    let mut visits = vec![0; dispatch.len()];
    for (i, &(_, slot, _)) in dispatch.iter().enumerate() {
        visits[slot] = i;
    }
    let mut deltas = vec![0isize; dispatch.len()];
    for row in visits.chunks_exact(k) {
        let mut ready = 0;
        for &i in row {
            ready = ready.max(i);
            if ready > i {
                deltas[i] += 1;
                deltas[ready] -= 1;
            }
        }
    }
    let mut live = 0;
    deltas
        .into_iter()
        .map(|delta| {
            live += delta;
            live as usize
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_ties_follow_the_selected_reduction() {
        // ggml_argsort_top_k, Haswell (GCC 16). Ties span the cutoff.
        let scores: Vec<_> = (0..256).map(|i| ((i * 47 + 3) % 13) as f32).collect();
        assert_eq!(
            GgmlBatch::Tiled.argsort_top_k(&scores, 8).unwrap(),
            [201, 45, 58, 32, 240, 71, 84, 97]
        );
        assert_eq!(
            GgmlBatch::Reference.argsort_top_k(&scores, 2).unwrap(),
            [6, 19]
        );
    }

    #[test]
    fn ranked_row_retires_within_the_admitted_workspace() {
        let routes = || {
            [[0, 2, 1], [0, 1, 2]]
                .into_iter()
                .map(|ids| Ok(ids.into_iter().map(|id| (id, 1.))))
        };
        let input = [1.; 128];
        // Below the result + one deferred row; must not touch weights.
        assert!(
            try_grouped_experts_tiled(&input, 3, routes(), 2, 700, |_, _| {
                panic!("projected before workspace selection")
            })
            .unwrap()
            .is_none()
        );
        // Too small for six materialized ranks, but fits the one waiting rank.
        let result = try_grouped_experts_tiled(&input, 3, routes(), 2, 1024, |id, rows| {
            Ok(vec![[1e10, 4., -1e10][id]; rows.len() * 64])
        })
        .unwrap()
        .unwrap();
        assert_eq!(result[..64], [4.; 64]);
        assert_eq!(result[64..], [0.; 64]);
    }

    #[test]
    fn parallel_batches_retire_in_rank_order_across_full_and_sparse_experts() {
        let input = [1., 2., 3., 4., 5., 6.];
        let routes =
            || (0..input.len()).map(|i| Ok([(3, 1.), (i % 3, -1.), (4 + i, 0.5)].into_iter()));
        let project = |id, rows: &[&[f32]]| {
            assert_eq!(
                rows.len(),
                match id {
                    0..3 => 2,
                    3 => input.len(),
                    _ => 1,
                }
            );
            Ok(rows
                .iter()
                .map(|row| if id < 4 { 1e10 } else { row[0] })
                .collect())
        };
        let result = try_parallel_experts(&input, 3, routes(), usize::MAX, project)
            .unwrap()
            .unwrap();
        assert_eq!(result, input.map(|x| x * 0.5));
        assert!(
            try_parallel_experts(&input, 3, routes(), 0, |_, _| unreachable!())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn ranked_rows_keep_weights_separate_across_sparse_groups() {
        let routes = [[(3, 0.75), (0, 0.25)], [(2, 0.5), (3, 0.5)]]
            .into_iter()
            .map(|row| Ok(row.into_iter()));
        let mut rows = [0.; 4];
        let mut weights = [0.; 4];
        let mut groups = Vec::new();
        ranked_expert_rows(
            &[1., 2.],
            2,
            routes,
            &mut rows,
            &mut weights,
            |id, selected| {
                groups.push((id, selected.len()));
                Ok(selected.iter().map(|x| x[0] + 10. * id as f32).collect())
            },
        )
        .unwrap();
        assert_eq!(groups, [(0, 1), (2, 1), (3, 2)]);
        assert_eq!(rows, [31., 1., 22., 32.]);
        assert_eq!(weights, [0.75, 0.25, 0.5, 0.5]);
    }

    #[test]
    fn batched_experts_scatter_sparse_rows_and_a_short_tail_by_rank() {
        let input = [1., 2., 3., 4., 5., 6.];
        let routes = [
            [(4, 0.75), (1, 0.25)],
            [(3, 0.5), (4, 0.5)],
            [(1, 1.), (4, 0.)],
        ]
        .into_iter()
        .map(|row| Ok(row.into_iter()));
        let mut rows = [0.; 12];
        let mut weights = [0.; 6];
        let mut batches = Vec::new();
        ranked_expert_batches::<2, _>(&input, 2, routes, |groups| {
            batches.push(groups.iter().map(|g| g.id()).collect::<Vec<_>>());
            for group in groups {
                let contiguous = match group.id() {
                    1 => None,
                    3 => Some(&input[2..4]),
                    4 => Some(&input[..]),
                    _ => unreachable!(),
                };
                assert_eq!(group.contiguous_input(), contiguous);
                let output: Vec<_> = group
                    .inputs()
                    .flatten()
                    .map(|&x| x + 10. * group.id() as f32)
                    .collect();
                assert!(
                    group
                        .scatter(&output[1..], &mut rows, &mut weights)
                        .is_err()
                );
                group.scatter(&output, &mut rows, &mut weights)?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(batches, [vec![1, 3], vec![4]]);
        assert_eq!(
            rows,
            [41., 42., 11., 12., 33., 34., 43., 44., 15., 16., 45., 46.]
        );
        assert_eq!(weights, [0.75, 0.25, 0.5, 0.5, 1., 0.]);
    }

    #[test]
    fn grouped_dispatch_preserves_per_token_rank_order() {
        // The two rows select the same three experts in different orders.
        let routes = [[0, 2, 1], [0, 1, 2]]
            .into_iter()
            .map(|ids| Ok(ids.into_iter().map(|id| (id, 0.25))));
        let result = grouped_experts(&[1., 2.], 3, routes, |id, rows| {
            assert_eq!(rows.len(), 2);
            Ok(rows.iter().map(|x| x[0] * [1e10, 4., -1e10][id]).collect())
        })
        .unwrap();
        assert_eq!(result, [1., 0.]);

        // Rows 0 and 2 share an expert despite falling in different input tiles.
        let routes = [0, 1, 0, 0]
            .into_iter()
            .map(|id| Ok(std::iter::once((id, 1.))));
        let mut sizes = Vec::new();
        let result = grouped_experts_tiled(&[1., 2., 3., 4.], 1, routes, 2, |id, rows| {
            sizes.push((id, rows.len()));
            Ok(rows.iter().map(|row| row[0]).collect())
        })
        .unwrap();
        assert_eq!(sizes, [(0, 2), (0, 1), (1, 1)]);
        assert_eq!(result, [1., 2., 3., 4.]);
    }
}
