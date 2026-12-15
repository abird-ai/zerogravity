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
/// rows. The caller owns routing, expert math and admission: one result,
/// one row + dispatch record per selected slot, and one group at a time.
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
    mut project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let tokens = routes.len();
    if tile == 0 || tokens == 0 || k == 0 || input.is_empty() || !input.len().is_multiple_of(tokens)
    {
        return Err(Error::Malformed("expert batch geometry".into()));
    }
    let width = input.len() / tokens;
    let words = input
        .len()
        .checked_mul(k)
        .ok_or_else(|| Error::Limit("ranked expert rows".into()))?;
    let mut dispatch = Vec::new();
    dispatch
        .try_reserve_exact(tokens * k)
        .map_err(|_| Error::Limit("expert dispatch".into()))?;
    for choices in routes {
        let choices = choices?;
        if choices.len() != k {
            return Err(Error::Malformed("expert choices per row".into()));
        }
        for (expert, weight) in choices {
            if !weight.is_finite() {
                return Err(Error::Malformed("nonfinite expert weight".into()));
            }
            dispatch.push((expert, dispatch.len(), weight));
        }
    }
    if dispatch.len() != tokens * k {
        return Err(Error::Malformed("expert route count".into()));
    }
    dispatch.sort_unstable_by_key(|&(expert, slot, _)| (expert, slot));
    let mut ranked = Vec::new();
    ranked
        .try_reserve_exact(words)
        .map_err(|_| Error::Limit("ranked expert rows".into()))?;
    ranked.resize(words, 0.);
    let mut selected = Vec::with_capacity(tokens.min(tile));
    for group in dispatch.chunk_by(|a, b| a.0 == b.0) {
        if group.windows(2).any(|pair| pair[0].1 / k == pair[1].1 / k) {
            return Err(Error::Malformed("duplicate expert choice".into()));
        }
        for part in group.chunks(tile) {
            selected.clear();
            selected.extend(
                part.iter()
                    .map(|&(_, slot, _)| &input[slot / k * width..][..width]),
            );
            let output = project(group[0].0, &selected)?;
            if output.len() != part.len() * width {
                return Err(Error::Malformed("expert output geometry".into()));
            }
            for (&(_, slot, weight), row) in part.iter().zip(output.chunks_exact(width)) {
                for (dst, &x) in ranked[slot * width..][..width].iter_mut().zip(row) {
                    *dst = x * weight;
                }
            }
        }
    }
    let mut result = vec![0.; input.len()];
    for (dst, token) in result
        .chunks_exact_mut(width)
        .zip(ranked.chunks_exact(k * width))
    {
        for row in token.chunks_exact(width) {
            for (sum, &x) in dst.iter_mut().zip(row) {
                *sum += x;
            }
        }
    }
    if !zerogravity_core::numerics::all_finite_f32(&result) {
        return Err(Error::Malformed("nonfinite expert reduction".into()));
    }
    Ok(result)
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
