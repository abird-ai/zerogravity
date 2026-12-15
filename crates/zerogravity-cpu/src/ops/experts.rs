//! Group sparse work by expert without changing the router's reduction order.
use crate::{Error, Result};

/// One set of `k` distinct (expert ID, weight) pairs per input row, in
/// accumulation order. Project each expert once over its borrowed input
/// rows. The caller owns routing, expert math and admission: one result,
/// one row + dispatch record per selected slot, and one group at a time.
pub fn grouped_experts<I: ExactSizeIterator<Item = (usize, f32)>>(
    input: &[f32],
    k: usize,
    routes: impl ExactSizeIterator<Item = Result<I>>,
    mut project: impl FnMut(usize, &[&[f32]]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let tokens = routes.len();
    if tokens == 0 || k == 0 || input.is_empty() || !input.len().is_multiple_of(tokens) {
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
    let mut selected = Vec::with_capacity(tokens);
    for group in dispatch.chunk_by(|a, b| a.0 == b.0) {
        selected.clear();
        let mut previous = None;
        for &(_, slot, _) in group {
            let token = slot / k;
            if previous == Some(token) {
                return Err(Error::Malformed("duplicate expert choice".into()));
            }
            previous = Some(token);
            selected.push(&input[token * width..][..width]);
        }
        let output = project(group[0].0, &selected)?;
        if output.len() != group.len() * width {
            return Err(Error::Malformed("expert output geometry".into()));
        }
        for (&(_, slot, weight), row) in group.iter().zip(output.chunks_exact(width)) {
            for (dst, &x) in ranked[slot * width..][..width].iter_mut().zip(row) {
                *dst = x * weight;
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
    }
}
