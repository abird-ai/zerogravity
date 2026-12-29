//! Bounded computation ahead of publication. The caller still owns one
//! turn per token; queued rows carry no authority to advance a root.
use super::*;
use zerogravity_core::session_root::RootBinding;

/// Optional, task-local prompt work. Dropping it never advances the root.
#[derive(Default)]
pub struct PromptWindow(Option<Box<Tile>>);

struct Tile {
    base: RootBinding,
    rows: std::vec::IntoIter<(u32, Vec<PreparedDomain>)>,
    // All intermediate GDN states and KV suffixes, not backing slabs.
    _reservation: TaskDraft,
}

impl StateBridge<'_, '_, '_> {
    /// Consume just the first ID. Never include the final readout ID in
    /// `tokens`. A changed token or restored root invalidates pending work.
    pub fn advance_dynamic_prompt(
        &self,
        owner: &mut TaskCoordinator,
        tokens: &[u32],
        window: &mut PromptWindow,
    ) -> Result<()> {
        if self.math.dtype() != Precision::DynamicFp8Diagnostic {
            return Err(Error::Unsupported("expected dynamic FP8 prompt".into()));
        }
        self.advance_prompt(owner, tokens, window)
    }

    /// Stage causal projections together, publishing only the first row.
    pub fn advance_prompt(
        &self,
        owner: &mut TaskCoordinator,
        tokens: &[u32],
        window: &mut PromptWindow,
    ) -> Result<()> {
        let pending = window.0.take();
        self.check_cancelled()?;
        self.validate_model_owner(owner)?;
        let Some(&id) = tokens.first() else {
            return Err(Error::State("missing prompt token".into()));
        };
        if self.math.dtype() != Precision::DynamicFp8Diagnostic {
            self.require_bf16_prefill()?;
        }
        if self.math.mtp_enabled() {
            return Err(Error::Unsupported(
                "prompt window excludes MTP state".into(),
            ));
        }
        let base = owner.binding();
        let mut tile = pending
            .filter(|t| t.base == base && t.rows.as_slice().first().is_some_and(|r| r.0 == id));
        if tile.is_none() {
            tile = self.prompt_tile::<8>(owner, tokens)?;
        }
        if tile.is_none() {
            tile = self.prompt_tile::<4>(owner, tokens)?;
        }
        if let Some(mut tile) = tile {
            // The usual per-token admission must still fit with staged rows
            // live. If not, release the optional tile before retrying serially.
            let attempt = owner.begin_advance(1)?;
            let mut sizes = self.state_sizes(attempt.frontier(), None)?;
            let capacity = self.append_sizes(attempt.frontier(), &mut sizes)?;
            match self.admit::<1>(owner, attempt, sizes, true, 0) {
                Ok((mut draft, _workspace)) => {
                    self.bind_appends(&mut draft, capacity)?;
                    let (_, domains) = tile.rows.next().expect("nonempty prompt tile");
                    owner.commit_source_bound_state(
                        self.math.source_identity(),
                        draft,
                        domains,
                        self.cancelled,
                    )?;
                    if tile.rows.len() != 0 {
                        tile.base = owner.binding();
                        window.0 = Some(tile);
                    }
                    return Ok(());
                }
                Err(Error::Resource(_)) => {}
                Err(e) => return Err(e),
            }
        }
        self.prefill_state_only(owner, &[id], 1)
    }

    fn prompt_tile<const ROWS: usize>(
        &self,
        owner: &TaskCoordinator,
        tokens: &[u32],
    ) -> Result<Option<Box<Tile>>> {
        let Some(&ids) = tokens.first_chunk::<ROWS>() else {
            return Ok(None);
        };
        if owner.binding().frontier() + ROWS as u64 > self.math.dtype().diagnostic_context()
            || ids
                .iter()
                .any(|&x| u64::from(x) >= self.math.geometry().vocab_size)
        {
            return Ok(None);
        }
        match self.prepare_prompt_tile(owner, ids) {
            Ok(ready) => Ok(Some(ready)),
            Err(Error::Resource(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn prepare_prompt_tile<const ROWS: usize>(
        &self,
        owner: &TaskCoordinator,
        ids: [u32; ROWS],
    ) -> Result<Box<Tile>> {
        let attempt = owner.begin_advance(ROWS as u64)?;
        self.state_sizes(attempt.frontier(), None)?;
        let mut sizes = self.state_sizes(ROWS as u64, None)?;
        sizes.convolution *= ROWS as u64;
        sizes.recurrent *= ROWS as u64;
        let (reservation, _workspace) = self.admit::<ROWS>(owner, attempt, sizes, true, 0)?;
        let mut rows: [_; ROWS] =
            std::array::from_fn(|_| Vec::with_capacity(owner.root().domains.len()));
        let (_, last) = self.forward_rows(
            owner.root(),
            ids,
            TokenReadout::StateOnly,
            None,
            Some(owner),
            &mut rows[..ROWS - 1],
        )?;
        rows[ROWS - 1] = last;
        Ok(Box::new(Tile {
            base: owner.binding(),
            rows: ids.into_iter().zip(rows).collect::<Vec<_>>().into_iter(),
            _reservation: reservation,
        }))
    }
}
