//! Boundary between lane-major cohort values/private roots and one padded chunk.
//! The caller authenticates and retains the original leases. No root publication,
//! device allocation, host readback or separate native workspace here.
use super::*;
use crate::{resident_program::BufferRange, source_gdn::chunk::execution::Geometry};
use zerogravity_core::accelerator::program::GdnContract;

const PRIOR: usize = layout::CHUNK_SCRATCH.end;
const SLOTS: usize = PRIOR + 1;
const NEXT: usize = layout::CHUNK.start + 17;

struct Arena {
    regions: [(usize, usize); SLOTS], // (word offset, logical words)
    words: usize,
}
impl Arena {
    fn new(rows: usize, lanes: usize, geometry: SourceGdnGeometry) -> Result<Self> {
        let g = Geometry::cohort(rows, geometry.value_heads, lanes)?;
        if geometry.contract != GdnContract::HipRocBlasF32SolveV2
            || geometry.key_width != 128
            || geometry.value_width != 128
            || !(1..=16).contains(&geometry.key_heads)
            || !geometry.value_heads.is_multiple_of(geometry.key_heads)
            || geometry.epsilon.to_bits() != 1e-6f32.to_bits()
        {
            return Err(Error::Unsupported("text cohort GDN geometry".into()));
        }
        let mut sizes = [0usize; SLOTS];
        let [_, _, v, beta, decay, state] = g.input_words();
        // Native chunk consumes activated directly; only the post-chunk
        // RMS needs a separate active-width vector.
        sizes[layout::NORMAL] = v;
        sizes[layout::BETA_INPUT] = beta;
        sizes[layout::BETA] = beta;
        sizes[layout::LOG_DECAY] = decay;
        sizes[PRIOR] = state;
        sizes[layout::CHUNK].copy_from_slice(&g.output_words());
        sizes[layout::CHUNK_SCRATCH].copy_from_slice(&g.scratch_words());
        let mut words = 0;
        let mut regions = sizes.map(|n| {
            let offset = words;
            // Geometry bounds every term (at most 8x48 independent heads).
            words += n.next_multiple_of(layout::ALIGNMENT / 4);
            (offset, n)
        });
        regions[layout::CORE] = regions[layout::CHUNK.start + 18];
        Ok(Self { regions, words })
    }

    fn view(&self, owner: &Handle, slot: usize, n: usize) -> Result<Handle> {
        let (offset, words) = self.regions[slot];
        if n == 0 || n != words {
            return Err(Error::State("text cohort GDN scratch role/extent".into()));
        }
        subview(owner, offset * 4, n * 4)
    }
}

pub(in crate::resident_program::text_execution) fn cohort_gdn_words(
    rows: usize,
    lanes: usize,
    geometry: SourceGdnGeometry,
) -> Result<usize> {
    Ok(Arena::new(rows, lanes, geometry)?.words)
}

impl Cold {
    /// All external values are `[lane,token,...]`. Gather *actual* prior key-major
    /// matrices even at nonzero base; scatter only into private candidates.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::resident_program::text_execution) fn gdn_prefill_cohort(
        &self,
        flight: &crate::resident_leases::ResidentSubmission<'_>,
        activated: &Handle,
        gate: &Handle,
        ba: &Handle,
        prior: &[Handle],
        candidate: &[Handle],
        output: &Handle,
        parameters: &[SourceParameter],
        geometry: SourceGdnGeometry,
        rows: usize,
        scratch: &Handle,
        method: crate::source_gdn::chunk::execution::NativeSolve,
    ) -> Result<usize> {
        let lanes = prior.len();
        let arena = Arena::new(rows, lanes, geometry)?;
        if candidate.len() != lanes
            || parameters.len() != 3
            || !self.layout.native_row_regions()
            || self.rocblas_workspace.is_none()
        {
            return Err(Error::State(
                "text cohort GDN candidate/parameter/provider coverage".into(),
            ));
        }
        let vh = geometry.value_heads;
        let state = crate::program_kernels::checked_copy_words(vh, 16384, 16384, 16384)?;
        let groups = lanes * rows * vh;
        let active_words = lanes * rows * (2 * geometry.key_heads + vh) * 128;
        let scratch = subview(scratch, 0, arena.words * 4)?;
        let client = self.service.client();
        // The cohort binder proves physical disjointness of these scratch and
        // state leases; bound every unchecked kernel to its logical tensor here.
        for (handle, words) in [
            (activated, active_words),
            (gate, groups * 128),
            (ba, groups * 2),
            (output, groups * 128),
            (&scratch, arena.words),
        ]
        .into_iter()
        .chain(prior.iter().chain(candidate).map(|h| (h, state)))
        {
            if handle.service != client.service_id() {
                return Err(Error::State("foreign text cohort GDN view".into()));
            }
            BufferRange::new(handle)?.require_exact_len(words * 4)?;
        }
        let packed_prior = arena.view(&scratch, PRIOR, lanes * state)?;
        let packed_next = arena.view(&scratch, NEXT, lanes * state)?;
        let status = self.status_view()?;
        unsafe {
            crate::source_gdn::chunk::gather_prior::launch_unchecked(
                client,
                CubeCount::Static(state.div_ceil(32) as u32, lanes as u32, 1),
                dim(),
                prior.iter().map(|root| arg(root, state)).collect(),
                arg(&packed_prior, lanes * state),
                arg(&status, 1),
            );
        }
        let count = self.gdn_with_scratch(
            flight,
            activated,
            gate,
            ba,
            GdnState::Chunk {
                prior: &packed_prior,
                next: &packed_next,
                private_next: Some(candidate),
            },
            output,
            None,
            parameters,
            geometry,
            rows,
            lanes,
            method,
            |slot, n| arena.view(&scratch, slot, n),
        )?;
        Ok(count + 1)
    }
}
