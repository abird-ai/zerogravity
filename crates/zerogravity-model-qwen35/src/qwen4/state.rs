//! One host reservation before allocating a session's private state.
//! Standalone components pay only for their own state. Parameters, working
//! rows, ranking scratch and authenticated transfers remain separate.
use super::{Error, LayerType, Result, TextConfig, TextSource};
use std::sync::Arc;
use zerogravity_artifacts::source_weights::WindowWorkspace;

pub(super) enum Scope {
    Session(usize),
    Projected(usize),
    Indexer(usize),
    Residuals,
}

pub(super) struct StateReservation {
    pub capacity: usize,
    pub attention_layers: usize,
    pub gdn_words: usize,
    pub ple_words: usize,
    _lease: WindowWorkspace,
}

pub(super) fn extent(n: u128) -> Result<usize> {
    usize::try_from(n).map_err(|_| Error::Limit("Qwen4 text session size".into()))
}

/// Alternate private destinations without overwriting the committed prefix.
pub(super) fn next_plane(committed: usize, cursor: usize) -> usize {
    let next = (cursor + 1) % 3;
    if next == committed {
        (next + 1) % 3
    } else {
        next
    }
}

// Per layer, in f32 words: convolution history and recurrent matrix.
pub(super) fn gdn_layout(c: &TextConfig) -> (u128, u128) {
    let (channels, inner) = c.linear_widths();
    (
        (u128::from(c.linear_conv_kernel_dim) - 1) * u128::from(channels),
        u128::from(c.linear_key_head_dim) * u128::from(inner),
    )
}

impl TextSource {
    /// Probe one session's state on the source host without allocating banks
    /// or creating a root. Opening a session still needs its own live admission.
    pub fn check_session_capacity(&self, capacity: usize) -> Result<()> {
        StateReservation::admit(self, Scope::Session(capacity)).map(drop)
    }
}

impl StateReservation {
    pub fn admit(model: &TextSource, scope: Scope) -> Result<Arc<Self>> {
        let c = model.config();
        let (capacity, attention, indexers, recurrent) = match scope {
            Scope::Session(n) | Scope::Projected(n) => {
                if c.linear_conv_kernel_dim != 4 {
                    return Err(Error::Unsupported(
                        "Qwen4 GDN requires four convolution taps".into(),
                    ));
                }
                let full = c
                    .layer_types
                    .iter()
                    .filter(|&&k| k == LayerType::FullAttention)
                    .count();
                (n, full, full, c.layer_types.len() - full)
            }
            Scope::Indexer(n) => (n, 0, 1, 0),
            Scope::Residuals => (0, 0, 0, 0),
        };
        if !matches!(scope, Scope::Residuals)
            && (capacity == 0
                || capacity as u64 > c.max_position_embeddings
                || capacity - 1 > i32::MAX as usize)
        {
            return Err(Error::Limit("Qwen4 session capacity".into()));
        }

        // Bound dimensions <= 2^20, layers <= 4096, capacity <= 2^31.
        // Include both Arc counts and the owning slice handle per K/V row.
        let width = u128::from(c.num_key_value_heads) * u128::from(c.head_dim);
        let slab = (4 * width).next_multiple_of(align_of::<usize>() as u128)
            + (2 * size_of::<usize>() + size_of::<Arc<[f32]>>()) as u128;
        let projected = matches!(scope, Scope::Projected(_));
        let kv = if projected {
            0
        } else {
            2 * attention as u128 * capacity as u128 * slab
        };
        let groups = capacity as u128 / u128::from(c.indexer_compress_ratio);
        let key = if projected {
            0
        } else {
            indexers as u128 * u128::from(c.indexer_head_dim)
        };

        // Host state has committed and draft copies. QSA appends pooled
        // keys once; only the incomplete group needs two independent sums.
        // Projected KV, pooled keys, partial sums and recurrence use device leases.
        let (history, matrix) = gdn_layout(c);
        let gdn = if projected { 0 } else { history + matrix };
        if !matches!(scope, Scope::Indexer(_)) && c.ple_conv_kernel_size != 4 {
            return Err(Error::Unsupported(
                "Qwen4 PLE requires a four-tap convolution".into(),
            ));
        }
        let ple = if projected || matches!(scope, Scope::Indexer(_)) {
            0
        } else {
            u128::from(c.hidden_size)
                * u128::from(c.hc_count)
                * (u128::from(c.ple_conv_kernel_size) - 1)
                * u128::from(c.ngram_size)
        };
        // One shared owner (including Arc counts), never one lease per alias.
        let owner = (size_of::<Self>() + 2 * size_of::<usize>()) as u128;
        let lease = model.source().reserve_session_state(
            extent(kv + 4 * groups * key)?,
            extent(owner + 2 * 4 * (key + recurrent as u128 * gdn + ple))?,
        )?;
        Ok(Arc::new(Self {
            capacity,
            attention_layers: attention,
            gdn_words: extent(gdn)?,
            ple_words: extent(ple)?,
            _lease: lease,
        }))
    }
}

/// Reserve large, capacity-derived vectors fallibly before filling them.
pub(super) fn slots<T>(n: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| Error::Limit("Qwen4 state allocation".into()))?;
    Ok(values)
}

pub(super) fn zeros(n: usize) -> Result<Vec<f32>> {
    let mut values = slots(n)?;
    values.resize(n, 0.);
    Ok(values)
}
