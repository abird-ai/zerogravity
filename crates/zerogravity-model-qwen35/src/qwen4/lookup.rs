//! Qwen4 bigram/trigram addressing. The current token (including EOS)
//! sees its predecessors. Only a *preceding* text EOS breaks history.
use super::{Error, GgufValue, Header, Result, TextConfig, TextSource, VerifiedTensorSource};
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_artifacts::source_weights::{
    GatheredRows, VerifiedLookup, VerifiedMatrix, WindowProjector, WindowWeight, WindowWorkspace,
};
use zerogravity_core::accelerator::{NgramRows, SourceIdentity, program::MatrixAxes};
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};

pub(super) const WEIGHT: &str = "per_layer_token_embd.weight";

pub(super) struct Table {
    hash: Hash,
    storage: Storage,
}

enum Storage {
    Gguf(VerifiedLookup),
    Original {
        matrices: Vec<VerifiedMatrix>,
        _metadata: WindowWorkspace,
    },
}

struct Hash {
    multipliers: [u64; 3],
    heads: Vec<(u64, u64)>,
}

impl Table {
    pub(super) fn max_gather_tokens(&self) -> usize {
        let rows = match &self.storage {
            Storage::Gguf(matrix) => matrix.max_gather_rows(),
            Storage::Original { matrices, .. } => matrices[0].max_gather_rows(),
        };
        rows / self.hash.heads.len()
    }

    fn gather(
        &self,
        source: &VerifiedTensorSource,
        count: usize,
        addresses: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
        projector: Option<&dyn WindowProjector>,
    ) -> Result<GatheredRows> {
        match &self.storage {
            Storage::Gguf(matrix) => {
                source.gather_lookup_with(matrix, count, addresses, cancelled, projector)
            }
            Storage::Original { matrices, .. } => {
                source.gather_sharded_rows_with(matrices, count, addresses, cancelled, projector)
            }
        }
    }

    pub(super) fn tensor_count(&self) -> usize {
        match &self.storage {
            Storage::Gguf(matrix) => 1 + usize::from(matrix.has_scale()),
            Storage::Original { matrices, .. } => 3 + matrices.len(),
        }
    }

    pub(super) fn visit_weights(
        &self,
        visit: &mut dyn FnMut(&str, WindowWeight) -> Result<()>,
    ) -> Result<()> {
        match &self.storage {
            Storage::Gguf(matrix) if matrix.has_scale() => {
                Err(Error::Unsupported("scaled Qwen4 PLE window weight".into()))
            }
            Storage::Gguf(_) => visit(WEIGHT, WindowWeight::Lookup),
            Storage::Original { matrices, .. } => matrices
                .iter()
                .try_for_each(|matrix| visit(&matrix.tensor().name, WindowWeight::Lookup)),
        }
    }

    pub(super) fn bind(header: &Header<'_>, c: &TextConfig) -> Result<Self> {
        let matrix = header.0.gguf_lookup(WEIGHT)?;
        let count = c.heads_per_ngram as usize * 2;
        if matrix.columns() != c.ple_embed_dim as usize / count {
            return Err(Error::Malformed("Qwen4 PLE table width".into()));
        }
        let array = |key: &str, len| match header.get(key) {
            Some(GgufValue::U64Array(v)) if v.len() == len => Ok(v.as_slice()),
            _ => Err(Error::Malformed(format!("Qwen4 expected U64[{len}] {key}"))),
        };
        let hash = Hash::bind(
            c,
            array("ple.layer_multipliers", 3)?,
            array("ple.head_offsets", count)?,
            array("ple.head_vocab_sizes", count)?,
            matrix.rows(),
        )?;
        Ok(Self {
            hash,
            storage: Storage::Gguf(matrix),
        })
    }

    pub(super) fn original(
        source: &VerifiedTensorSource,
        c: &TextConfig,
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        let check = || {
            if cancelled.load(Ordering::Acquire) {
                return Err(Error::State("Qwen4 PLE binding cancelled".into()));
            }
            Ok(())
        };
        check()?;
        let count = c.heads_per_ngram as usize * 2;
        let width = c.ple_embed_dim as usize / count;
        // Validated head geometry, three integer operands and bounded role names.
        let _scratch = source.reserve_workspace((3 + 2 * count) * size_of::<u64>() + 512)?;
        let layer = c.ple_layer_ids[0] - 1;
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        let shards = format!("{prefix}.ngram_embedding.");
        let parts = source
            .tensor_names()
            .filter(|name| name.starts_with(&shards))
            .count();
        if parts == 0 || parts as u64 != c.split_ngram_parts {
            return Err(Error::Malformed("Qwen4 PLE shard count".into()));
        }
        let metadata = source.reserve_workspace(parts * size_of::<VerifiedMatrix>())?;
        let mut matrices = Vec::with_capacity(parts);
        let mut rows = 0usize;
        // Numeric member order, not directory order or a uniform shard stride.
        for i in 0..parts {
            check()?;
            let name = format!("{shards}shard_{i}.weight");
            let matrix = source.matrix(&name, MatrixAxes::OutputInput)?;
            if matrix.tensor().kind != StoredTensorEncoding::Scalar(ScalarDType::Bf16)
                || matrix.columns() != width
            {
                return Err(Error::Malformed(format!("Qwen4 PLE shard: {name}")));
            }
            rows = rows
                .checked_add(matrix.rows())
                .ok_or_else(|| Error::Limit("Qwen4 PLE table rows".into()))?;
            matrices.push(matrix);
        }
        let read = |key: &str, len| -> Result<Vec<u64>> {
            let values = source.read_i64_vector(&format!("{prefix}.{key}"), len, cancelled)?;
            let mut out = Vec::with_capacity(values.len());
            for value in values {
                out.push(
                    u64::try_from(value)
                        .map_err(|_| Error::Malformed(format!("negative Qwen4 PLE {key}")))?,
                );
            }
            Ok(out)
        };
        let hash = Hash::bind(
            c,
            &read("layer_multipliers", 3)?,
            &read("ngram_heads_offsets", count)?,
            &read("ngram_heads_vocab_sizes", count)?,
            rows,
        )?;
        check()?;
        Ok(Self {
            hash,
            storage: Storage::Original {
                matrices,
                _metadata: metadata,
            },
        })
    }
}

impl Hash {
    fn bind(
        c: &TextConfig,
        multipliers: &[u64],
        offsets: &[u64],
        sizes: &[u64],
        rows: usize,
    ) -> Result<Self> {
        if sizes[0] < c.ngram_vocab_size_base || sizes.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Malformed("Qwen4 PLE vocabulary sizes".into()));
        }
        Self::new(
            c.vocab_size,
            multipliers.try_into().expect("checked triple"),
            offsets,
            sizes,
            c.make_ngram_vocab_size_divisible_by,
            rows as u64,
        )
    }

    fn new(
        vocab: u64,
        multipliers: [u64; 3],
        offsets: &[u64],
        sizes: &[u64],
        padding: u64,
        rows: u64,
    ) -> Result<Self> {
        // Transformers uses odd multipliers and signed int64 products.
        // A float-rounded 45-bit multiplier would lose its low bit.
        if multipliers.iter().any(|&m| {
            m.is_multiple_of(2) || m.checked_mul(vocab - 1).is_none_or(|n| n > i64::MAX as u64)
        }) {
            return Err(Error::Malformed("Qwen4 PLE integer product".into()));
        }
        let mut end = 0;
        let mut heads = Vec::with_capacity(sizes.len());
        for (&offset, &size) in offsets.iter().zip(sizes) {
            if offset != end || size == 0 {
                return Err(Error::Malformed("Qwen4 PLE head ranges".into()));
            }
            end = offset
                .checked_add(size)
                .filter(|&n| n <= i32::MAX as u64) // GGML gather indices
                .ok_or_else(|| Error::Limit("Qwen4 PLE head span".into()))?;
            heads.push((offset, size));
        }
        if end.checked_next_multiple_of(padding) != Some(rows) {
            return Err(Error::Malformed("Qwen4 PLE padded rows".into()));
        }
        Ok(Self { multipliers, heads })
    }

    fn rows<'a>(
        &'a self,
        previous: &mut [u32; 2],
        token: u32,
        eos: u32,
    ) -> impl Iterator<Item = usize> + use<'a> {
        let [a, b, c] = self.multipliers;
        let bigram = (u64::from(token) * a) ^ (u64::from(previous[0]) * b);
        let trigram = bigram ^ (u64::from(previous[1]) * c);
        *previous = tail(token, previous[0], eos);
        self.heads
            .iter()
            .enumerate()
            .map(move |(i, &(offset, size))| {
                let key = if i < self.heads.len() / 2 {
                    bigram
                } else {
                    trigram
                };
                (offset + key % size) as usize
            })
    }
}

fn tail(last: u32, prior: u32, eos: u32) -> [u32; 2] {
    if last == eos { [eos; 2] } else { [last, prior] }
}

/// Independent of convolution, recurrent and attention state. Copy into
/// private work; the caller publishes only with the rest of the forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookupHistory {
    source: SourceIdentity,
    position: u64,
    previous: [u32; 2],
    eos: u32,
}

impl LookupHistory {
    pub fn position(&self) -> u64 {
        self.position
    }
}

#[cfg(all(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
impl LookupHistory {
    pub(super) fn previous(&self) -> [u32; 2] {
        self.previous
    }

    pub(super) fn advance_ids(&mut self, tokens: &[u32], end: u64) {
        for &token in tokens {
            self.previous = tail(token, self.previous[0], self.eos);
        }
        self.position = end;
    }
}

pub struct Lookup {
    rows: GatheredRows,
    next: LookupHistory,
}

impl Lookup {
    /// Token-major concatenation of head vectors.
    pub fn values(&self) -> &[f32] {
        self.rows.values()
    }
    pub fn next_history(&self) -> LookupHistory {
        self.next
    }
}

impl TextSource {
    pub fn initial_history(&self) -> LookupHistory {
        LookupHistory {
            source: self.source.source_identity(),
            position: 0,
            previous: [self.config.eos_token_id; 2],
            eos: self.config.eos_token_id,
        }
    }

    pub(super) fn lookup_end(&self, history: LookupHistory, tokens: &[u32]) -> Result<u64> {
        if history.source != self.source.source_identity()
            || history.eos != self.config.eos_token_id
        {
            return Err(Error::State("Qwen4 lookup issuer".into()));
        }
        if history
            .previous
            .iter()
            .any(|&id| u64::from(id) >= self.config.vocab_size)
            || (history.previous[0] == history.eos && history.previous[1] != history.eos)
        {
            return Err(Error::State("Qwen4 lookup history".into()));
        }
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&t| u64::from(t) >= self.config.vocab_size)
        {
            return Err(Error::Malformed("Qwen4 lookup token domain".into()));
        }
        history
            .position
            .checked_add(tokens.len() as u64)
            .filter(|&n| n <= self.config.max_position_embeddings)
            .ok_or_else(|| Error::Limit("Qwen4 lookup context".into()))
    }

    pub fn lookup(
        &self,
        history: LookupHistory,
        tokens: &[u32],
        cancelled: &AtomicBool,
    ) -> Result<Lookup> {
        self.lookup_with(history, tokens, cancelled, None)
    }

    pub(super) fn lookup_with(
        &self,
        mut history: LookupHistory,
        tokens: &[u32],
        cancelled: &AtomicBool,
        projector: Option<&dyn WindowProjector>,
    ) -> Result<Lookup> {
        history.position = self.lookup_end(history, tokens)?;
        let hash = &self.lookup.hash;
        let count = tokens
            .len()
            .checked_mul(hash.heads.len())
            .ok_or_else(|| Error::Limit("Qwen4 lookup size".into()))?;
        let rows = if let Some(projector) = projector {
            if !self.source.same_issuer(projector.source()) {
                return Err(Error::State("foreign Qwen4 lookup projector".into()));
            }
            if cancelled.load(Ordering::Acquire) {
                return Err(Error::State("Qwen4 lookup cancelled".into()));
            }
            if tokens.len() > self.lookup.max_gather_tokens() {
                return Err(Error::Limit("Qwen4 PLE gather capacity".into()));
            }
            let bytes = count
                .checked_mul(size_of::<u32>())
                .ok_or_else(|| Error::Limit("Qwen4 PLE address bytes".into()))?;
            let _scratch = self.source.reserve_workspace(bytes)?;
            // No bound head contains u32::MAX. An incomplete write, misplaced
            // head or padded row must fail before the first authenticated read.
            let mut addresses = vec![u32::MAX; count];
            projector.ngram(
                NgramRows {
                    tokens,
                    previous: history.previous,
                    eos: history.eos,
                    multipliers: hash.multipliers,
                    heads: &hash.heads,
                    addresses: &mut addresses,
                },
                cancelled,
            )?;
            if addresses
                .iter()
                .zip(hash.heads.iter().cycle())
                .any(|(&row, &(offset, size))| !(offset..offset + size).contains(&u64::from(row)))
            {
                return Err(Error::State("Qwen4 PLE projected head row".into()));
            }
            let rows = self.lookup.gather(
                &self.source,
                count,
                addresses.into_iter().map(|row| row as usize),
                cancelled,
                Some(projector),
            )?;
            // Stage only source IDs, never a device-derived history. A single
            // token inherits its predecessor from the incoming window.
            let (&last, prefix) = tokens.split_last().expect("validated nonempty lookup");
            let prior = prefix.last().copied().unwrap_or(history.previous[0]);
            history.previous = tail(last, prior, history.eos);
            rows
        } else {
            let addresses = tokens
                .iter()
                .flat_map(|&t| hash.rows(&mut history.previous, t, history.eos));
            self.lookup
                .gather(&self.source, count, addresses, cancelled, None)?
        };
        Ok(Lookup {
            rows,
            next: history,
        })
    }
}
// Captured from Transformers 5.20.2 Qwen4ExpTextNGramEmbedding,
// diagnostic seed 1234, not inferred checkpoint parameters.
#[cfg(test)]
mod tests {
    use super::*;
    const MULTIPLIERS: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];

    #[test]
    fn transformer_addresses_survive_every_split() {
        let tokens = [
            361, 26003, 29, 248046, 248068, 0, 248044, 248319, 23, 18, 248044, 248044, 17, 361,
            26003, 29,
        ];
        let hash = Hash::new(
            248320,
            MULTIPLIERS,
            &[
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
                90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            ],
            &[
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ],
            512,
            160003584,
        )
        .unwrap();
        let expected: [usize; 256] = [
            6076371, 13193599, 28493883, 37638688, 49071566, 56779502, 66543732, 71351617,
            88798665, 93253493, 106069970, 110159430, 126581317, 131879848, 148462350, 151508279,
            4193515, 13141960, 29182714, 30886105, 46595013, 54143328, 65010480, 70135018,
            88172746, 93878298, 106963057, 116647503, 127774024, 131668639, 142698801, 151426617,
            9431530, 15701307, 26762362, 31515484, 49660791, 57441957, 60773794, 76750471,
            85697076, 93405006, 108796963, 118017163, 120898606, 137945896, 149553021, 151714261,
            1977892, 18957013, 28289553, 39741382, 49295001, 58264135, 63221110, 74636857,
            81276788, 99465039, 100016414, 115529843, 122951637, 138057219, 143243913, 153840402,
            5345049, 15633548, 25724614, 39533736, 42977602, 58399651, 66794971, 74208188,
            85207510, 92470224, 100680686, 112225264, 125949785, 133281260, 146722959, 151988677,
            2818968, 10049166, 25505854, 34809668, 46437303, 50835705, 64313504, 76112705,
            83248644, 96439933, 105431428, 118234915, 122932845, 136062977, 145600935, 150531147,
            1588242, 12699658, 29673291, 34351347, 47127480, 54232182, 63082576, 75845081,
            84022092, 96274689, 106106291, 113741716, 126571241, 139722341, 143590912, 152445369,
            1464083, 17662187, 20055672, 30568612, 40696707, 54637979, 62277139, 74835424,
            85500802, 90692701, 100995293, 119338867, 121688594, 139095709, 149503347, 155497583,
            9804991, 18518311, 22677593, 38549547, 46780391, 55248050, 65740213, 78316128,
            85300312, 96474484, 109554483, 110433678, 129269511, 132629484, 149338331, 154376736,
            2157250, 16654067, 20453522, 35803530, 41153669, 53970537, 63404628, 71572220,
            87403667, 95552162, 108635623, 112542833, 123325448, 132902851, 144424142, 150084242,
            2925106, 13071240, 21662777, 30055894, 46548420, 52955010, 62033685, 77818399,
            81425148, 90381524, 102649806, 118539333, 126310047, 131606348, 145573953, 151464486,
            1179884, 18354432, 27190838, 30055442, 42552116, 57868728, 64784150, 71135977,
            87339278, 94072764, 108971965, 118838105, 126544371, 133134963, 144843055, 159640977,
            2868500, 13074133, 29717803, 34910596, 42426166, 58590002, 66780164, 76229537,
            87313836, 93489641, 101433594, 117220806, 125896644, 133998260, 149440795, 152254715,
            304257, 16151807, 22668547, 37622859, 42634182, 59861422, 61113458, 73521154, 89423785,
            91395336, 105917643, 113627630, 122805803, 135364964, 140331703, 158444190, 4193515,
            13141960, 29182714, 30886105, 46595013, 54143328, 65010480, 70135018, 84120472,
            92223878, 109204599, 119088499, 126292605, 131410397, 142095752, 153000108, 9431530,
            15701307, 26762362, 31515484, 49660791, 57441957, 60773794, 76750471, 85697076,
            93405006, 108796963, 118017163, 120898606, 137945896, 149553021, 151714261,
        ];
        for split in 0..=tokens.len() {
            let mut previous = [248044; 2];
            let mut actual = Vec::new();
            for chunk in [&tokens[..split], &tokens[split..]] {
                for &id in chunk {
                    actual.extend(hash.rows(&mut previous, id, 248044));
                }
            }
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn refuse_unsafe_products_overlaps_and_padding() {
        assert!(Hash::new(248320, [1, 1, (1 << 46) + 1], &[0, 11], &[11, 13], 16, 32).is_err());
        let rounded = MULTIPLIERS.map(|m| m as f32 as u64);
        assert!(Hash::new(248320, rounded, &[0, 11], &[11, 13], 16, 32).is_err());
        assert!(Hash::new(248320, MULTIPLIERS, &[0, 10], &[11, 13], 16, 32).is_err());
        assert!(Hash::new(248320, MULTIPLIERS, &[0, 11], &[11, 0], 16, 16).is_err());
        assert!(Hash::new(248320, MULTIPLIERS, &[0, 11], &[11, 13], 16, 24).is_err());
    }
}
