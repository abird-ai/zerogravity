//! Pinned ATen CPU BF16 PV accumulator; no transposed GEMV/QK or native authority.
// PyTorch cf30153c4c131c8164ee7798e5022d810682e2cb, LinearAlgebra.cpp and
// cpu/BlasKernel.cpp. BSD notice: transcendentals/softmax/PYTORCH-LICENSE.txt.
use crate::{Error, Result, accelerator::SourceIdentity};

#[derive(Clone, Copy, Debug)]
pub struct Bf16PvGeometry {
    /// Full current-call query extent, not the number of already computed tokens.
    pub query_rows: usize,
    /// Original BMM contraction including masked future columns in this call.
    pub contraction: usize,
    pub output_width: usize,
}

/// One output before its original BF16 store. Inputs are actual finite BF16
/// active-prefix probabilities/V, not expected rows. Absent future terms have
/// source softmax probability+0; no cache row or source operand is fabricated.
pub fn bf16_pv_f32_accumulator(
    source: SourceIdentity,
    probabilities: &[f32],
    values: &[f32],
    geometry: Bf16PvGeometry,
) -> Result<f32> {
    if probabilities.len() != values.len() {
        return Err(Error::Unsupported("BF16 PV finite source geometry".into()));
    }
    let [[sum]] = accumulate(source, [probabilities], [geometry], |i| {
        let v = &values[i];
        if !v.is_finite() || v.to_bits() & 0xffff != 0 {
            return Err(Error::Malformed("BF16 PV finite source words".into()));
        }
        Ok(std::array::from_ref(v))
    })?;
    Ok(sum)
}

const PANEL: usize = 256;
pub(crate) const HEAD_SCRATCH_BYTES: usize = 4 * PANEL * size_of::<f32>();

/// Stream validated, widened BF16 V rows in token order. The caller
/// retains the row owner and performs the one final BF16 conversion.
pub(crate) fn bf16_pv_f32_head<'a>(
    source: SourceIdentity,
    probabilities: &[f32],
    geometry: Bf16PvGeometry,
    output: &mut [f32],
    row: impl FnMut(usize) -> Result<&'a [f32]>,
) -> Result<()> {
    bf16_pv_f32_heads(source, [probabilities], [geometry], output, row)
}

/// Queries sharing one V head may have different active lengths and
/// contraction tails. Reuse each common row without combining reductions.
pub(super) fn bf16_pv_f32_heads<'a, const H: usize>(
    source: SourceIdentity,
    probabilities: [&[f32]; H],
    geometry: [Bf16PvGeometry; H],
    output: &mut [f32],
    mut row: impl FnMut(usize) -> Result<&'a [f32]>,
) -> Result<()> {
    let width = geometry[0].output_width;
    if !matches!(width, 256 | 512) || output.len() != H * width {
        return Err(Error::Unsupported("BF16 PV head width".into()));
    }
    for i in 0..width / PANEL {
        let values = |t| {
            let values = row(t)?;
            if values.len() != width {
                return Err(Error::Malformed("BF16 PV value head extent".into()));
            }
            Ok(&values.as_chunks::<PANEL>().0[i])
        };
        let panels = compute_panels(source, probabilities, geometry, values)?;
        for (head, panel) in output.chunks_exact_mut(width).zip(panels) {
            head.as_chunks_mut::<PANEL>().0[i] = panel;
        }
    }
    Ok(())
}

fn compute_panels<'a, const H: usize>(
    source: SourceIdentity,
    probabilities: [&[f32]; H],
    geometry: [Bf16PvGeometry; H],
    values: impl FnMut(usize) -> Result<&'a [f32; PANEL]>,
) -> Result<[[f32; PANEL]; H]> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above. Same four streams, no FMA.
        return unsafe { panel_avx2(source, probabilities, geometry, values) };
    }
    accumulate(source, probabilities, geometry, values)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn panel_avx2<'a, const H: usize>(
    source: SourceIdentity,
    probabilities: [&[f32]; H],
    geometry: [Bf16PvGeometry; H],
    values: impl FnMut(usize) -> Result<&'a [f32; PANEL]>,
) -> Result<[[f32; PANEL]; H]> {
    accumulate(source, probabilities, geometry, values)
}

// A small token panel keeps two vectors per query in registers across
// four visits to a stream. Each V pair feeds all queries; never contract
// multiplication with addition or combine different token streams.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn accumulate_tile<const N: usize, const H: usize>(
    partial: &mut [[[f32; N]; 4]; H],
    probabilities: [&[f32]; H],
    start: usize,
    rows: [&[f32; N]; 16],
) {
    use std::arch::x86_64::*;
    assert!(N.is_multiple_of(16) && H.is_multiple_of(4));
    for lane in 0..4 {
        if lane + 1 < 4 {
            for i in (lane + 1..16).step_by(4) {
                crate::avx2::prefetch_row::<N>(rows[i], 0);
            }
        }
        // Keep four queries in registers; the next group reuses the same
        // four V rows before advancing to the next stream.
        for (partial, probabilities) in partial
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(probabilities.as_chunks::<4>().0)
        {
            for offset in (0..N).step_by(16) {
                // SAFETY: the panel width is a multiple of two vectors.
                let load = |v: &[f32; N]| unsafe {
                    let p = v.as_ptr().add(offset);
                    [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))]
                };
                let mut sums = partial.each_ref().map(|head| load(&head[lane]));
                for i in (lane..16).step_by(4) {
                    let [lo, hi] = load(rows[i]);
                    for (sum, p) in sums.iter_mut().zip(probabilities) {
                        let weight = _mm256_set1_ps(p[start + i]);
                        sum[0] = _mm256_add_ps(sum[0], _mm256_mul_ps(lo, weight));
                        sum[1] = _mm256_add_ps(sum[1], _mm256_mul_ps(hi, weight));
                    }
                }
                for (head, [lo, hi]) in partial.iter_mut().zip(sums) {
                    // SAFETY: the same full 16-column panel loaded above.
                    unsafe {
                        let p = head[lane].as_mut_ptr().add(offset);
                        _mm256_storeu_ps(p, lo);
                        _mm256_storeu_ps(p.add(8), hi);
                    }
                }
            }
        }
    }
}

/// Keep the original four FP32 partials *per column*, never across columns.
#[inline(always)]
fn accumulate<'a, const N: usize, const H: usize>(
    source: SourceIdentity,
    probabilities: [&[f32]; H],
    geometry: [Bf16PvGeometry; H],
    mut values: impl FnMut(usize) -> Result<&'a [f32; N]>,
) -> Result<[[f32; N]; H]> {
    const {
        assert!(matches!(H, 1 | 2 | 4 | 8));
    }
    if !source.is_bound() {
        return Err(Error::State("BF16 PV actual source".into()));
    }
    if geometry.iter().zip(probabilities).any(|(g, p)| {
        !(1..=32_768).contains(&g.contraction)
            || !(1..=g.contraction.min(64)).contains(&g.query_rows)
            || !matches!(g.output_width, 256 | 512)
            || g.output_width != geometry[0].output_width
            || p.is_empty()
            || p.len() > g.contraction
    }) {
        return Err(Error::Unsupported("BF16 PV finite source geometry".into()));
    }
    if probabilities
        .into_iter()
        .flatten()
        .any(|p| !p.is_finite() || p.to_bits() & 0xffff != 0 || !(0.0..=1.0).contains(p))
    {
        return Err(Error::Malformed("BF16 PV finite source words".into()));
    }
    // Every complete group in the common prefix uses the same four
    // streams. Only the short end of each query needs its own boundary.
    let common = probabilities.iter().map(|p| p.len()).min().unwrap() / 4 * 4;
    let mut partial = [[[0.0f32; N]; 4]; H];
    let add = |dst: &mut [f32; N], row: &[f32; N], p: f32| {
        for (sum, &v) in dst.iter_mut().zip(row) {
            *sum += v * p;
        }
    };
    let mut start = 0;
    #[cfg(target_arch = "x86_64")]
    if matches!(H, 4 | 8) && N == PANEL && is_x86_feature_detected!("avx2") {
        while start + 16 <= common {
            let mut rows = [values(start)?; 16];
            for (i, row) in rows.iter_mut().enumerate().skip(1) {
                *row = values(start + i)?;
            }
            // SAFETY: AVX2 detected; all streams cover this complete tile.
            unsafe {
                accumulate_tile(&mut partial, probabilities, start, rows);
            }
            start += 16;
        }
    }
    while start < common {
        let row = values(start)?;
        for h in 0..H {
            add(&mut partial[h][start % 4], row, probabilities[h][start]);
        }
        start += 1;
    }
    for h in 0..H {
        // Missing masked terms still affect the ATen tail boundary.
        // Cached calls instead use each row's exact contraction.
        let end = geometry[h].contraction / 4 * 4;
        for (i, &p) in probabilities[h].iter().enumerate().skip(common) {
            let lane = if i < end { i % 4 } else { 0 };
            add(&mut partial[h][lane], values(i)?, p);
        }
    }
    let sums = partial.map(|[mut sum, b, c, d]| {
        for i in 0..N {
            sum[i] = ((sum[i] + b[i]) + c[i]) + d[i];
        }
        sum
    });
    if sums.as_flattened().iter().any(|v| !v.is_finite()) {
        return Err(Error::Malformed("BF16 PV FP32 accumulator overflow".into()));
    }
    Ok(sums)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> SourceIdentity {
        SourceIdentity::for_new_allocation().unwrap()
    }
    fn geometry(contraction: usize, width: usize) -> Bf16PvGeometry {
        Bf16PvGeometry {
            query_rows: 1,
            contraction,
            output_width: width,
        }
    }
    #[test]
    fn four_partials_and_original_full_call_contraction_are_distinct_from_serial_gemv() {
        let probabilities = [0.5, 0.125, 0.125, 0.125, 0.0625, 0.0625];
        let values = [
            2.0,
            2.0f32.powi(-21),
            -8.0,
            2.0f32.powi(-21),
            2.0f32.powi(-20),
            2.0f32.powi(-20),
        ];
        let result =
            bf16_pv_f32_accumulator(source(), &probabilities, &values, geometry(6, 512)).unwrap();
        assert_eq!(result.to_bits(), 2.0f32.powi(-24).to_bits());
        let serial = probabilities
            .iter()
            .zip(values)
            .fold(0.0, |sum, (p, v)| sum + p * v);
        assert_eq!(serial.to_bits(), (3.0 * 2.0f32.powi(-24)).to_bits());
        // Same active6 inputs inside a genuine8-row prefill have a different tail assignment.
        let shape = Bf16PvGeometry {
            query_rows: 8,
            contraction: 8,
            output_width: 512,
        };
        assert_eq!(
            bf16_pv_f32_accumulator(source(), &probabilities, &values, shape)
                .unwrap()
                .to_bits(),
            serial.to_bits()
        );
        // Active values are identical, including across the panel boundary.
        // A masked suffix changes the reduction, not which rows may be read.
        let rows = values.map(|v| {
            let mut row = [v; 512];
            row[256..].fill(-v);
            row
        });
        for (shape, expected) in [(geometry(6, 512), result), (shape, serial)] {
            let mut out = [0.; 512];
            bf16_pv_f32_head(source(), &probabilities, shape, &mut out, |t| Ok(&rows[t])).unwrap();
            assert_eq!(out[..256], [expected; 256]);
            assert_eq!(out[256..], [-expected; 256]);
        }
    }
    #[test]
    fn retired_actual_six_term_operand_fixture_matches_source_pv_bf16_word() {
        // Test-only actual softmax/currentV + genuine priorV from healthy v2; never runtime operands.
        let p = [
            0x383b0000, 0x3d170000, 0x3e5a0000, 0x3e770000, 0x3e110000, 0x3ebc0000,
        ]
        .map(f32::from_bits);
        let v = [
            0xbed00000, 0xbf150000, 0x3e4b0000, 0xbf0a0000, 0x3f0c0000, 0x3e600000,
        ]
        .map(f32::from_bits);
        let result = bf16_pv_f32_accumulator(source(), &p, &v, geometry(6, 512)).unwrap();
        assert_eq!(
            super::super::norm::round_bf16(result).unwrap().to_bits(),
            0x3d460000
        );
        let serial = p.iter().zip(v).fold(0.0, |sum, (p, v)| sum + p * v);
        assert_eq!(
            super::super::norm::round_bf16(serial).unwrap().to_bits(),
            0x3d470000
        );
    }
    #[test]
    fn all_finite_context_lengths_and_both_widths_keep_exact_constant_columns() {
        for width in [256, 512] {
            for n in 1..=64 {
                let p = vec![0.125; n];
                let v = vec![-0.5; n];
                assert_eq!(
                    bf16_pv_f32_accumulator(source(), &p, &v, geometry(n, width)).unwrap(),
                    -(n as f32) / 16.0
                );
                let shape = Bf16PvGeometry {
                    query_rows: n,
                    contraction: n,
                    output_width: width,
                };
                assert_eq!(
                    bf16_pv_f32_accumulator(source(), &p, &v, shape).unwrap(),
                    -(n as f32) / 16.0
                );
            }
        }
    }
    #[test]
    fn malformed_precision_extent_probability_and_nonfinite_refuse() {
        for shape in [
            geometry(0, 256),
            geometry(32_769, 512),
            geometry(1, 128),
            Bf16PvGeometry {
                query_rows: 0,
                contraction: 1,
                output_width: 256,
            },
            Bf16PvGeometry {
                query_rows: 2,
                contraction: 1,
                output_width: 256,
            },
        ] {
            assert!(bf16_pv_f32_accumulator(source(), &[1.0], &[1.0], shape).is_err());
        }
        for p in [f32::NAN, -1.0, 2.0, f32::from_bits(0x3f000001)] {
            assert!(bf16_pv_f32_accumulator(source(), &[p], &[1.0], geometry(1, 256)).is_err());
        }
        assert!(
            bf16_pv_f32_accumulator(source(), &[1.0], &[f32::INFINITY], geometry(1, 512)).is_err()
        );
        assert!(bf16_pv_f32_accumulator(source(), &[1.0, 0.0], &[1.0], geometry(2, 512)).is_err());
        assert!(
            bf16_pv_f32_accumulator(source(), &[1.0, 0.0], &[1.0, 1.0], geometry(1, 512)).is_err()
        );
        assert_eq!(
            bf16_pv_f32_accumulator(source(), &[0.0], &[-0.0], geometry(1, 256))
                .unwrap()
                .to_bits(),
            0
        );
    }

    #[test]
    #[ignore = "requires independently captured pinned Torch CPU BMM archive"]
    fn original_torch_bmm_archive_all_words() {
        use sha2::{Digest, Sha256};
        let path = std::env::var("ZG_TORCH_CPU_PV_REFERENCE").expect("original reference path");
        let file = std::fs::File::open(path).unwrap();
        assert_eq!(file.metadata().unwrap().len(), 2_093_584);
        let mut bytes = Vec::new();
        let mut limited = std::io::Read::take(file, 2_093_585);
        std::io::Read::read_to_end(&mut limited, &mut bytes).unwrap();
        assert_eq!(bytes.len(), 2_093_584);
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "9d43819ebae00ec8f00ad8d4840507b37108ca0ee971c0903c7618163283bc3b"
        );
        let mut at = 0;
        let mut take = |n: usize| {
            let result = &bytes[at..at + n];
            at += n;
            result
        };
        assert_eq!(take(8), b"ZGCPV001");
        assert_eq!(u64::from_le_bytes(take(8).try_into().unwrap()), 32);
        let source = source();
        let mut compared = 0;
        for case in 0..32 {
            let [tokens, heads, kv_heads, width] = std::array::from_fn(|_| {
                usize::try_from(u64::from_le_bytes(take(8).try_into().unwrap())).unwrap()
            });
            assert!((1..=64).contains(&tokens));
            assert_eq!((heads, kv_heads, width), (8, 2, 256));
            let mut floats = |n: usize| {
                take(n * 4)
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let probabilities = floats(heads * tokens);
            let values = floats(tokens * kv_heads * width);
            let expected = floats(heads * width);
            let mut column = [0.0; 64];
            for head in 0..heads {
                let group = head / (heads / kv_heads);
                for lane in 0..width {
                    for (t, v) in column[..tokens].iter_mut().enumerate() {
                        *v = values[(t * kv_heads + group) * width + lane];
                    }
                    let actual = bf16_pv_f32_accumulator(
                        source,
                        &probabilities[head * tokens..(head + 1) * tokens],
                        &column[..tokens],
                        geometry(tokens, width),
                    )
                    .unwrap();
                    let actual = super::super::norm::round_bf16(actual).unwrap();
                    assert_eq!(
                        actual.to_bits(),
                        expected[head * width + lane].to_bits(),
                        "original case{case} head{head} lane{lane}"
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(at, bytes.len());
        assert_eq!(compared, 65_536);
        println!("ORIGINAL_TORCH_CPU_PV_PASS cases=32 words={compared} exact=true");
    }
}
