//! Packed Q4_K/Q5_K × signed Q8_K. One work item owns a complete row.
use super::common::{eight_lane_reduce, matrix_row};
use crate::source_arithmetic::fused;
use cubecl::prelude::*;

#[cube]
pub(crate) fn factors(packed: &[u8], base: usize, group: usize) -> (i32, i32) {
    // Upper two bits of groups 0..4 complete the nibbles for 4..8.
    let at = base + group % 4;
    let s = packed[at + 4] as u32;
    let m = packed[at + 8] as u32;
    let mut scale = s & 63u32;
    let mut minimum = m & 63u32;
    if group >= 4usize {
        let tail = packed[at + 12] as u32;
        scale = (tail & 15u32) | ((s >> 2u32) & 48u32);
        minimum = (tail >> 4u32) | ((m >> 2u32) & 48u32);
    }
    (scale as i32, minimum as i32)
}

/// One low/high nibble pair, plus the original Q5_K high-bit plane.
#[cube]
pub(crate) fn codes(
    packed: &[u8],
    base: usize,
    pair: usize,
    i: usize,
    #[comptime] high_plane: bool,
) -> (i32, i32) {
    let low = base + if high_plane { 48usize } else { 16usize };
    let byte = packed[low + pair * 32 + i] as u32;
    let mut w0 = byte & 15u32;
    let mut w1 = byte >> 4u32;
    if high_plane {
        let high = (packed[base + 16 + i] as u32) >> ((pair * 2) as u32);
        w0 |= (high & 1u32) << 4u32;
        w1 |= (high & 2u32) << 3u32;
    }
    (w0 as i32, w1 as i32)
}

#[cube(launch_unchecked)]
pub(crate) fn affine_k_q8_k_gemv(
    packed: &[u8],
    scales: &[f32],
    offsets: &[f32],
    q8: &[i32],
    output: &mut [f32],
    #[comptime] blocks: usize,
    #[comptime] rows: usize,
    #[comptime] batch: usize,
    #[comptime] high_plane: bool,
) {
    let index = ABSOLUTE_POS;
    if index < rows * batch {
        let (request, row) = matrix_row(index, rows, batch);
        let mut lanes = Array::<f32>::new(8usize);
        let mut minima = Array::<f32>::new(4usize);
        for i in 0..8usize {
            lanes[i] = 0.0;
        }
        for i in 0..4usize {
            minima[i] = 0.0;
        }
        for block in 0..blocks {
            let bid = index * blocks + block;
            let base = (row * blocks + block) * if high_plane { 176usize } else { 144usize };
            let mut products = Array::<i32>::new(8usize);
            for i in 0..8usize {
                products[i] = 0;
            }
            let mut correction = 0i32;
            for pair in 0..4usize {
                let (s0, m0) = factors(packed, base, pair * 2);
                let (s1, m1) = factors(packed, base, pair * 2 + 1);
                let mut sum0 = 0i32;
                let mut sum1 = 0i32;
                for i in 0..32usize {
                    let (w0, w1) = codes(packed, base, pair, i, high_plane);
                    let at = (request * blocks + block) * 256 + pair * 64 + i;
                    let a0 = q8[at];
                    let a1 = q8[at + 32];
                    sum0 += a0;
                    sum1 += a1;
                    products[i / 4] += s0 * w0 * a0 + s1 * w1 * a1;
                }
                // Each 32-code sum equals two exact Q8_K subblock sums.
                let offset = m0 * sum0 + m1 * sum1;
                if high_plane {
                    correction += offset;
                } else {
                    minima[pair] = fused(offsets[bid], f32::cast_from(offset), minima[pair]);
                }
            }
            // Q5_K combines integer corrections before FMA; Q4_K keeps four lanes.
            if high_plane {
                minima[0] = fused(offsets[bid], f32::cast_from(correction), minima[0]);
            }
            for lane in 0..8usize {
                lanes[lane] = fused(scales[bid], f32::cast_from(products[lane]), lanes[lane]);
            }
        }
        let minimum = (minima[0] + minima[2]) + (minima[1] + minima[3]);
        output[index] = eight_lane_reduce(&lanes) + minimum;
    }
}

#[cfg(all(test, feature = "qualification"))]
mod tests {
    use super::{codes, factors, matrix_row};
    use crate::host_descriptor::{StaticSource, WordInputs};
    use crate::quantization::batch_qualification::{input, packed_source};
    use zerogravity_core::Result;
    use zerogravity_core::accelerator::{MatVecRegion, SourceIdentity};
    use zerogravity_core::encoding::{
        QuantScheme::{Q4K, Q5K},
        StoredTensorEncoding::Quantized,
    };
    use zerogravity_cpu::source::{CpuWeights, source_reference_projection};

    // Run the shader's row mapping, factors and code extraction on the host.
    // Native mul_add models the fused operation, not a device execution.
    fn compare(region: MatVecRegion<'_>, batch: usize) -> Result<()> {
        let (source, packed) = StaticSource::from_region(region)?;
        let mut inputs = WordInputs::default();
        let mut expected = Vec::new();
        for request in 0..batch {
            let x = input(region.columns, request);
            let row = source.word_inputs(&x)?;
            assert!(source.dynamic(&x).is_err(), "no portable provider grant");
            inputs.scales.extend(row.scales);
            inputs.offsets.extend(row.offsets);
            inputs.codes.extend(row.codes);
            expected.extend(source_reference_projection(MatVecRegion {
                activation: &x,
                ..region
            })?);
        }
        let high = region.kind == Quantized(Q5K);
        let stride = region.kind.block().1 as usize;
        for (index, want) in expected.into_iter().enumerate() {
            let (request, row) = matrix_row(index, source.rows, batch);
            let mut dot = [0f32; 8];
            let mut mins = [0f32; 4];
            for b in 0..source.blocks {
                let bid = index * source.blocks + b;
                let base = (row * source.blocks + b) * stride;
                let mut products = [0i32; 8];
                let mut terms = [0i32; 4];
                for (pair, term) in terms.iter_mut().enumerate() {
                    let (s0, m0) = factors(&packed, base, pair * 2);
                    let (s1, m1) = factors(&packed, base, pair * 2 + 1);
                    for i in 0..32 {
                        let (w0, w1) = codes(&packed, base, pair, i, high);
                        let at = (request * source.blocks + b) * 256 + pair * 64 + i;
                        let (a, z) = (inputs.codes[at], inputs.codes[at + 32]);
                        products[i / 4] += s0 * w0 * a + s1 * w1 * z;
                        *term += m0 * a + m1 * z;
                    }
                }
                for (lane, p) in dot.iter_mut().zip(products) {
                    *lane = inputs.scales[bid].mul_add(p as f32, *lane);
                }
                if high {
                    mins[0] =
                        inputs.offsets[bid].mul_add(terms.iter().sum::<i32>() as f32, mins[0]);
                } else {
                    for (lane, term) in mins.iter_mut().zip(terms) {
                        *lane = inputs.offsets[bid].mul_add(term as f32, *lane);
                    }
                }
            }
            let sum =
                ((dot[0] + dot[4]) + (dot[2] + dot[6])) + ((dot[1] + dot[5]) + (dot[3] + dot[7]));
            let got = sum + ((mins[0] + mins[2]) + (mins[1] + mins[3]));
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{} request {request} row {row}",
                region.tensor_name
            );
        }
        Ok(())
    }

    #[test]
    fn shared_weights_keep_signed_inputs_and_minimum_lanes_private() -> Result<()> {
        for scheme in [Q4K, Q5K] {
            let packed = packed_source(scheme, 768)?;
            let region = MatVecRegion {
                source_identity: SourceIdentity::for_new_allocation()?,
                tensor_name: "affine",
                kind: Quantized(scheme),
                columns: 768,
                rows: 19,
                packed_weights: &packed[..19 * 3 * Quantized(scheme).block().1 as usize],
                activation: &input(768, 0),
            };
            compare(region, 1)?;
            compare(region, 8)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "ZEROGRAVITY_TEST_GGUF with trained Q4_K and Q5_K matrices, host only"]
    fn trained_affine_rows_match_source_reference() -> Result<()> {
        let path = std::env::var_os("ZEROGRAVITY_TEST_GGUF").unwrap();
        let model = CpuWeights::open(std::path::Path::new(&path))?;
        let mut matrices = [0; 2];
        let mut outputs = 0;
        for name in model.tensor_names() {
            let tensor = model.tensor(name)?;
            if !matches!(tensor.kind, Quantized(Q4K | Q5K)) || tensor.shape.len() != 2 {
                continue;
            }
            let columns = tensor.shape[0] as usize;
            let rows = tensor.shape[1] as usize;
            compare(
                MatVecRegion {
                    source_identity: model.source_identity(),
                    tensor_name: name,
                    kind: tensor.kind,
                    columns,
                    rows,
                    packed_weights: model.tensor_bytes(name)?,
                    activation: &input(columns, 0),
                },
                2,
            )?;
            matrices[usize::from(tensor.kind == Quantized(Q5K))] += 1;
            outputs += 2 * rows;
        }
        assert!(matrices.iter().all(|&count| count > 0));
        println!(
            "Host affine reference: Q4_K={} Q5_K={} outputs={outputs}",
            matrices[0], matrices[1]
        );
        Ok(())
    }
}
