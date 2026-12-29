//! Compare a single physical batched GGUF projection against independent
//! single-input launches and the CPU ReferenceV1 dot. No model routing.
use super::{Gemv, batch_projection::BatchStorage};
use crate::host_descriptor::{StaticSource, WordInputs};
use crate::source_accumulation::{self, SourceAccumulation};
use cubecl::{client::Client, prelude::*, server::Handle};
use zerogravity_artifacts::codecs::f32_to_f16_rne;
use zerogravity_core::accelerator::{MatVecRegion, SourceIdentity};
use zerogravity_core::encoding::{
    QuantScheme::{self, *},
    StoredTensorEncoding::{self, Quantized},
};
use zerogravity_core::{Error, Result};
use zerogravity_cpu::source::source_reference_projection;

const ROWS: usize = 64;

pub(crate) fn packed_source(scheme: QuantScheme, columns: usize) -> Result<Vec<u8>> {
    let (width, stride) = Quantized(scheme).block();
    let blocks = columns / width as usize;
    let mut source = Vec::with_capacity(ROWS * blocks * stride as usize);
    for row in 0..ROWS {
        for block in 0..blocks {
            let half = |n| f32_to_f16_rne(n).to_le_bytes();
            match scheme {
                Q4_0 => {
                    source.extend(half(0.5 + ((row + block) % 7) as f32 * 0.125));
                    source.extend((0..16).map(|i| (row * 17 + block * 19 + i * 37) as u8));
                }
                Q4_1 => {
                    source.extend(half(0.5 + ((row + block) % 5) as f32 * 0.125));
                    source.extend(half(-0.375 + ((row + block) % 3) as f32 * 0.125));
                    source.extend((0..16).map(|i| (row * 17 + block * 11 + i * 37) as u8));
                }
                Q8_0 => {
                    source.extend(half(0.5 + (row % 7) as f32 * 0.0625 + block as f32 * 0.125));
                    source.extend(
                        (0..32)
                            .map(|i| (((i * 37 + row * 11 + block * 7) % 255) as i32 - 127) as u8),
                    );
                }
                Q6K => {
                    source.extend((0..192).map(|i| (row * 17 + block * 19 + i * 71) as u8));
                    source.extend((0..16).map(|i| (((row + block + i) % 11) as i32 - 5) as u8));
                    source.extend(half(0.5 + (row % 5) as f32 * 0.125));
                }
                Q2K | Iq2Xxs => {
                    let start = source.len();
                    source.extend(
                        (0..stride as usize)
                            .map(|i| (row * 197 + block * 19 + i * 71 + i / 7) as u8),
                    );
                    let d = start + if scheme == Q2K { 80 } else { 0 };
                    source[d..][..2].copy_from_slice(&half(0.25 + (row % 5) as f32 * 0.125));
                    if scheme == Q2K {
                        source[d + 2..][..2].copy_from_slice(&half(0.375));
                    }
                }
                Q4K | Q5K => {
                    // Vary all six factor bits, high planes and minimum lanes.
                    source.extend((0x3300u16 + (row * blocks + block) as u16).to_le_bytes());
                    source.extend((0x3000u16 + (block * ROWS + row) as u16).to_le_bytes());
                    source.extend(
                        (4..stride as usize)
                            .map(|i| (row * 197 + block * 19 + i * 71 + i / 7) as u8),
                    );
                }
                _ => return Err(Error::Unsupported("batch fixture codec".into())),
            }
        }
    }
    Ok(source)
}

pub(super) fn input(cols: usize, request: usize) -> Vec<f32> {
    (0..cols)
        .map(|i| (((i * 47 + request * 13 + 19) % 107) as f32 - 53.0) / 31.0)
        .collect()
}

fn project(
    client: &Client,
    source: &StaticSource,
    matrix: &Handle,
    batch: usize,
    inputs: &WordInputs,
) -> Result<Vec<f32>> {
    let words = source.rows * batch;
    BatchStorage {
        packed_bytes: source.gpu_bytes,
        scale_words: inputs.scales.len(),
        offset_words: inputs.offsets.len(),
        code_words: inputs.codes.len(),
        output_words: words,
    }
    .validate(source.kind, source.rows, source.cols, batch)?;
    let scales = client.create_from_slice(f32::as_bytes(&inputs.scales));
    let offsets = (!inputs.offsets.is_empty())
        .then(|| client.create_from_slice(f32::as_bytes(&inputs.offsets)));
    let codes = client.create_from_slice(i32::as_bytes(&inputs.codes));
    let output = client.empty(words * 4);
    // SAFETY: the validated descriptor owns the original matrix layout;
    // batch extents above and the caller's arithmetic checks cover this dot.
    unsafe {
        Gemv {
            weights: BufferArg::from_raw_parts(matrix.clone(), source.gpu_bytes),
            scales: BufferArg::from_raw_parts(scales, inputs.scales.len()),
            offsets: offsets.map(|h| BufferArg::from_raw_parts(h, inputs.offsets.len())),
            codes: BufferArg::from_raw_parts(codes, inputs.codes.len()),
            output: BufferArg::from_raw_parts(output.clone(), words),
            blocks: source.blocks,
            rows: source.rows,
        }
        .launch(client, source.kind, batch, SourceAccumulation::WideF64)?;
    }
    let raw = client
        .read_one(output)
        .map_err(|e| Error::State(format!("B{batch} source projection readback: {e}")))?;
    if raw.len() != words * 4 {
        return Err(Error::State("source batch output incomplete".into()));
    }
    Ok(f32::from_bytes(&raw).to_vec())
}

pub fn qualify(device: cubecl::Device) -> Result<()> {
    let client = device.client();
    source_accumulation::ensure_capability(&client, SourceAccumulation::WideF64)?;
    for (scheme, cols) in [
        (Q8_0, 64),
        (Q4_1, 64),
        (Q6K, 256),
        (Q4_0, 64),
        (Q4K, 768),
        (Q5K, 768),
    ] {
        if matches!(scheme, Q4K | Q5K) {
            crate::source_arithmetic::ensure_integer_capability(&client)?;
        }
        let packed = packed_source(scheme, cols)?;
        let kind = Quantized(scheme);
        let region = MatVecRegion {
            source_identity: SourceIdentity::for_new_allocation()?,
            tensor_name: "batch.projection",
            kind,
            columns: cols,
            rows: ROWS,
            packed_weights: &packed,
            activation: &input(cols, 0),
        };
        let (source, bytes) = StaticSource::from_region(region)?;
        let matrix = client.create_from_slice(&bytes);
        let mut inputs = WordInputs::default();
        let mut reference = Vec::new();
        for batch in [2usize, 4, 8] {
            for request in reference.len() / ROWS..batch {
                let x = input(cols, request);
                let row = source.word_inputs(&x)?;
                let expected = source_reference_projection(MatVecRegion {
                    activation: &x,
                    ..region
                })?;
                let actual = project(&client, &source, &matrix, 1, &row)?;
                compare(kind, 1, request, &actual, &expected)?;
                inputs.scales.extend(row.scales);
                inputs.offsets.extend(row.offsets);
                inputs.codes.extend(row.codes);
                reference.extend(actual);
            }
            let actual = project(&client, &source, &matrix, batch, &inputs)?;
            compare(kind, batch, 0, &actual, &reference)?;
            if scheme == Q8_0 {
                println!(
                    "P12_Q8_BATCH_GPU_PASS B={batch} source_codec=Q8_0 rows={ROWS} cols={cols} exact_f32_bits={} physical_fused_projection_launches=1 cpu_inference_fallback=0",
                    actual.len()
                );
            } else {
                println!(
                    "P12_MIXED_BATCH_GPU_PASS B={batch} codec={kind:?} outputs={} exact_f32_bits=1 fused_projection_launches=1",
                    actual.len()
                );
            }
        }
    }
    Ok(())
}

fn compare(
    kind: StoredTensorEncoding,
    batch: usize,
    first_request: usize,
    actual: &[f32],
    expected: &[f32],
) -> Result<()> {
    if actual.len() != ROWS * batch || actual.len() != expected.len() {
        return Err(Error::State("source projection comparison extent".into()));
    }
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if !a.is_finite() || a.to_bits() != b.to_bits() {
            return Err(Error::State(format!(
                "{kind:?} B{batch} request {} row {}: {:08x}!={:08x}",
                first_request + i / ROWS,
                i % ROWS,
                a.to_bits(),
                b.to_bits()
            )));
        }
    }
    Ok(())
}
