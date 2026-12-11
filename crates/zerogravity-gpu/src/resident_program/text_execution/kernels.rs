//! Runtime-row transports and source BF16 arithmetic. No state publication.
use crate::program_kernels::NONFINITE_VALUE;
use crate::program_kernels::private_members::{private_load, private_store};
use crate::source_activation::silu_bf16;
use crate::source_arithmetic::{
    add, bf16, finite, mul, mul_normal, mul_then_add_normal, neg, source_bf16,
};
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub(super) fn columns(
    input: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    input_offset: u32,
    output_offset: u32,
    #[comptime] width: usize,
    #[comptime] input_stride: usize,
    #[comptime] output_stride: usize,
) {
    let i = ABSOLUTE_POS;
    if i < rows as usize * width {
        let row = i / width;
        let column = i % width;
        let value = input[row * input_stride + input_offset as usize + column];
        output[row * output_stride + output_offset as usize + column] = value;
        if !source_bf16(value) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn residual(
    input: &[f32],
    prior: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    elements: u32,
) {
    let i = ABSOLUTE_POS;
    if i < elements as usize {
        let x = input[i];
        let y = prior[i];
        let z = bf16(add(x, y));
        output[i] = z;
        if !source_bf16(x) || !source_bf16(y) || !finite(z) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn multiply(
    input: &[f32],
    gate: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    elements: u32,
) {
    let i = ABSOLUTE_POS;
    if i < elements as usize {
        let x = input[i];
        let y = gate[i];
        let z = bf16(mul(x, y));
        output[i] = z;
        if !source_bf16(x) || !source_bf16(y) || !finite(z) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn silu_mul(
    input: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    table: &[f32],
    rows: u32,
    #[comptime] width: usize,
    #[comptime] lookup: bool,
) {
    let i = ABSOLUTE_POS;
    if i < rows as usize * width {
        let at = i / width * (width * 2usize) + i % width;
        let x = input[at];
        let y = input[at + width];
        let z = bf16(mul(bf16(silu_bf16(x, table, lookup)), y));
        output[i] = z;
        if !source_bf16(x) || !source_bf16(y) || !finite(z) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn convolution(
    packed: &[f32],
    previous: &[f32],
    weights: &[f32],
    activated: &mut [f32],
    gate: &mut [f32],
    proposed: &mut [f32],
    status: &[Atomic<u32>],
    table: &[f32],
    rows: u32,
    initialized: u32,
    #[comptime] channels: usize,
    #[comptime] gates: usize,
    #[comptime] lookup: bool,
) {
    let c = ABSOLUTE_POS;
    if c < channels {
        for t in 0..rows as usize {
            convolution_frame(
                packed,
                previous,
                weights,
                activated,
                gate,
                proposed,
                status,
                table,
                rows,
                initialized,
                channels,
                gates,
                lookup,
                c,
                t,
            );
        }
    }
}

pub(super) const CONV_TILE_ROWS: usize = 4;

/// A channel owns a short run of consecutive frames. Keep the four weights
/// and the three overlapping samples in registers; adjacent units span channels.
#[cube(launch_unchecked)]
pub(super) fn convolution_rows(
    packed: &[f32],
    previous: &[f32],
    weights: &[f32],
    activated: &mut [f32],
    gate: &mut [f32],
    proposed: &mut [f32],
    status: &[Atomic<u32>],
    table: &[f32],
    rows: u32,
    initialized: u32,
    #[comptime] channels: usize,
    #[comptime] gates: usize,
    #[comptime] lookup: bool,
) {
    let priors = Sequence::<Box<[f32]>>::new();
    let mut candidates = Sequence::<Box<[f32]>>::new();
    convolution_row_tile(
        packed,
        previous,
        &priors,
        weights,
        activated,
        gate,
        proposed,
        &mut candidates,
        status,
        table,
        rows,
        initialized,
        channels,
        gates,
        lookup,
        0usize,
        ABSOLUTE_POS,
    );
}

/// Same temporal tile within each member; only history reads and final
/// history stores select a private root. Packed activation rows never cross.
#[cube(launch_unchecked)]
pub(super) fn convolution_rows_members(
    packed: &[f32],
    previous: &[f32],
    more_priors: &Sequence<Box<[f32]>>,
    weights: &[f32],
    activated: &mut [f32],
    gate: &mut [f32],
    proposed: &mut [f32],
    more_candidates: &mut Sequence<Box<[f32]>>,
    status: &[Atomic<u32>],
    table: &[f32],
    rows: u32,
    initialized: u32,
    #[comptime] channels: usize,
    #[comptime] gates: usize,
    #[comptime] lookup: bool,
) {
    let member = usize::cast_from(CUBE_POS_Y);
    let at =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    let begin = member * rows as usize;
    let end = begin + rows as usize;
    let stride = channels + gates;
    convolution_row_tile(
        &packed[begin * stride..end * stride],
        previous,
        more_priors,
        weights,
        &mut activated[begin * channels..end * channels],
        &mut gate[begin * gates..end * gates],
        proposed,
        more_candidates,
        status,
        table,
        rows,
        initialized,
        channels,
        gates,
        lookup,
        member,
        at,
    );
}

#[cube]
fn convolution_row_tile(
    packed: &[f32],
    previous: &[f32],
    more_priors: &Sequence<Box<[f32]>>,
    weights: &[f32],
    activated: &mut [f32],
    gate: &mut [f32],
    proposed: &mut [f32],
    more_candidates: &mut Sequence<Box<[f32]>>,
    status: &[Atomic<u32>],
    table: &[f32],
    rows: u32,
    initialized: u32,
    #[comptime] channels: usize,
    #[comptime] gates: usize,
    #[comptime] lookup: bool,
    member: usize,
    at: usize,
) {
    let c = at % channels;
    let first = (at / channels) * CONV_TILE_ROWS;
    let rows = rows as usize;
    if first < rows {
        let stride = channels + gates;
        let h = c * 4usize;
        let w0 = weights[h];
        let w1 = weights[h + 1usize];
        let w2 = weights[h + 2usize];
        let w3 = weights[h + 3usize];
        if !source_bf16(w0) || !source_bf16(w1) || !source_bf16(w2) || !source_bf16(w3) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        if first == 0usize {
            for j in 0..4usize {
                let x = private_load(previous, more_priors, member, h + j);
                if !source_bf16(x) || (initialized == 0u32 && u32::reinterpret(x) != 0u32) {
                    status[0].fetch_or(NONFINITE_VALUE);
                }
            }
        }
        // On later tiles these leading samples were certified at their input row.
        let mut a = if first == 0usize {
            private_load(previous, more_priors, member, h + 1usize)
        } else {
            packed[(first - 3usize) * stride + c]
        };
        let mut b = if first == 0usize {
            private_load(previous, more_priors, member, h + 2usize)
        } else {
            packed[(first - 2usize) * stride + c]
        };
        let mut d = if first == 0usize {
            private_load(previous, more_priors, member, h + 3usize)
        } else {
            packed[(first - 1usize) * stride + c]
        };
        for t in first..usize::min(first + CONV_TILE_ROWS, rows) {
            let x = packed[t * stride + c];
            let p = mul_normal(a, w0);
            let p = mul_then_add_normal(b, w1, p);
            let p = mul_then_add_normal(d, w2, p);
            let raw = bf16(mul_then_add_normal(x, w3, p));
            let y = bf16(silu_bf16(raw, table, lookup));
            activated[t * channels + c] = y;
            if !source_bf16(x) || !finite(y) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
            if c < gates {
                let z = packed[t * stride + channels + c];
                gate[t * gates + c] = z;
                if !source_bf16(z) {
                    status[0].fetch_or(NONFINITE_VALUE);
                }
            }
            if t + 1usize == rows {
                private_store(proposed, more_candidates, member, h, a);
                private_store(proposed, more_candidates, member, h + 1usize, b);
                private_store(proposed, more_candidates, member, h + 2usize, d);
                private_store(proposed, more_candidates, member, h + 3usize, x);
            }
            a = b;
            b = d;
            d = x;
        }
    }
}

#[cube]
fn convolution_frame(
    packed: &[f32],
    previous: &[f32],
    weights: &[f32],
    activated: &mut [f32],
    gate: &mut [f32],
    proposed: &mut [f32],
    status: &[Atomic<u32>],
    table: &[f32],
    rows: u32,
    initialized: u32,
    #[comptime] channels: usize,
    #[comptime] gates: usize,
    #[comptime] lookup: bool,
    c: usize,
    t: usize,
) {
    let stride = channels + gates;
    if t == 0usize {
        // Includes the oldest prior word, even though it is no longer a tap.
        for j in 0..4usize {
            let x = previous[c * 4usize + j];
            if !source_bf16(x) || (initialized == 0u32 && u32::reinterpret(x) != 0u32) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
    }
    let mut values = Array::<f32>::new(4usize);
    for j in 0..4usize {
        let combined = t + j + 1usize;
        let x = if combined < 4usize {
            previous[c * 4usize + combined]
        } else {
            packed[(combined - 4usize) * stride + c]
        };
        let w = weights[c * 4usize + j];
        values[j] = mul(x, w);
        if !source_bf16(x) || !source_bf16(w) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        // The final frame's four unweighted taps are the complete next history.
        if t + 1usize == rows as usize {
            proposed[c * 4usize + j] = x;
        }
    }
    let raw = bf16(add(
        add(add(values[0usize], values[1usize]), values[2usize]),
        values[3usize],
    ));
    let y = bf16(silu_bf16(raw, table, lookup));
    activated[t * channels + c] = y;
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    if c < gates {
        let z = packed[t * stride + channels + c];
        gate[t * gates + c] = z;
        if !source_bf16(z) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

/// Independent cached-decode rows sharing one Conv4 launch. The bounded ABI
/// keeps every session's state in its original buffer; inactive bindings are
/// unreachable and may alias row zero.
#[cube(launch_unchecked)]
pub(super) fn convolution_cohort(
    packed: &[f32],
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    p3: &[f32],
    p4: &[f32],
    p5: &[f32],
    p6: &[f32],
    p7: &[f32],
    weights: &[f32],
    activated: &mut [f32],
    gate: &mut [f32],
    n0: &mut [f32],
    n1: &mut [f32],
    n2: &mut [f32],
    n3: &mut [f32],
    n4: &mut [f32],
    n5: &mut [f32],
    n6: &mut [f32],
    n7: &mut [f32],
    status: &[Atomic<u32>],
    table: &[f32],
    initialized: u32,
    #[comptime] rows: usize,
    #[comptime] channels: usize,
    #[comptime] gates: usize,
    #[comptime] lookup: bool,
) {
    let at = ABSOLUTE_POS;
    if at < rows * channels {
        let row = at / channels;
        let c = at % channels;
        let stride = channels + gates;
        let base = c * 4usize;
        for j in 0..4usize {
            let mut x = p0[base + j];
            if row == 1usize {
                x = p1[base + j];
            } else if row == 2usize {
                x = p2[base + j];
            } else if row == 3usize {
                x = p3[base + j];
            } else if row == 4usize {
                x = p4[base + j];
            } else if row == 5usize {
                x = p5[base + j];
            } else if row == 6usize {
                x = p6[base + j];
            } else if row == 7usize {
                x = p7[base + j];
            }
            if !source_bf16(x) || (initialized == 0u32 && u32::reinterpret(x) != 0u32) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        let mut values = Array::<f32>::new(4usize);
        for j in 0..4usize {
            let combined = j + 1usize;
            let mut x = if combined < 4usize {
                p0[base + combined]
            } else {
                packed[row * stride + c]
            };
            if combined < 4usize {
                if row == 1usize {
                    x = p1[base + combined];
                } else if row == 2usize {
                    x = p2[base + combined];
                } else if row == 3usize {
                    x = p3[base + combined];
                } else if row == 4usize {
                    x = p4[base + combined];
                } else if row == 5usize {
                    x = p5[base + combined];
                } else if row == 6usize {
                    x = p6[base + combined];
                } else if row == 7usize {
                    x = p7[base + combined];
                }
            }
            let w = weights[c * 4usize + j];
            values[j] = mul(x, w);
            if !source_bf16(x) || !source_bf16(w) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        let raw = bf16(add(
            add(add(values[0usize], values[1usize]), values[2usize]),
            values[3usize],
        ));
        let y = bf16(silu_bf16(raw, table, lookup));
        activated[row * channels + c] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        if c < gates {
            let z = packed[row * stride + channels + c];
            gate[row * gates + c] = z;
            if !source_bf16(z) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        for j in 0..4usize {
            let combined = j + 1usize;
            let mut x = if combined < 4usize {
                p0[base + combined]
            } else {
                packed[row * stride + c]
            };
            if combined < 4usize {
                if row == 1usize {
                    x = p1[base + combined];
                } else if row == 2usize {
                    x = p2[base + combined];
                } else if row == 3usize {
                    x = p3[base + combined];
                } else if row == 4usize {
                    x = p4[base + combined];
                } else if row == 5usize {
                    x = p5[base + combined];
                } else if row == 6usize {
                    x = p6[base + combined];
                } else if row == 7usize {
                    x = p7[base + combined];
                }
            }
            if row == 0usize {
                n0[base + j] = x;
            } else if row == 1usize {
                n1[base + j] = x;
            } else if row == 2usize {
                n2[base + j] = x;
            } else if row == 3usize {
                n3[base + j] = x;
            } else if row == 4usize {
                n4[base + j] = x;
            } else if row == 5usize {
                n5[base + j] = x;
            } else if row == 6usize {
                n6[base + j] = x;
            } else if row == 7usize {
                n7[base + j] = x;
            }
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn repeat_qkv(
    activated: &[f32],
    query: &mut [f32],
    key: &mut [f32],
    value: &mut [f32],
    rows: u32,
    #[comptime] kh: usize,
    #[comptime] vh: usize,
) {
    let i = ABSOLUTE_POS;
    if i < rows as usize * vh * 128usize {
        let t = i / (vh * 128usize);
        let h = (i / 128usize) % vh;
        let c = i % 128usize;
        let base = t * (kh * 2usize + vh) * 128usize;
        let group = h / (vh / kh);
        query[i] = activated[base + group * 128usize + c];
        key[i] = activated[base + (kh + group) * 128usize + c];
        value[i] = activated[base + kh * 256usize + h * 128usize + c];
    }
}

/// Cached-decode coefficients with the immutable per-head exp evaluated in
/// the same source arithmetic, avoiding a separate tiny-vector launch/scratch.
#[cube(launch_unchecked)]
pub(super) fn coefficients_decode(
    packed: &[f32],
    bias: &[f32],
    a_log: &[f32],
    normal: &[u32],
    beta_input: &mut [f32],
    log_decay: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let i = ABSOLUTE_POS;
    if i < rows as usize * heads {
        let h = i % heads;
        let at = i / heads * heads * 2usize + h;
        let b = packed[at];
        let a = packed[at + heads];
        beta_input[i] = b;
        log_decay[i] = decode_log_decay(a, b, bias[h], a_log[h], normal, status, false);
    }
}

#[cube]
fn decode_log_decay(
    a: f32,
    b: f32,
    bias: f32,
    x: f32,
    normal: &[u32],
    status: &[Atomic<u32>],
    #[comptime] ieee: bool,
) -> f32 {
    // source_standalone_exp::normal_vector: |x| <= 87 (both zeros), else +0 and refusal.
    let mut a_exp = 0.0f32;
    if (u32::reinterpret(x) & 0x7fffffffu32) <= 0x42ae0000u32 {
        a_exp = crate::source_standalone_exp::mkl_ha_normal(x, normal);
    } else {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    let d = coefficient_log_decay(a, bias, a_exp, ieee);
    if !source_bf16(a) || !source_bf16(b) || !finite(bias) || !finite(d) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    d
}

/// One grid-Y per private decode call. Materialize the original FP32 log and
/// F64 shift before the sigmoid tail (the large-shift FMA must round in storage).
#[cube(launch_unchecked)]
pub(super) fn cached_log_shift(
    packed: &[f32],
    bias: &[f32],
    a_log: &[f32],
    normal: &[u32],
    tables: &[f64],
    log_decay: &mut [f32],
    shifted: &mut [f64],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    let h =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    if h < heads {
        let row = usize::cast_from(CUBE_POS_Y);
        let i = row * heads + h;
        let at = row * (2usize * heads) + h;
        let b = packed[at];
        log_decay[i] = decode_log_decay(
            packed[at + heads],
            b,
            bias[h],
            a_log[h],
            normal,
            status,
            true,
        );
        shifted[i] = crate::source_transcendentals::exp_shift(neg(b), tables);
    }
}

#[cube(launch_unchecked)]
pub(super) fn cached_beta_decay(
    packed: &[f32],
    log_decay: &[f32],
    shifted: &[f64],
    normal: &[u32],
    tables: &[f64],
    beta: &mut [f32],
    decay: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    // call reads row*heads+h. Offset its input by the intervening packed A
    // blocks, not its outputs/shift or its row-local vector/scalar boundary.
    let skip = usize::cast_from(CUBE_POS_Y) * heads;
    crate::source_sigmoid::call(
        &packed[skip..skip * 2usize + heads],
        tables,
        shifted,
        beta,
        status,
        heads as u32,
    );
    crate::source_standalone_exp::normal_vector(log_decay, normal, decay, status, heads);
}

// Same source coefficient schedule for prepared and cached decay.
#[cube]
fn coefficient_log_decay(a: f32, bias: f32, a_exp: f32, #[comptime] ieee: bool) -> f32 {
    if comptime!(ieee) && finite(a) && finite(bias) && finite(a_exp) {
        use crate::source_arithmetic::{add_ieee, mul_ieee};
        mul_ieee(
            neg(a_exp),
            crate::source_sleef::softplus_with_mode(add_ieee(a, bias), true),
        )
    } else {
        mul(neg(a_exp), crate::source_sleef::softplus(add(a, bias)))
    }
}

#[cube(launch_unchecked)]
pub(super) fn coefficients(
    packed: &[f32],
    bias: &[f32],
    a_exp: &[f32],
    beta_input: &mut [f32],
    log_decay: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
    #[comptime] ieee: bool,
) {
    let i = ABSOLUTE_POS;
    if i < rows as usize * heads {
        let h = i % heads;
        let at = i / heads * heads * 2usize + h;
        let b = packed[at];
        let a = packed[at + heads];
        let d = coefficient_log_decay(a, bias[h], a_exp[h], ieee);
        beta_input[i] = b;
        log_decay[i] = d;
        if !source_bf16(a) || !source_bf16(b) || !finite(bias[h]) || !finite(d) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn split_attention(
    packed: &[f32],
    query: &mut [f32],
    key: &mut [f32],
    gate: &mut [f32],
    rows: u32,
    #[comptime] qh: usize,
    #[comptime] kh: usize,
) {
    let i = ABSOLUTE_POS;
    if i < rows as usize * qh * 256usize {
        let t = i / (qh * 256usize);
        let h = (i / 256usize) % qh;
        let c = i % 256usize;
        let base = t * (qh * 2usize + kh * 2usize) * 256usize;
        query[i] = packed[base + h * 512usize + c];
        gate[i] = packed[base + h * 512usize + 256usize + c];
        if h < kh {
            key[t * kh * 256usize + h * 256usize + c] =
                packed[base + qh * 512usize + h * 256usize + c];
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn append_kv(
    prior_key: &[f32],
    prior_value: &[f32],
    key: &[f32],
    packed: &[f32],
    next_key: &mut [f32],
    next_value: &mut [f32],
    status: &[Atomic<u32>],
    base: u32,
    rows: u32,
    value_offset: u32,
    #[comptime] width: usize,
    #[comptime] packed_stride: usize,
    #[comptime] capacity: usize,
    #[comptime] compact: bool,
) {
    crate::source_attention::rows::append_row(
        prior_key,
        prior_value,
        key,
        packed,
        next_key,
        next_value,
        status,
        ABSOLUTE_POS,
        base as usize,
        rows as usize,
        value_offset as usize,
        width,
        packed_stride,
        capacity,
        compact,
    );
}
