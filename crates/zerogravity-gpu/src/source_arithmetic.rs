//! Explicit source FP32 operations; no provider exp/rsqrt/fast-math policy.
use crate::source_float::{correct_quotient, round_source, widen_source};
use cubecl::prelude::*;

pub(crate) fn ensure_integer_capability(
    client: &cubecl::client::Client,
) -> zerogravity_core::Result<()> {
    for t in [
        cubecl::ir::ElemType::UInt(cubecl::ir::UIntKind::U64),
        cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I64),
    ] {
        if !client.properties().features.supports_type(t) {
            return Err(zerogravity_core::Error::Unsupported(
                "source arithmetic requires shader Int64/UInt64".into(),
            ));
        }
    }
    Ok(())
}

#[cube]
pub(crate) fn neg(x: f32) -> f32 {
    f32::reinterpret(u32::reinterpret(x) ^ 0x80000000u32)
}
#[cube]
pub(crate) fn add(a: f32, b: f32) -> f32 {
    round_source(
        widen_source(a) + widen_source(b),
        u32::reinterpret(a) & u32::reinterpret(b) & 0x80000000u32,
    )
}
#[cube]
pub(crate) fn sub(a: f32, b: f32) -> f32 {
    add(a, neg(b))
}
#[cube]
pub(crate) fn mul(a: f32, b: f32) -> f32 {
    round_source(
        widen_source(a) * widen_source(b),
        (u32::reinterpret(a) ^ u32::reinterpret(b)) & 0x80000000u32,
    )
}
/// IEEE/RNE physical mode only. A fused add with multiplier one retains
/// every source add rounding boundary; a matching signed-zero addend
/// preserves the multiply's IEEE zero sign.
#[cube]
pub(crate) fn add_ieee(a: f32, b: f32) -> f32 {
    fma(a, 1.0f32, b)
}

#[cube]
pub(crate) fn mul_ieee(a: f32, b: f32) -> f32 {
    let sign = (u32::reinterpret(a) ^ u32::reinterpret(b)) & 0x80000000u32;
    fma(a, b, f32::reinterpret(sign))
}

#[cube]
pub(crate) fn div(a: f32, b: f32) -> f32 {
    let sign = (u32::reinterpret(a) ^ u32::reinterpret(b)) & 0x80000000u32;
    let candidate = round_source(widen_source(a) / widen_source(b), sign);
    correct_quotient(a, b, candidate)
}
#[cube]
fn normal(x: f32) -> bool {
    let exponent = u32::reinterpret(x) & 0x7f800000u32;
    // Eager booleans on bit classifications only. CubeCL can combine these
    // masks before branching instead of nesting the wave's execution masks.
    (exponent != 0u32) & (exponent != 0x7f800000u32)
}
#[cube]
fn normal_or_zero(x: f32) -> bool {
    normal(x) | ((u32::reinterpret(x) & 0x7fffffffu32) == 0u32)
}
/// A normal product of normal operands needs no denormal emulation. In
/// particular, don't use the FMA's +0 addend to determine a zero product's sign.
#[allow(dead_code)]
#[cube]
pub(crate) fn mul_normal(a: f32, b: f32) -> f32 {
    let product = fma(a, b, 0.0f32);
    if normal(a) & normal(b) & normal(product) {
        product
    } else {
        mul(a, b)
    }
}
#[cube]
pub(crate) fn add_normal(a: f32, b: f32) -> f32 {
    // Normal operands/results are independent of device denormal modes.
    // Explicit FMA keeps source nearest-even addition; zero/tiny results fall back.
    let result = fma(a, 1.0f32, b);
    if normal_or_zero(a) & normal_or_zero(b) & normal(result) {
        result
    } else {
        add(a, b)
    }
}
/// Separately rounded FP32 multiply, then add. Normal operands and normal
/// intermediates/results are independent of device denormal modes. An exact
/// zero product preserves the stored addend (including subnormals) and IEEE
/// zero sign. All other cases retain the original widened arithmetic.
#[allow(dead_code)]
#[cube]
pub(crate) fn mul_then_add_normal(a: f32, b: f32, c: f32) -> f32 {
    let ab = u32::reinterpret(a);
    let bb = u32::reinterpret(b);
    let cb = u32::reinterpret(c);
    let product = fma(a, b, 0.0f32);
    let result = fma(product, 1.0f32, c);
    if normal(a) & normal(b) & normal_or_zero(c) & normal(product) & normal(result) {
        result
    } else if ((ab & 0x7fffffffu32) == 0u32 && finite(b)
        || (bb & 0x7fffffffu32) == 0u32 && finite(a))
        && finite(c)
    {
        if (cb & 0x7fffffffu32) == 0u32 {
            f32::reinterpret(cb & (ab ^ bb) & 0x80000000u32)
        } else {
            c
        }
    } else {
        add(c, mul(a, b))
    }
}

#[cube]
pub(crate) fn mul_bf16(a: f32, b: f32) -> f32 {
    let result = fma(a, b, 0.0f32);
    if source_bf16(a) && source_bf16(b) && normal(a) && normal(b) && normal(result) {
        result
    } else {
        mul(a, b)
    }
}
#[cube]
pub(crate) fn fused_bf16(a: f32, b: f32, c: f32) -> f32 {
    // BF16 normal products are exact FP32. No FP64 conversion on this path.
    // Reject denormal inputs, intermediates and results, including flushed zeros.
    let product = fma(a, b, 0.0f32);
    let result = fma(a, b, c);
    if source_bf16(a)
        && source_bf16(b)
        && normal(a)
        && normal(b)
        && normal_or_zero(c)
        && normal(product)
        && normal(result)
    {
        result
    } else {
        fused(a, b, c)
    }
}
#[cube]
pub(crate) fn fused(a: f32, b: f32, c: f32) -> f32 {
    // Integer significands retain a fused product's exact48 bits and the
    // addend, with a jammed low bit only when cancellation cannot expose it.
    // Unlike an inline FP64 FastTwoSum, this needs no optimizer-sensitive
    // residual store and cannot double-round a source FP32 midpoint.
    let ab = u32::reinterpret(a);
    let bb = u32::reinterpret(b);
    let cb = u32::reinterpret(c);
    let ae = (ab >> 23u32) & 255u32;
    let be = (bb >> 23u32) & 255u32;
    let ce = (cb >> 23u32) & 255u32;
    let mut output = c;
    if ae != 255u32 && be != 255u32 && ce != 255u32 {
        let mut am = u64::cast_from(ab & 0x7fffffu32);
        let mut bm = u64::cast_from(bb & 0x7fffffu32);
        let mut cm = u64::cast_from(cb & 0x7fffffu32);
        let mut ax = i32::cast_from(-149i32);
        let mut bx = i32::cast_from(-149i32);
        let mut cx = i32::cast_from(-149i32);
        if ae != 0u32 {
            am |= 0x800000u64;
            ax = i32::cast_from(ae) - 150i32;
        }
        if be != 0u32 {
            bm |= 0x800000u64;
            bx = i32::cast_from(be) - 150i32;
        }
        if ce != 0u32 {
            cm |= 0x800000u64;
            cx = i32::cast_from(ce) - 150i32;
        }
        let product = am * bm;
        let px = ax + bx;
        let ps = (ab ^ bb) & 0x80000000u32;
        let cs = cb & 0x80000000u32;
        if product == 0u64 && cm == 0u64 {
            output = f32::reinterpret(ps & cs);
        } else if product != 0u64 {
            let mut highest = px + bit_index(product);
            if cm != 0u64 {
                let ch = cx + bit_index(cm);
                if ch > highest {
                    highest = ch;
                }
            }
            let base = highest - 60i32;
            let p = align(product, px - base);
            let q = align(cm, cx - base);
            let mut sign = ps;
            let mut magnitude = p + q;
            if ps != cs {
                if p >= q {
                    magnitude = p - q;
                } else {
                    magnitude = q - p;
                    sign = cs;
                }
            }
            if magnitude == 0u64 {
                sign = 0u32;
            }
            output = f32::reinterpret(pack(magnitude, base, sign));
        }
    } else {
        output = fma(a, b, c);
    }
    output
}
#[cube]
fn bit_index(value: u64) -> i32 {
    let mut x = value;
    let mut index = 0i32;
    if x >= 0x100000000u64 {
        x >>= 32u64;
        index += 32i32;
    }
    if x >= 0x10000u64 {
        x >>= 16u64;
        index += 16i32;
    }
    if x >= 0x100u64 {
        x >>= 8u64;
        index += 8i32;
    }
    if x >= 0x10u64 {
        x >>= 4u64;
        index += 4i32;
    }
    if x >= 4u64 {
        x >>= 2u64;
        index += 2i32;
    }
    if x >= 2u64 {
        index += 1i32;
    }
    index
}
#[cube]
fn align(value: u64, shift: i32) -> u64 {
    let mut result = value;
    if value != 0u64 {
        if shift >= 0i32 {
            result = value << u64::cast_from(shift);
        } else {
            let right = u64::cast_from(-shift);
            if right >= 64u64 {
                result = 1u64;
            } else {
                result = value >> right;
                if (value & ((1u64 << right) - 1u64)) != 0u64 {
                    result |= 1u64;
                }
            }
        }
    }
    result
}
#[cube]
fn nearest(value: u64, shift: i32) -> u64 {
    let mut result = 0u64;
    if shift <= 0i32 {
        result = value << u64::cast_from(-shift);
    } else if shift < 64i32 {
        let n = u64::cast_from(shift);
        result = value >> n;
        let remainder = value & ((1u64 << n) - 1u64);
        let half = 1u64 << (n - 1u64);
        if remainder > half || (remainder == half && (result & 1u64) != 0u64) {
            result += 1u64;
        }
    }
    result
}
#[cube]
fn pack(value: u64, base: i32, sign: u32) -> u32 {
    let mut result = sign;
    if value != 0u64 {
        let high = bit_index(value);
        let mut exponent = base + high;
        if exponent < -126i32 {
            result |= u32::cast_from(nearest(value, -149i32 - base));
        } else {
            let mut mantissa = nearest(value, high - 23i32);
            if mantissa >= 0x1000000u64 {
                mantissa >>= 1u64;
                exponent += 1i32;
            }
            if exponent > 127i32 {
                result |= 0x7f800000u32;
            } else {
                result |= (u32::cast_from(exponent + 127i32) << 23u32)
                    | (u32::cast_from(mantissa) & 0x7fffffu32);
            }
        }
    }
    result
}
#[cube]
pub(crate) fn bf16(x: f32) -> f32 {
    let b = u32::reinterpret(x);
    f32::reinterpret((b + (0x7fffu32 + ((b >> 16u32) & 1u32))) & 0xffff0000u32)
}
#[cube]
pub(crate) fn finite(x: f32) -> bool {
    (u32::reinterpret(x) & 0x7f800000u32) != 0x7f800000u32
}
#[cube]
pub(crate) fn source_bf16(x: f32) -> bool {
    finite(x) && (u32::reinterpret(x) & 0xffffu32) == 0u32
}

#[cfg(test)]
mod tests;
