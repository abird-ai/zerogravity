//! Quantized activation coding and source-format GPU projections.
// Previous modules: activation_quant, activation_quant_fused,
// batch_quant_projection, batch_quant_qualification, q4_q8 and q4.
pub(crate) mod activation;
pub(crate) mod activation_fused;
pub(crate) mod affine_k;
pub(crate) mod batch_projection;
#[cfg(feature = "qualification")]
pub(crate) mod batch_qualification;
mod common;
pub(crate) mod grouped_q8;
pub(crate) mod iq4;
pub(crate) mod low_k;
pub(crate) mod projection;
pub(crate) mod q4_0;
pub(crate) mod q4_1;
pub(crate) mod q6_k;
pub(crate) mod q8_0;

use zerogravity_core::encoding::{QuantScheme, StoredTensorEncoding};
use zerogravity_core::{Error, Result};

/// Location and encoding of the immutable per-block scale.
pub(crate) enum BlockScale {
    Half(usize),
    Iq1M,
    E8M0,
}

pub(crate) struct BlockFactors {
    pub scale: BlockScale,
    pub with_bias: bool,
}

impl BlockFactors {
    pub fn new(kind: StoredTensorEncoding) -> Result<Self> {
        use BlockScale::Half;
        use QuantScheme::*;
        let StoredTensorEncoding::Quantized(scheme) = kind else {
            return Err(Error::Unsupported(
                "GPU source encoding not implemented".into(),
            ));
        };
        let (scale, with_bias) = match scheme {
            Q1_0 | Q2_0 | Q4_0 | Q5_0 | Q8_0 | Iq4Nl | Iq4Xs | Iq1S | Iq2Xxs | Iq2Xs | Iq2S
            | Iq3Xxs | Iq3S => (Half(0), false),
            Q4_1 | Q5_1 | Q4K | Q5K => (Half(0), true),
            Tq1_0 => (Half(52), false),
            Tq2_0 => (Half(64), false),
            Q2K => (Half(80), true),
            Q3K => (Half(108), false),
            Q6K => (Half(208), false),
            Iq1M => (BlockScale::Iq1M, false),
            MxFp4 => (BlockScale::E8M0, false),
            NvFp4 => {
                return Err(Error::Unsupported(
                    "GPU NVFP4 requires external scale binding".into(),
                ));
            }
        };
        Ok(Self { scale, with_bias })
    }

    /// Caller supplies a complete, layout-checked source block.
    pub fn decode(&self, block: &[u8]) -> (f32, Option<f32>) {
        use zerogravity_artifacts::codecs::{
            f16_to_f32,
            iq::{Grid, Iq1M},
            low_bit::mx_scale,
        };
        let half = |i: usize| f16_to_f32(u16::from_le_bytes([block[i], block[i + 1]]));
        match self.scale {
            BlockScale::Half(at) => (half(at), self.with_bias.then(|| half(at + 2))),
            BlockScale::Iq1M => (
                f16_to_f32(Iq1M::scale(block.try_into().expect("IQ1_M block"))),
                None,
            ),
            BlockScale::E8M0 => (mx_scale(block[0]), None),
        }
    }
}

/// No staged fallback: a native packed dot is mandatory before upload.
pub(crate) fn requires_packed_dot(kind: StoredTensorEncoding) -> bool {
    use QuantScheme::*;
    matches!(
        kind,
        StoredTensorEncoding::Quantized(
            Q5_0 | Q5_1
                | Tq1_0
                | Tq2_0
                | Iq1S
                | Iq1M
                | Iq2Xxs
                | Iq2Xs
                | Iq2S
                | Iq3Xxs
                | Iq3S
                | MxFp4
        )
    )
}

/// Device-prepared resident projections; no standalone or host-prepared route.
pub(crate) fn resident_only(kind: StoredTensorEncoding) -> bool {
    use QuantScheme::*;
    requires_packed_dot(kind)
        || matches!(
            kind,
            StoredTensorEncoding::Quantized(Q1_0 | Q2_0 | Q2K | Q3K | Q4K | Q5K | Iq4Nl | Iq4Xs)
        )
}

pub(crate) fn is_gfx1151(client: &cubecl::client::Client) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        client.service_id().service
            == std::any::TypeId::of::<
                <cubecl::hip::HipRuntime as cubecl_runtime::runtime::Runtime>::Server,
            >()
            && client.properties().identity.fingerprint == "hip-kernel_gfx1151"
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        let _ = client;
        false
    }
}
