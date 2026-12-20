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

/// Available lowerings, not device permission. A mandatory packed dot has
/// no staged fallback; an optional one never expands the staged device set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DotPath {
    Portable,
    PortableOrPacked,
    Wave32,
    Wave32OrPacked,
    PackedOnly,
}

impl DotPath {
    pub fn resident_only(self) -> bool {
        matches!(self, Self::Wave32 | Self::Wave32OrPacked | Self::PackedOnly)
    }

    #[cfg(any(test, all(feature = "hip-source", target_os = "linux")))]
    pub fn has_packed(self) -> bool {
        matches!(
            self,
            Self::PortableOrPacked | Self::Wave32OrPacked | Self::PackedOnly
        )
    }
}

pub(crate) struct ProjectionFormat {
    pub scale: BlockScale,
    pub with_bias: bool,
    pub dot: DotPath,
}

impl ProjectionFormat {
    pub fn new(kind: StoredTensorEncoding) -> Result<Self> {
        use BlockScale::Half;
        use DotPath::*;
        use QuantScheme::*;
        let StoredTensorEncoding::Quantized(scheme) = kind else {
            return Err(Error::Unsupported(
                "GPU source encoding not implemented".into(),
            ));
        };
        let (scale, with_bias, dot) = match scheme {
            Q4_0 => (Half(0), false, Portable),
            Q4_1 => (Half(0), true, Portable),
            Q8_0 => (Half(0), false, PortableOrPacked),
            Q6K => (Half(208), false, PortableOrPacked),
            Q1_0 | Q2_0 | Iq4Nl | Iq4Xs => (Half(0), false, Wave32),
            Q2K => (Half(80), true, Wave32),
            Q3K => (Half(108), false, Wave32),
            Q4K | Q5K => (Half(0), true, Wave32OrPacked),
            Q5_0 | Iq1S | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S => (Half(0), false, PackedOnly),
            Q5_1 => (Half(0), true, PackedOnly),
            Tq1_0 => (Half(52), false, PackedOnly),
            Tq2_0 => (Half(64), false, PackedOnly),
            Iq1M => (BlockScale::Iq1M, false, PackedOnly),
            MxFp4 => (BlockScale::E8M0, false, PackedOnly),
            NvFp4 => {
                return Err(Error::Unsupported(
                    "GPU NVFP4 requires external scale binding".into(),
                ));
            }
        };
        Ok(Self {
            scale,
            with_bias,
            dot,
        })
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
