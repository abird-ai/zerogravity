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

/// F16 scale position in the original block; an optional second factor follows it.
pub(crate) struct BlockFactors {
    pub scale_offset: usize,
    pub with_bias: bool,
}

impl BlockFactors {
    pub fn new(kind: StoredTensorEncoding) -> Result<Self> {
        use QuantScheme::*;
        use StoredTensorEncoding::Quantized;
        let (scale_offset, with_bias) = match kind {
            Quantized(Q1_0 | Q2_0 | Q4_0 | Q5_0 | Q8_0 | Iq4Nl | Iq4Xs) => (0, false),
            Quantized(Q4_1 | Q5_1 | Q4K | Q5K) => (0, true),
            Quantized(Tq1_0) => (52, false),
            Quantized(Tq2_0) => (64, false),
            Quantized(Q2K) => (80, true),
            Quantized(Q3K) => (108, false),
            Quantized(Q6K) => (208, false),
            _ => {
                return Err(Error::Unsupported(
                    "GPU source encoding not implemented".into(),
                ));
            }
        };
        Ok(Self {
            scale_offset,
            with_bias,
        })
    }
}

/// No staged fallback: a native packed dot is mandatory before upload.
pub(crate) fn requires_packed_dot(kind: StoredTensorEncoding) -> bool {
    use QuantScheme::*;
    matches!(
        kind,
        StoredTensorEncoding::Quantized(Q5_0 | Q5_1 | Tq1_0 | Tq2_0)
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
