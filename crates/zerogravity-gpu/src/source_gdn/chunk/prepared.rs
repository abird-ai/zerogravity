//! Native definitions for the shared chunk primitive, independent of captured calls.
use cubecl::prelude::{AddressType, BufferCompilationArg, ExecutionMode, KernelSettings};
use cubecl::{client::Client, prelude::CubeDim};
use cubecl_server::kernel::CubeKernel;
use zerogravity_core::Result;
#[allow(
    dead_code,
    reason = "retained direct chunk kernel set; physical qualification consumer"
)]
pub(crate) fn kernels(
    client: &Client,
    heads: usize,
    guarded_triangular: bool,
) -> Result<Vec<Box<dyn CubeKernel>>> {
    kernels_with_dense(client, heads, guarded_triangular, false, None)
}
pub(crate) fn kernels_with_dense(
    client: &Client,
    heads: usize,
    guarded_triangular: bool,
    native_products: bool,
    native_keys: Option<usize>,
) -> Result<Vec<Box<dyn CubeKernel>>> {
    let geometry = super::execution::Geometry::new(1, heads)?;
    if let Some(keys) = native_keys {
        geometry.activated_words(keys)?;
    }
    let mut output: Vec<Box<dyn CubeKernel>> = Vec::new();
    let b = || BufferCompilationArg { inplace: None };
    macro_rules! kernel {
        ($path:path, $($arg:expr),* $(,)?) => {
            output.push(Box::new(<$path>::new(
                KernelSettings::new(CubeDim::new_1d(32).into(),ExecutionMode::Unchecked,AddressType::U32),
                client.properties_shared(),client.target_properties_shared(),$($arg),*
            )));
        };
    }
    let native_solve = native_keys.is_some();
    if let Some(keys) = native_keys {
        kernel!(
            super::normalization::prepare_qkv_plane32::PrepareQkvPlane32,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            (),
            keys,
            heads
        );
        kernel!(
            super::decay_rows::DecayRows,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b()
        );
        kernel!(
            super::gram_decay_epilogue::GramDecayEpilogue,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            ()
        );
    } else {
        kernel!(
            super::normalize::Normalize,
            b(),
            b(),
            b(),
            b(),
            b(),
            (),
            heads
        );
        kernel!(
            super::beta_vectors::BetaVectors,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            (),
            heads
        );
        kernel!(
            super::decays::Decays,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b()
        );
        if native_products {
            kernel!(super::gram_epilogue::GramEpilogue, b(), b(), b(), b());
        } else {
            kernel!(super::gram::Gram, b(), b(), b(), b(), b(), b(), b(), heads);
        }
        kernel!(
            super::decay_vectors::DecayVectors,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b()
        );
    }
    kernel!(super::cumulative::Cumulative, b(), b(), b(), b(), (), heads);
    if !native_solve && guarded_triangular {
        kernel!(
            super::triangular_guarded::TriangularGuarded,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            heads
        );
    } else if !native_solve {
        kernel!(
            super::triangular::Triangular,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            heads
        );
    }
    if native_products {
        kernel!(
            super::prior_epilogue::PriorEpilogue,
            b(),
            b(),
            b(),
            b(),
            b()
        );
    } else {
        kernel!(
            super::prior_products::PriorProducts,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            heads
        );
    }
    if native_products {
        kernel!(
            super::core_epilogue::CoreEpilogue,
            b(),
            b(),
            b(),
            b(),
            (),
            heads
        );
    } else {
        kernel!(
            super::core_product::CoreProduct,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            (),
            heads
        );
    }
    if native_products {
        kernel!(super::state_epilogue::StateEpilogue, b(), b(), b(), b());
    } else {
        kernel!(
            super::state_product::StateProduct,
            b(),
            b(),
            b(),
            b(),
            b(),
            b(),
            heads
        );
    }
    Ok(output)
}
