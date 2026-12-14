//! ROCm (HIP) provider policies and physical qualification.
#[cfg(all(
    any(feature = "gemma-bf16-qualification", feature = "hip-source"),
    feature = "hip",
    target_os = "linux"
))]
pub(crate) mod native;
#[cfg(all(test, feature = "qualification", feature = "hip", target_os = "linux"))]
mod qualification;

#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
pub(crate) mod gdn;
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
pub(crate) mod ordered_attention;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(crate) mod ordered_f32;

#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(crate) fn gfx1151_wave32(client: &cubecl::client::Client, threads: u32) -> bool {
    let hw = &client.properties().hardware;
    crate::quantization::is_gfx1151(client)
        && hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && hw.max_units_per_cube >= threads
}

#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
pub(crate) mod ordered_rows;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(crate) mod packed_rows;
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
mod raw;
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
#[allow(dead_code)]
pub(crate) mod wmma;

#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
pub(crate) mod small_dense;

#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(crate) mod dense;
