//! Source split-half rotary; partial tails require caller-owned explicit copy.
pub(crate) mod kernels;
#[cfg(all(test, feature = "hip-source"))]
mod repeated_tests;
