use std::env;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(native_host)");
    println!("cargo::rustc-check-cfg=cfg(acquisition_host)");
    println!("cargo::rustc-check-cfg=cfg(cache_host)");
    if matches!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux" | "macos" | "windows")
    ) {
        if env::var_os("CARGO_FEATURE_CACHE").is_some() {
            println!("cargo::rustc-cfg=cache_host");
        }
        if env::var_os("CARGO_FEATURE_NATIVE").is_some() {
            println!("cargo::rustc-cfg=native_host");
        }
        if env::var_os("CARGO_FEATURE_ACQUISITION").is_some() {
            println!("cargo::rustc-cfg=acquisition_host");
        }
    }
}
