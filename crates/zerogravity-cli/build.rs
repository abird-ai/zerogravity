use std::env;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(native_host)");
    // Native control transport only; not a cache, acquisition or execution capability.
    if env::var_os("CARGO_FEATURE_NATIVE").is_some()
        && matches!(
            env::var("CARGO_CFG_TARGET_OS").as_deref(),
            Ok("linux" | "macos" | "windows")
        )
    {
        println!("cargo::rustc-cfg=native_host");
    }
}
