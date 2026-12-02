# ash 0.38.0+1.3.281

Source: the crates.io package previously pinned in the workspace Cargo.lock.
Upstream license: MIT OR Apache-2.0. Preserve its notices and generated bindings.
Original .crate SHA-256: `0bb44936d800fea8f016d7f2311c6a4f97aebd5dc86f09906139ec848cf3a46f`.

Local change: Use the shared resolver in Entry::load on Linux; preserve explicit Entry::load_from and native instance ownership. Explicit usize cast for Rust 1.95 type inference.
