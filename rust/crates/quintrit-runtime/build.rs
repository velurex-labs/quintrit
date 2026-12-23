//! Optional build script for the SpacemiT K3 A100 IME2 backend (`feature = "spacemit-k3"`).
//!
//! Compiles `src/spacemit_k3.cpp` into a static archive only when building for `riscv64` with the
//! `spacemit-k3` feature enabled. On all other targets or feature configurations this is a no-op.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/spacemit_k3.cpp");
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let enabled = env::var_os("CARGO_FEATURE_SPACEMIT_K3").is_some();
    if !enabled || target_arch != "riscv64" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let obj = out_dir.join("spacemit_k3.o");
    let lib = out_dir.join("libquintrit_spacemit_k3.a");

    let cxx = env::var("CXX").unwrap_or_else(|_| "g++".to_string());
    let status = Command::new(&cxx)
        .args([
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-march=rv64gcv_zvfh_zba_xsmtvdotii",
            "-pthread",
            "-c",
            "src/spacemit_k3.cpp",
            "-o",
        ])
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {cxx} for spacemit_k3.cpp: {e}"));
    assert!(status.success(), "{cxx} failed compiling src/spacemit_k3.cpp");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {ar} for libquintrit_spacemit_k3.a: {e}"));
    assert!(status.success(), "{ar} failed archiving libquintrit_spacemit_k3.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=quintrit_spacemit_k3");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=pthread");
}
