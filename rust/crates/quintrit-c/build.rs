//! Gives the shared library its own name (ELF `SONAME`, Mach-O install name) and exports the target triple to the
//! integration tests, which need it to locate a C / C++ compiler.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // A program linked against the library then records only this name, not the path the library had while linking.
    match std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default().as_str() {
        "linux" => println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libquintrit_c.so"),
        "macos" => println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libquintrit_c.dylib"),
        _ => {}
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    println!("cargo:rustc-env=QUINTRIT_C_TARGET={target}");
}
