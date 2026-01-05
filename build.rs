fn main() {
    // Link against Accelerate framework on macOS
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
