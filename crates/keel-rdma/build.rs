fn main() {
    println!("cargo:rerun-if-changed=src/verbs.c");
    println!("cargo:rerun-if-env-changed=KEEL_REQUIRE_VERBS");
    println!("cargo:rustc-check-cfg=cfg(verbs)");
    if std::env::var_os("CARGO_FEATURE_VERBS").is_none() {
        return;
    }
    let mut build = cc::Build::new();
    let compiler = build.get_compiler();
    let headers = compiler
        .to_command()
        .args([
            "-E",
            "-x",
            "c",
            "-include",
            "infiniband/verbs.h",
            "/dev/null",
        ])
        .output()
        .is_ok_and(|v| v.status.success());
    if !headers {
        assert!(
            std::env::var_os("KEEL_REQUIRE_VERBS").is_none(),
            "Install libibverbs-dev to build RDMA support"
        );
        println!("cargo:warning=No verbs headers. Native RDMA will be unavailable");
        return;
    }
    build
        .file("src/verbs.c")
        .flag("-std=gnu11")
        .compile("keel_verbs");
    println!("cargo:rustc-cfg=verbs");
    println!("cargo:rustc-link-lib=ibverbs");
    println!("cargo:rustc-link-lib=dl");
}
