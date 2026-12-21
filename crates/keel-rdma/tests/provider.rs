//! Validate the provider ABI even on build hosts without an RDMA device.
#[cfg(verbs)]
#[test]
fn work_requests_and_completion_errors() {
    use std::process::Command;
    let bin = std::env::current_exe()
        .unwrap()
        .with_extension(format!("{}.probe", std::process::id()));
    let build = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args([
            "-std=gnu11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "tests/provider.c",
            "-o",
        ])
        .arg(&bin)
        .args(["-libverbs", "-ldl"])
        .status()
        .unwrap();
    assert!(build.success());
    let run = Command::new(&bin).status();
    std::fs::remove_file(bin).unwrap();
    assert!(run.unwrap().success());
}
