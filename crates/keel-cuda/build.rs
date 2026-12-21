//! Compiles `kernels/paged.cu` with nvcc into PTX (portable, JIT-compiled by
//! the driver) plus cubins for the listed architectures, and embeds them so
//! that the crate never links against the CUDA toolkit.
//!
//! nvcc is taken from `NVCC`, `$CUDA_HOME/bin`, `$CUDA_PATH/bin`,
//! `/usr/local/cuda/bin` or `PATH`; `NVCC_CCBIN` selects its host compiler.
//! `KEEL_CUDA_PTX_ARCH` sets the PTX virtual architecture (default 80) and
//! `KEEL_CUDA_CUBIN_ARCHS` the cubin architectures (default 90).
//! Without nvcc, or with `KEEL_CUDA_NO_KERNELS` set, the crate still builds
//! and reports at run time why the kernels are unavailable.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const SOURCE: &str = "kernels/paged.cu";

fn find_nvcc() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("NVCC") {
        return Some(PathBuf::from(p));
    }
    let mut candidates = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(home) = std::env::var_os(var) {
            candidates.push(Path::new(&home).join("bin/nvcc"));
        }
    }
    candidates.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    if let Some(path) = std::env::var_os("PATH") {
        candidates.extend(std::env::split_paths(&path).map(|d| d.join("nvcc")));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn nvcc(nvcc: &Path, args: &[String], out: &Path) -> Result<(), String> {
    let output = Command::new(nvcc)
        .args(["-O3", "-std=c++17", "-lineinfo"])
        .args(args)
        .arg("-o")
        .arg(out)
        .arg(SOURCE)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", nvcc.display()))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} {} failed ({}): {}",
            nvcc.display(),
            args.join(" "),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ))
    }
}

fn arch_list(var: &str, default: &str) -> Vec<u32> {
    std::env::var(var)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

struct Images {
    ptx: Option<(u32, PathBuf)>,
    cubins: Vec<(u32, PathBuf)>,
}

fn compile(out: &Path) -> Result<Images, String> {
    if std::env::var_os("KEEL_CUDA_NO_KERNELS").is_some() {
        return Err("built with KEEL_CUDA_NO_KERNELS".into());
    }
    let nvcc_path = find_nvcc().ok_or("nvcc not found at build time")?;
    let ptx_arch = arch_list("KEEL_CUDA_PTX_ARCH", "80")
        .first()
        .copied()
        .ok_or("KEEL_CUDA_PTX_ARCH is empty")?;
    let ptx = out.join("paged.ptx");
    nvcc(
        &nvcc_path,
        &["-ptx".into(), format!("-arch=compute_{ptx_arch}")],
        &ptx,
    )?;
    // cuModuleLoadData reads PTX as a NUL-terminated string.
    let mut text = std::fs::read(&ptx).map_err(|e| e.to_string())?;
    text.push(0);
    std::fs::write(&ptx, text).map_err(|e| e.to_string())?;
    let mut cubins = Vec::new();
    for arch in arch_list("KEEL_CUDA_CUBIN_ARCHS", "90") {
        let path = out.join(format!("paged.sm_{arch}.cubin"));
        nvcc(
            &nvcc_path,
            &["-cubin".into(), format!("-arch=sm_{arch}")],
            &path,
        )?;
        cubins.push((arch, path));
    }
    Ok(Images {
        ptx: Some((ptx_arch, ptx)),
        cubins,
    })
}

fn main() {
    println!("cargo:rerun-if-changed={SOURCE}");
    for var in [
        "NVCC",
        "NVCC_CCBIN",
        "CUDA_HOME",
        "CUDA_PATH",
        "PATH",
        "KEEL_CUDA_PTX_ARCH",
        "KEEL_CUDA_CUBIN_ARCHS",
        "KEEL_CUDA_NO_KERNELS",
        "KEEL_CUDA_REQUIRE_KERNELS",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let (images, note) = match compile(&out) {
        Ok(images) => (images, String::new()),
        Err(why) => {
            if std::env::var_os("KEEL_CUDA_REQUIRE_KERNELS").is_some() {
                panic!("keel-cuda kernels are required: {why}");
            }
            println!("cargo:warning=keel-cuda is built without kernels: {why}");
            (
                Images {
                    ptx: None,
                    cubins: Vec::new(),
                },
                why,
            )
        }
    };
    let mut src = String::new();
    match &images.ptx {
        Some((arch, path)) => {
            writeln!(src, "pub(crate) static PTX: Option<(u32, &[u8])> = Some(({arch}, include_bytes!({:?})));", path.display().to_string()).unwrap();
        }
        None => src.push_str("pub(crate) static PTX: Option<(u32, &[u8])> = None;\n"),
    }
    src.push_str("pub(crate) static CUBINS: &[(u32, &[u8])] = &[\n");
    for (arch, path) in &images.cubins {
        writeln!(
            src,
            "    ({arch}, include_bytes!({:?})),",
            path.display().to_string()
        )
        .unwrap();
    }
    src.push_str("];\n");
    writeln!(src, "pub(crate) static BUILD_NOTE: &str = {note:?};").unwrap();
    std::fs::write(out.join("images.rs"), src).expect("write images.rs");
}
