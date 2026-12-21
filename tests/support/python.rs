use std::{env, path::PathBuf};

pub fn resolve_vllm_keel_env() -> Option<(PathBuf, PathBuf)> {
    let repo = env::var_os("KEEL_VLLM_REPO").map(PathBuf::from);
    let python = env::var_os("KEEL_VLLM_PYTHON").map(PathBuf::from);
    if repo.is_none() && python.is_none() {
        eprintln!("skipping Python engine test: set KEEL_VLLM_REPO and KEEL_VLLM_PYTHON");
        return None;
    }
    let repo = repo.expect("missing KEEL_VLLM_REPO");
    let python = python.expect("missing KEEL_VLLM_PYTHON");
    assert!(
        repo.join("vllm/keel/__main__.py").is_file(),
        "invalid KEEL_VLLM_REPO: {}",
        repo.display()
    );
    assert!(
        python.is_file(),
        "invalid KEEL_VLLM_PYTHON: {}",
        python.display()
    );
    Some((python, repo))
}
