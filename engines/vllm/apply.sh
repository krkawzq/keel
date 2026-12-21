#!/usr/bin/env bash
# Apply the Keel vLLM engine overlay and upstream patches onto a vLLM checkout.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=UPSTREAM
source "${SCRIPT_DIR}/UPSTREAM"

VLLM_DIR=""
MODE="symlink"
INCLUDE_TESTS=1
SKIP_PATCHES=0
CHECK_ONLY=0

usage() {
  cat <<EOF
Usage: $(basename "$0") --vllm-dir <PATH> [OPTIONS]

Attach Keel's vLLM engine package (engines/vllm/keel/) and upstream patches
(engines/vllm/patches/) onto an upstream vLLM checkout (${UPSTREAM_TAG}).

Options:
  --vllm-dir <PATH>   Path to the upstream vLLM source checkout (required)
  --mode <MODE>       Install mode for vllm/keel/: symlink (default) or copy
  --no-tests          Do not link/copy engines/vllm/tests/ into tests/keel/
  --skip-patches      Skip applying patches/*.patch (useful if only using non-VMM paths)
  --check             Dry-run patch compatibility checks without modifying files
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --vllm-dir)
      VLLM_DIR="${2:?missing value for --vllm-dir}"
      shift 2
      ;;
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --no-tests)
      INCLUDE_TESTS=0
      shift
      ;;
    --skip-patches)
      SKIP_PATCHES=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${VLLM_DIR}" ]]; then
  echo "Error: --vllm-dir is required." >&2
  usage >&2
  exit 2
fi

if [[ "${MODE}" != "symlink" && "${MODE}" != "copy" ]]; then
  echo "Error: --mode must be 'symlink' or 'copy', got '${MODE}'." >&2
  exit 2
fi

VLLM_DIR="$(cd "${VLLM_DIR}" && pwd)"

if [[ ! -d "${VLLM_DIR}/vllm" ]]; then
  echo "Error: '${VLLM_DIR}' does not look like a vLLM repository (missing vllm/)." >&2
  exit 1
fi

if command -v git >/dev/null 2>&1 && git -C "${VLLM_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  ACTUAL_COMMIT="$(git -C "${VLLM_DIR}" rev-parse HEAD 2>/dev/null || true)"
  if [[ -n "${ACTUAL_COMMIT}" && "${ACTUAL_COMMIT}" != "${UPSTREAM_COMMIT}" ]]; then
    echo "Note: target checkout HEAD is ${ACTUAL_COMMIT:0:12}; verified baseline is ${UPSTREAM_TAG} (${UPSTREAM_COMMIT:0:12})." >&2
  fi
fi

# 1. Apply upstream patches idempotently.
if [[ "${SKIP_PATCHES}" -eq 0 ]]; then
  shopt -s nullglob
  PATCHES=("${SCRIPT_DIR}"/patches/*.patch)
  shopt -u nullglob

  for patch in "${PATCHES[@]}"; do
    name="$(basename "${patch}")"
    if git -C "${VLLM_DIR}" apply --reverse --check "${patch}" >/dev/null 2>&1; then
      echo "[ok]   patch already applied: ${name}"
    elif git -C "${VLLM_DIR}" apply --check "${patch}" >/dev/null 2>&1; then
      if [[ "${CHECK_ONLY}" -eq 1 ]]; then
        echo "[ok]   patch applies cleanly (check): ${name}"
      else
        git -C "${VLLM_DIR}" apply "${patch}"
        echo "[done] applied patch: ${name}"
      fi
    else
      echo "[fail] patch does not apply cleanly: ${name}" >&2
      echo "       Ensure ${VLLM_DIR} is based on vLLM ${UPSTREAM_TAG} (${UPSTREAM_COMMIT})." >&2
      exit 1
    fi
  done
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  echo "Check complete; no files were modified."
  exit 0
fi

# 2. Install overlay directories.
install_tree() {
  local src="$1"
  local dst="$2"
  local label="$3"

  if [[ -L "${dst}" ]]; then
    rm -f "${dst}"
  elif [[ -e "${dst}" ]]; then
    echo "Error: target already exists and is not a symlink: ${dst}" >&2
    echo "       Remove or back it up before running apply.sh." >&2
    exit 1
  fi

  mkdir -p "$(dirname "${dst}")"
  if [[ "${MODE}" == "symlink" ]]; then
    ln -s "${src}" "${dst}"
    echo "[done] linked ${label}: ${dst} -> ${src}"
  else
    cp -a "${src}" "${dst}"
    echo "[done] copied ${label}: ${dst}"
  fi
}

install_tree "${SCRIPT_DIR}/keel" "${VLLM_DIR}/vllm/keel" "vllm/keel"

if [[ "${INCLUDE_TESTS}" -eq 1 && -d "${SCRIPT_DIR}/tests" ]]; then
  install_tree "${SCRIPT_DIR}/tests" "${VLLM_DIR}/tests/keel" "tests/keel"
fi

cat <<EOF

Next steps:
  1. Rebuild vLLM's cumem_allocator extension if you use elastic P/D VMM:
     see engines/vllm/README.md for build flags.
  2. Compile the Hopper (sm_90a) DeepSeek-V4.1 CUDA extension:
     cd "${VLLM_DIR}"
     TORCH_PREFIX="\$("\${PY:-python3}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
     cmake -S vllm/keel/models/deepseek_v41/csrc -B build_keel_deepseek_v41 -G Ninja \\
       -DCMAKE_BUILD_TYPE=Release \\
       -DPython3_EXECUTABLE="\${PY:-python3}" \\
       -DCMAKE_PREFIX_PATH="\$TORCH_PREFIX" \\
       -DCMAKE_CUDA_ARCHITECTURES=90a
     ninja -C build_keel_deepseek_v41
  3. Launch Keel with --vllm-keel-dir "${VLLM_DIR}" (or KEEL_VLLM_REPO="${VLLM_DIR}").
EOF
