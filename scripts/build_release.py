"""Assemble a versioned Keel release using system rdma-core."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BINS = ("keel-deepseek-v41-serve", "keel-engram-host")


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def hashes(root):
    return {
        str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def publish(stage, link, name):
    """Expose a complete immutable directory, even when another build is in use."""
    dest = link.parent / name
    if dest.exists():
        if hashes(stage) != hashes(dest):
            raise SystemExit(f"Existing build is inconsistent: {dest}")
    else:
        stage.rename(dest)
    pointer = stage.parent / "current"
    pointer.symlink_to(name, target_is_directory=True)
    pointer.replace(link)
    return dest


def write_manifest(stage, data):
    manifest = {**data, "files": hashes(stage)}
    (stage / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return digest(manifest)


def source_revision():
    if (ROOT / ".git").exists() and shutil.which("git"):
        head = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head.returncode == 0:
            dirty = output("git", "-C", ROOT, "status", "--porcelain")
            return head.stdout.strip(), bool(dirty)
    version = os.environ.get("CARGO_PKG_VERSION")
    if not version:
        import tomllib

        version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    return version, None


def build_release(args):
    if "KEEL_CUDA_NO_KERNELS" in os.environ:
        raise SystemExit("Unset KEEL_CUDA_NO_KERNELS for a production release")
    os.environ["KEEL_REQUIRE_VERBS"] = "1"
    os.environ["KEEL_CUDA_REQUIRE_KERNELS"] = "1"
    os.environ["KEEL_BUILD_REVISION"], dirty = source_revision()
    cmd = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "-p",
        "keel-models",
        "--jobs",
        str(args.jobs),
        "--message-format=json-render-diagnostics",
    ]
    if args.offline:
        cmd.append("--offline")
    for binary in BINS:
        cmd.extend(["--bin", binary])
    binaries = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            event = json.loads(line)
            if event.get("executable") and event["target"]["name"] in BINS:
                binaries[event["target"]["name"]] = Path(event["executable"])
        if proc.wait():
            raise SystemExit(proc.returncode)
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        for notice in ("LICENSE", "NOTICE"):
            shutil.copy2(ROOT / notice, stage / notice)
        (stage / "bin").mkdir()
        for binary in BINS:
            path = stage / "bin" / binary
            shutil.copy2(binaries[binary], path)
        if "libibverbs.so" not in output("readelf", "-d", stage / "bin" / BINS[0]):
            raise SystemExit("Serving binary lacks a native verbs dependency")
        shutil.copy2(ROOT / "scripts/release-env.sh", stage / "env.sh")
        stamp = write_manifest(
            stage,
            {
                "keel_revision": os.environ["KEEL_BUILD_REVISION"],
                "dirty": dirty,
                "rustc": output("rustc", "--version"),
                "cargo_lock_sha256": sha(ROOT / "Cargo.lock"),
                "libibverbs": output("pkg-config", "--modversion", "libibverbs"),
            },
        )
        return publish(stage, DIST / "keel", "keel-" + stamp[:16])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--offline", action="store_true", help="only use cached dependencies"
    )

    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    DIST.mkdir(exist_ok=True)
    with (DIST / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print("Keel release:", build_release(args))


if __name__ == "__main__":
    main()
