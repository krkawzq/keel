"""Run interleaved local Keel CPU mock measurements. Emit JSONL on stdout."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time


def parse_ids(spec):
    selected = set()
    for span in spec.split(","):
        bounds = span.split("-")
        selected.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return selected


def cpus(spec):
    selected = parse_ids(spec)
    if not selected or not selected <= os.sched_getaffinity(0):
        raise ValueError(f"Invalid CPU list {spec}")
    return selected


def siblings(selected):
    ids = set()
    for cpu in selected:
        ids |= cpus_in_file(cpu)
    return ids


def cpus_in_file(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return parse_ids(path.read_text().strip())


def cgroup_cpus():
    # A parent taskset can narrow affinity without changing /proc/stat slots.
    for filename in (
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
        "/sys/fs/cgroup/cpuset/cpuset.cpus",
    ):
        try:
            spec = Path(filename).read_text().strip()
        except OSError:
            continue
        if spec:
            return parse_ids(spec)
    return os.sched_getaffinity(0)


def ticks():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit():
            counters = list(map(int, fields[:8]))
            result[int(name[3:])] = (sum(counters), sum(counters[3:5]))
    # Some container runtimes enumerate the visible CPUs densely.
    allowed = sorted(cgroup_cpus())
    if sorted(result) == list(range(len(allowed))):
        return dict(zip(allowed, result.values()))
    return result


def utilization(start, end, selected):
    busy = {}
    for cpu in sorted(selected & start.keys() & end.keys()):
        elapsed = end[cpu][0] - start[cpu][0]
        if elapsed > 0:
            busy[cpu] = round(100 * (1 - (end[cpu][1] - start[cpu][1]) / elapsed), 2)
    return busy


def wait_ready(proc, port):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/ready")
            if conn.getresponse().status == 200:
                return
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(0.05)
    raise TimeoutError("server not ready")


def coverage(log):
    # Count access rows only after the serving process drains its writer.
    started = set()
    completed = set()
    duplicate = 0
    malformed = 0
    with log.open("rb") as lines:
        for line in lines:
            if not line.startswith(b"{"):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            event = row.get("event")
            if event not in ("request.started", "request.completed"):
                continue
            req = row.get("request_id")
            if not req:
                malformed += 1
                continue
            ids = started if event == "request.started" else completed
            duplicate += int(req in ids)
            ids.add(req)
    return {
        "started": len(started),
        "completed": len(completed),
        "unmatched": len(started ^ completed),
        "duplicate": duplicate,
        "malformed": malformed,
    }


def run(args, variant, binary, client, directory, run_id, workload):
    concurrency, size, tokens, n = workload
    env = os.environ.copy()
    if variant in ("off", "trace"):
        env["KEEL_OBSERVABILITY"] = variant
    else:
        env.pop("KEEL_OBSERVABILITY", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    address = f"127.0.0.1:{port}"
    log = directory / f"{run_id}.log"
    command = [
        "taskset",
        "-c",
        args.server_cpus,
        str(binary),
        "all-in-one",
        "--mock",
        "--bind",
        address,
        "--worker-threads",
        str(args.workers),
    ]
    selected = cpus(args.server_cpus) | cpus(args.client_cpus)
    watched = siblings(selected)
    before = ticks()
    time.sleep(0.25)
    preflight = utilization(before, ticks(), watched)
    with log.open("xb") as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=output)
        try:
            wait_ready(proc, port)
            load = list(map(float, Path("/proc/loadavg").read_text().split()[:3]))
            before = ticks()
            result = json.loads(
                subprocess.check_output(
                    [
                        "taskset",
                        "-c",
                        args.client_cpus,
                        str(client),
                        "-url",
                        f"http://{address}/v1/chat/completions",
                        "-concurrency",
                        str(concurrency),
                        "-size",
                        str(size),
                        "-n",
                        str(n),
                        "-tokens",
                        str(tokens),
                        "-warm",
                        str(args.warmup),
                    ],
                    timeout=args.timeout,
                )
            )
            busy = utilization(before, ticks(), watched)
        except BaseException:
            output.flush()
            with log.open("rb") as source:
                source.seek(max(0, log.stat().st_size - 2048))
                print(source.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
    if proc.returncode != 0:
        raise RuntimeError(f"server shutdown failed {proc.returncode}")
    return dict(
        result,
        mode=variant,
        run=run_id,
        user_bytes=size,
        load=load,
        preflight_pct=preflight,
        busy_pct=busy,
        log_bytes=log.stat().st_size,
        access=coverage(log),
    )


def summary(samples):
    baseline = samples["baseline"]
    for mode, rows in samples.items():
        for key in ("qps", "ttft_p99_us", "total_p99_us"):
            values = [row[key] for row in rows]
            ratios = [
                100 * (row[key] / base[key] - 1) for row, base in zip(rows, baseline)
            ]
            print(
                f"{mode:9} {key:15} median={statistics.median(values):.2f} "
                f"range=[{min(values):.2f}, {max(values):.2f}] "
                f"paired delta={statistics.median(ratios):+.2f}%",
                file=sys.stderr,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--modes", nargs="+", choices=["default", "off", "trace"], default=["default"]
    )
    parser.add_argument("--server-cpus", required=True)
    parser.add_argument("--client-cpus", required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--workload",
        nargs=4,
        type=int,
        action="append",
        metavar=("C", "BYTES", "TOKENS", "N"),
    )
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--logs", type=Path, help="new directory for raw service logs")
    args = parser.parse_args()
    if siblings(cpus(args.server_cpus)) & siblings(cpus(args.client_cpus)):
        parser.error("server and load generator share a physical core")
    if args.rounds < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("use positive rounds and distinct modes")
    workloads = args.workload or [
        (1, 64, 8, 1000),
        (8, 64, 8, 4000),
        (8, 1024, 256, 1000),
    ]
    variants = {"baseline": args.baseline.resolve()}
    if args.candidate:
        variants.update(dict.fromkeys(args.modes, args.candidate.resolve()))
    hashes = {
        mode: hashlib.sha256(path.read_bytes()).hexdigest()
        for mode, path in variants.items()
    }
    tuning = {
        key: os.environ.get(key)
        for key in (
            "KEEL_PIN_CPUS",
            "KEEL_ENGINE_HOST_CPUS",
            "KEEL_TRANSPORT_CPUS",
            "KEEL_ROUND_US",
            "KEEL_SPIN_US",
            "KEEL_ROUTER_SPIN_US",
            "KEEL_DEDICATED_ROUTER",
        )
    }
    print(
        json.dumps(
            {
                "options": vars(args),
                "sha256": hashes,
                "workloads": workloads,
                "tuning": tuning,
            },
            default=str,
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory() as scratch:
        directory = args.logs or Path(scratch)
        if args.logs:
            args.logs.mkdir(parents=True)
        client = Path(scratch) / "client"
        subprocess.run(
            ["go", "build", "-p", "2", "-o", client, "."],
            cwd=Path(__file__).parent,
            check=True,
        )
        for idx, shape in enumerate(workloads):
            samples = {mode: [] for mode in variants}
            for r in range(args.rounds):
                order = list(variants)
                if r % 2:
                    order.reverse()
                for mode in order:
                    row = run(
                        args,
                        mode,
                        variants[mode],
                        client,
                        directory,
                        f"{idx}-{r}-{mode}",
                        shape,
                    )
                    print(json.dumps(row), flush=True)
                    samples[mode].append(row)
            print(f"Workload {shape}", file=sys.stderr)
            summary(samples)


if __name__ == "__main__":
    main()
