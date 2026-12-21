"""Read-only checks for a rendered launch inventory. Python 3.11+."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tomllib


class Invalid(ValueError):
    pass


def bounded(path, limit):
    if not stat.S_ISREG(path.stat().st_mode):
        raise Invalid("regular_file_required")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise Invalid("file_too_large")
    return data


def table(value):
    if not isinstance(value, dict):
        raise Invalid("invalid_table")
    return value


def enabled(section, key, default=False):
    flag = table(section).get(key, default)
    if type(flag) is not bool:
        raise Invalid("invalid_flag")
    return flag


def size(value):
    if isinstance(value, str):
        match = re.fullmatch(r"([0-9]+)\s*(b|[kmgt](?:i?b)?)?", value.strip().lower())
        if not match:
            raise Invalid("invalid_size")
        unit = (match[2] or "b")[0]
        value = int(match[1]) << (10 * "bkmgt".index(unit))
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise Invalid("invalid_size")
    return value


def templates(config):
    roles = table(config.get("roles", {}))
    for role in ("prefill", "decode", "hybrid"):
        if role in roles:
            yield role, roles[role]
    for i, template in enumerate(table(roles.get("nodes", {})).values()):
        yield f"override[{i}]", template
    groups = roles.get("groups", [])
    if not isinstance(groups, list):
        raise Invalid("invalid_groups")
    for i, group in enumerate(groups):
        yield f"group[{i}]", table(group)["template"]


def budgets(config, maximum):
    for label, role in templates(config):
        role = table(role)
        kv, frontier = (
            [size(role.get(f"host_{tier}{suffix}_bytes", 0)) for tier in ("local", "pool")]
            for suffix in ("", "_frontier")
        )
        counts = [role.get(f"host_{tier}_slots", 0) for tier in ("local", "pool")]
        for count, capacity in zip(counts, kv):
            if type(count) is not int or not 0 <= count < 1 << 32:
                raise Invalid("invalid_slot_count")
            if count and capacity:
                raise Invalid("bytes_and_slots_on_same_tier")
        slots = any(counts)
        total = sum(kv) + sum(frontier)
        print(json.dumps(dict(template=label, kv_bytes=kv, frontier_bytes=frontier,
                              slot_capacity_present=slots, declared_bytes=total)))
        if slots:
            print("WARN", label, "resolve_slot_geometry")
        if sum(frontier) and sum(frontier) >= sum(kv) and not slots:
            print("WARN", label, "review_frontier_share")
        if maximum is not None and total > maximum:
            raise Invalid("template_budget_exceeded")


def check_pool(cfg, required, local):
    if "constraint_pool" not in cfg:
        if required:
            raise Invalid("compiler_missing")
        return
    pool = table(cfg["constraint_pool"])
    argv = pool.get("command")
    if not (isinstance(argv, list) and argv and all(
        isinstance(arg, str) and "\0" not in arg for arg in argv
    ) and argv[0].strip()):
        raise Invalid("invalid_compiler_command")
    bounds = {
        "workers": (1, 64), "queue_depth": (0, 64),
        "timeout_ms": (1, 600000), "startup_ms": (1, 600000),
        "retention_ms": (1, 86400000), "cache_bytes": (1, 2**64-1),
        "process_bytes": (0, 2**64-1),
    }
    for key in pool.keys() - {"command"}:
        value = pool[key]
        if key not in bounds or type(value) is not int or not bounds[key][0] <= value <= bounds[key][1]:
            raise Invalid("invalid_compiler_limit")
    if local and not shutil.which(argv[0]):
        raise Invalid("compiler_not_executable")


def check_pacing():
    path = os.environ.get("KEEL_OUTPUT_PACING_KEY_FILE")
    if not path:
        raise Invalid("pacing_file_missing")
    key = bounded(Path(path), 4096).rstrip(b"\r\n")
    if len(key) < 32 or not all(33 <= b <= 126 for b in key):
        raise Invalid("pacing_key_invalid")


def check_cuda(path):
    if "KEEL_CUDA_NO_KERNELS" in os.environ:
        raise Invalid("cuda_disabled_in_environment")
    if not stat.S_ISREG(path.stat().st_mode) or not os.access(path, os.X_OK):
        raise Invalid("invalid_cuda_binary")
    # Keel embeds its fallback PTX independently of the host symbol table.
    missing = {b".entry keel_" + op + b"(" for op in (b"copy_pages", b"scatter", b"gather")}
    with path.open("rb") as binary:
        if binary.read(4) != b"\x7fELF":
            raise Invalid("invalid_cuda_binary")
        tail = b""
        while missing and (chunk := binary.read(1 << 20)):
            data = tail + chunk
            missing = {token for token in missing if token not in data}
            tail = data[-32:]
    if missing:
        raise Invalid("missing_embedded_cuda_ptx")


def config(path):
    return tomllib.loads(bounded(path, 8 << 20).decode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--node", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--worker", action="append", default=[], metavar="NAME=FILE",
                        help="managed node assigned preprocessing")
    parser.add_argument("--gateway", action="append", default=[], type=Path)
    parser.add_argument("--require-pool", action="store_true")
    parser.add_argument("--require-named", action="store_true",
                        help="require explicit master membership even for dynamic clusters")
    parser.add_argument("--template-names", action="store_true",
                        help="the launcher replaces all node.name fields before startup")
    parser.add_argument("--check-local-commands", action="store_true")
    parser.add_argument("--require-pacing", action="store_true")
    parser.add_argument("--max-template-bytes")
    parser.add_argument("--cuda-bin", type=Path)
    args = parser.parse_args(argv)
    scope = "master"
    try:
        master = config(args.master)
        strict = enabled(master.get("cluster", {}), "require_compiled_constraints")
        strict |= "constraint_pool" in master
        if args.require_pool and not strict:
            raise Invalid("router_pool_policy_missing")
        budgets(master, size(args.max_template_bytes) if args.max_template_bytes is not None else None)
        hosts = 0
        for i, path in enumerate([args.master, *args.gateway]):
            scope = f"gateway[{i}]" if i else "master"
            cfg = config(path) if i else master
            gateway = cfg.get("gateway", {})
            worker = enabled(gateway, "enabled", True) and enabled(gateway, "with_preprocess", True)
            hosts += worker
            check_pool(cfg, strict and worker, args.check_local_commands)
        membership = table(master.get("management", {})).get("membership", {})
        named_only = args.require_named or not enabled(membership, "allow_dynamic_join", True)
        roles = master.get("roles", {})
        allowed = set(roles.get("nodes", {}))
        for group in roles.get("groups", []):
            members = group.get("members", [])
            if not isinstance(members, list):
                raise Invalid("invalid_group_members")
            for member in members:
                name = table(member).get("node")
                if name is not None:
                    if not isinstance(name, str):
                        raise Invalid("invalid_member_identity")
                    allowed.add(name)
        names = set()
        for is_worker, nodes in ((False, args.node), (True, args.worker)):
            for item in nodes:
                scope = f"node[{len(names)}]"
                name, sep, path = item.partition("=")
                if not sep or not name.strip() or name.strip() != name:
                    raise Invalid("invalid_identity")
                if name in names:
                    raise Invalid("duplicate_identity")
                names.add(name)
                cfg = config(Path(path))
                identity = table(cfg.get("node", {}))
                if named_only and name not in allowed:
                    raise Invalid("unknown_node_identity")
                if identity.get("name") != name:
                    if args.template_names:
                        print("WARN", scope, "verify_rendered_identity")
                    elif identity.get("name") in (None, ""):
                        print("WARN", scope, "verify_implicit_host_identity")
                    else:
                        raise Invalid("identity_mismatch")
                lifecycle = table(identity.get("lifecycle", {}))
                if lifecycle.get("on_sigterm", "graceful_shutdown") == "graceful_shutdown":
                    print("WARN", scope, "verify_supervisor_on_clean_exit")
                override = master.get("roles", {}).get("nodes", {}).get(name, {})
                worker = enabled(override, "with_preprocess") or is_worker
                hosts += worker
                check_pool(cfg, strict and worker, args.check_local_commands)
        if args.require_pool and not hosts:
            raise Invalid("no_preprocessor_in_inventory")
        if args.require_pacing:
            scope = "pacing"
            check_pacing()
        if args.cuda_bin:
            scope = "cuda"
            check_cuda(args.cuda_bin)
    except Invalid as error:
        print("FAIL", scope, error, file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, RecursionError, OverflowError):
        # Parser errors and paths may contain private launch parameters.
        print("FAIL", scope, "unreadable_or_invalid_input", file=sys.stderr)
        return 1
    print(f"PASS nodes={len(names)} preprocessors={hosts} strict_pool={strict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
