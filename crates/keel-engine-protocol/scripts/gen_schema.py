#!/usr/bin/env python3
"""Generate C, Rust, and Python wire constants and layouts from schema/core_v1.json.

Usage:
    python3 gen_schema.py [--vllm-root /path/to/vllm] [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PRIMITIVE_INFO: dict[str, tuple[int, int, str]] = {
    "u8": (1, 1, "uint8_t"),
    "i8": (1, 1, "int8_t"),
    "u16": (2, 2, "uint16_t"),
    "i16": (2, 2, "int16_t"),
    "u32": (4, 4, "uint32_t"),
    "i32": (4, 4, "int32_t"),
    "u64": (8, 8, "uint64_t"),
    "i64": (8, 8, "int64_t"),
    "f32": (4, 4, "float"),
    "f64": (8, 8, "double"),
}

ARRAY_RE = re.compile(r"^([a-z0-9_]+)\[(\d+)\]$")


def parse_int_or_hex(v: Any) -> int:
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.startswith("0x"):
        return int(v, 16)
    raise ValueError(f"cannot parse int constant: {v!r}")


def resolve_type(
    ty: str, struct_layouts: dict[str, tuple[int, int, list[tuple[str, str, int, int]]]]
) -> tuple[int, int, str, int | None]:
    """Return (size, align, c_base_type, array_len_or_none)."""
    m = ARRAY_RE.match(ty)
    if m:
        elem_ty, count_s = m.group(1), m.group(2)
        count = int(count_s)
        esize, ealign, ec_type, nested = resolve_type(elem_ty, struct_layouts)
        if nested is not None:
            raise ValueError(f"nested arrays unsupported: {ty}")
        return esize * count, ealign, ec_type, count
    if ty in PRIMITIVE_INFO:
        sz, al, c_ty = PRIMITIVE_INFO[ty]
        return sz, al, c_ty, None
    if ty in struct_layouts:
        sz, al, _ = struct_layouts[ty]
        return sz, al, f"{ty}_t", None
    raise ValueError(f"unknown field type: {ty}")


def compute_struct_layouts(
    structs: list[dict[str, Any]],
) -> dict[str, tuple[int, int, list[tuple[str, str, int, int]]]]:
    """Compute (size, align, [(field_name, field_ty, offset, size)]) enforcing zero implicit padding."""
    layouts: dict[str, tuple[int, int, list[tuple[str, str, int, int]]]] = {}
    for st in structs:
        name = st["name"]
        offset = 0
        max_align = 1
        fields_out: list[tuple[str, str, int, int]] = []
        for fname, fty in st["fields"]:
            fsize, falign, _, _ = resolve_type(fty, layouts)
            if offset % falign != 0:
                raise ValueError(
                    f"struct {name}: field {fname} ({fty}) at offset {offset} "
                    f"is not aligned to {falign} (would introduce implicit padding)"
                )
            fields_out.append((fname, fty, offset, fsize))
            offset += fsize
            max_align = max(max_align, falign)
        if offset % max_align != 0:
            raise ValueError(
                f"struct {name}: total size {offset} is not a multiple of struct align {max_align} "
                "(would introduce trailing implicit padding)"
            )
        layouts[name] = (offset, max_align, fields_out)
    return layouts


def std_ext_digest(ext: dict[str, Any]) -> str:
    canonical = json.dumps(ext, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def render_c_header(
    schema: dict[str, Any],
    digest: str,
    layouts: dict[str, tuple[int, int, list[tuple[str, str, int, int]]]],
) -> str:
    lines: list[str] = [
        "/*",
        " * GENERATED FILE — DO NOT EDIT DIRECTLY.",
        " * Source: crates/keel-engine-protocol/schema/core_v1.json",
        f" * Core schema SHA-256: {digest}",
        " *",
        " * Attach once per session with both data_wait flags armed. Service",
        " * control under backpressure and consume events during draining shutdown.",
        " * Step, auxiliary and transfer submissions share increasing tickets.",
        " * Return one status per operation and one result per member in order,",
        " * including faults, with the submitted slot index and generation.",
        " */",
        "",
        "#ifndef KEEL_ENGINE_IPC_H",
        "#define KEEL_ENGINE_IPC_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        f'#define KEEL_CORE_SCHEMA_DIGEST "{digest}"',
        f"#define KEEL_ENGINE_PROTOCOL_VERSION {schema['protocol_version']}u",
        "",
    ]

    for k, v in schema["constants"].items():
        if k == "ENGINE_FD_ENV":
            lines.append(f'#define KEEL_{k} "{v}"')
        elif isinstance(v, str) and v.startswith("0x"):
            lines.append(f"#define KEEL_{k} {v}ULL")
        else:
            iv = int(v)
            suffix = "ULL" if iv > 0xFFFFFFFF else "u"
            lines.append(f"#define KEEL_{k} {iv}{suffix}")
    lines.append("")

    lines.append("/* Shared ring message family tags (odd = Node->Engine, even = Engine->Node). */")
    for k, v in schema["ring_tags"].items():
        lines.append(f"#define KEEL_RING_TAG_{k} {int(v)}u")
    lines.append("")

    for enum_name, entries in schema["enums"].items():
        prefix = enum_name.upper()
        lines.append(f"/* Enum: {enum_name} */")
        for k, v in entries.items():
            lines.append(f"#define KEEL_{prefix}_{k} {int(v)}u")
        lines.append("")

    lines.append("/* Page write receipt op_index encoding: UINT32_MAX - kind_id. */")
    lines.append("#define KEEL_PAGE_WRITE_OP(kind) (UINT32_MAX - (uint32_t)(kind))")
    lines.append("")

    for st in schema["structs"]:
        name = st["name"]
        doc = st.get("doc", "")
        size, _align, fields_out = layouts[name]
        lines.append(f"/* {doc} ({size} bytes) */")
        lines.append(f"typedef struct {name} {{")
        for fname, fty, _off, _fsz in fields_out:
            _, _, c_ty, arr_len = resolve_type(fty, layouts)
            if arr_len is not None:
                lines.append(f"    {c_ty} {fname}[{arr_len}];")
            else:
                lines.append(f"    {c_ty} {fname};")
        lines.append(f"}} {name}_t;")
        lines.append(f"#define {name.upper()}_BYTES {size}u")
        lines.append("")

    lines.append("#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L")
    for st in schema["structs"]:
        name = st["name"]
        size, _align, fields_out = layouts[name]
        lines.append(
            f'_Static_assert(sizeof({name}_t) == {size}, "sizeof({name}_t) must be {size}");'
        )
        for fname, _fty, off, _fsz in fields_out:
            lines.append(
                f'_Static_assert(offsetof({name}_t, {fname}) == {off}, '
                f'"offsetof({name}_t, {fname}) must be {off}");'
            )
    lines.append("#endif")
    lines.append("")
    lines.append("#ifdef __cplusplus")
    lines.append("}")
    lines.append("#endif")
    lines.append("")
    lines.append("#endif /* KEEL_ENGINE_IPC_H */")
    lines.append("")
    return "\n".join(lines)


def render_rust_constants(
    schema: dict[str, Any],
    digest: str,
    layouts: dict[str, tuple[int, int, list[tuple[str, str, int, int]]]],
) -> str:
    lines: list[str] = [
        "//! GENERATED FILE — DO NOT EDIT DIRECTLY.",
        "//! Source: `crates/keel-engine-protocol/schema/core_v1.json`",
        f"//! Core schema SHA-256: `{digest}`",
        "",
        f'pub const CORE_SCHEMA_NAME: &str = "{schema["schema_name"]}";',
        "pub const CORE_SCHEMA_DIGEST: &str =",
        f'    "{digest}";',
        f"pub const PROTOCOL_VERSION: u32 = {schema['protocol_version']};",
        "",
    ]

    for k, v in schema["constants"].items():
        if k == "ENGINE_FD_ENV":
            lines.append(f'pub const {k}: &str = "{v}";')
        elif isinstance(v, str) and v.startswith("0x"):
            lines.append(f"pub const {k}: u64 = {v};")
        else:
            iv = int(v)
            if k in ("CTRL_FD_MARKER",):
                lines.append(f"pub const {k}: u8 = {iv};")
            elif k in ("CTRL_MAX_FDS", "CTRL_KIND_REQUEST", "CTRL_KIND_REPLY", "EXT_FLAG_REQUIRED"):
                lines.append(f"pub const {k}: u16 = {iv};")
            elif k in ("MIN_RING_CAPACITY", "MAX_RING_CAPACITY"):
                lines.append(f"pub const {k}: usize = {iv};")
            elif k in (
                "CTRL_HDR_BYTES",
                "CTRL_MAX_BODY_BYTES",
                "CTRL_MAX_TOMBSTONES",
                "RING_REC_HDR_BYTES",
                "RING_ALIGN",
                "SHM_HDR_BYTES",
                "RING_CTL_BYTES",
                "EXT_HDR_BYTES",
                "EXT_ALIGN",
            ):
                lines.append(f"pub const {k}: usize = {iv};")
            else:
                lines.append(f"pub const {k}: u32 = {iv};")
    lines.append("")

    lines.append("pub mod ring_tags {")
    for k, v in schema["ring_tags"].items():
        lines.append(f"    pub const {k}: u16 = {int(v)};")
    lines.append("}")
    lines.append("")

    for enum_name, entries in schema["enums"].items():
        lines.append(f"pub mod {enum_name}_wire {{")
        max_val = max(int(v) for v in entries.values())
        if enum_name in ("exec_mode", "cache_event_flags"):
            ty = "u16"
        elif enum_name in (
            "slot_op",
            "member_flags",
            "restore_flags",
            "save_flags",
            "continuation_flags",
            "cancel_reason",
            "aux_done_flags",
            "fault_code",
        ):
            ty = "u16" if enum_name == "slot_op" else "u32"
        elif max_val <= 255:
            ty = "u8"
        else:
            ty = "u32"
        for k, v in entries.items():
            lines.append(f"    pub const {k}: {ty} = {int(v)};")
        lines.append("}")
        lines.append("")

    lines.append("pub mod wire_sizes {")
    for st in schema["structs"]:
        name = st["name"]
        size, _align, _ = layouts[name]
        lines.append(f"    pub const {name.upper()}: usize = {size};")
    lines.append("}")
    lines.append("")

    lines.append("#[derive(Debug, Clone, Copy, PartialEq, Eq)]")
    lines.append("pub struct StdExtensionDef {")
    lines.append("    pub namespace: &'static str,")
    lines.append("    pub name: &'static str,")
    lines.append("    pub scope: &'static str,")
    lines.append("    pub direction: &'static str,")
    lines.append("    pub cardinality: &'static str,")
    lines.append("    pub required: bool,")
    lines.append("    pub max_bytes: u32,")
    lines.append("    pub digest: &'static str,")
    lines.append("}")
    lines.append("")
    lines.append("pub const STD_EXTENSIONS: &[StdExtensionDef] = &[")
    for ext in schema["std_extensions"]:
        ed = std_ext_digest(ext)
        req_s = "true" if ext["required"] else "false"
        lines.append("    StdExtensionDef {")
        lines.append(f'        namespace: "{ext["namespace"]}",')
        lines.append(f'        name: "{ext["name"]}",')
        lines.append(f'        scope: "{ext["scope"]}",')
        lines.append(f'        direction: "{ext["direction"]}",')
        lines.append(f'        cardinality: "{ext["cardinality"]}",')
        lines.append(f"        required: {req_s},")
        lines.append(f"        max_bytes: {int(ext['max_bytes'])},")
        lines.append(f'        digest: "{ed}",')
        lines.append("    },")
    lines.append("];")
    lines.append("")

    for ext in schema["std_extensions"]:
        ed = std_ext_digest(ext)
        const_name = f"STD_DIGEST_{ext['name'].upper()}_{ext['scope'].upper()}"
        lines.append(f"pub const {const_name}: &str =")
        lines.append(f'    "{ed}";')
    lines.append("")
    return "\n".join(lines)


def render_python_constants(
    schema: dict[str, Any],
    digest: str,
    layouts: dict[str, tuple[int, int, list[tuple[str, str, int, int]]]],
) -> str:
    lines: list[str] = [
        "# SPDX-License-Identifier: Apache-2.0",
        '"""GENERATED FILE — DO NOT EDIT DIRECTLY.',
        "",
        "Source: crates/keel-engine-protocol/schema/core_v1.json",
        f"Core schema SHA-256: {digest}",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f'CORE_SCHEMA_NAME = "{schema["schema_name"]}"',
        f'CORE_SCHEMA_DIGEST = "{digest}"',
        f"PROTOCOL_VERSION = {schema['protocol_version']}",
        "",
    ]

    for k, v in schema["constants"].items():
        if k == "ENGINE_FD_ENV":
            lines.append(f'{k} = "{v}"')
        elif isinstance(v, str) and v.startswith("0x"):
            lines.append(f"{k} = {v}")
        else:
            lines.append(f"{k} = {int(v)}")
    lines.append("")

    for k, v in schema["ring_tags"].items():
        lines.append(f"RING_TAG_{k} = {int(v)}")
    lines.append("")

    for enum_name, entries in schema["enums"].items():
        prefix = enum_name.upper()
        for k, v in entries.items():
            lines.append(f"{prefix}_{k} = {int(v)}")
        lines.append("")

    for st in schema["structs"]:
        name = st["name"]
        size, _align, _ = layouts[name]
        lines.append(f"{name.upper()}_BYTES = {size}")
    lines.append("")

    lines.append("STD_EXTENSIONS: tuple[dict[str, object], ...] = (")
    for ext in schema["std_extensions"]:
        ed = std_ext_digest(ext)
        lines.append(
            "    {"
            f'"namespace": "{ext["namespace"]}", '
            f'"name": "{ext["name"]}", '
            f'"scope": "{ext["scope"]}", '
            f'"direction": "{ext["direction"]}", '
            f'"cardinality": "{ext["cardinality"]}", '
            f'"required": {bool(ext["required"])}, '
            f'"max_bytes": {int(ext["max_bytes"])}, '
            f'"digest": "{ed}"'
            "},"
        )
    lines.append(")")
    lines.append("")

    for ext in schema["std_extensions"]:
        ed = std_ext_digest(ext)
        const_name = f"STD_DIGEST_{ext['name'].upper()}_{ext['scope'].upper()}"
        lines.append(f'{const_name} = "{ed}"')
    lines.append("")
    return "\n".join(lines)


def write_or_check(path: Path, content: str, check: bool) -> bool:
    if check:
        if not path.is_file():
            print(f"MISSING: {path}", file=sys.stderr)
            return False
        if path.read_bytes() != content.encode("utf-8"):
            print(f"DRIFT: {path}", file=sys.stderr)
            return False
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vllm-root",
        type=Path,
        default=None,
        help="Path to a vLLM checkout root containing vllm/keel/ipc/schema_constants.py",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files match schema without modifying them",
    )
    args = parser.parse_args()

    crate_root = Path(__file__).resolve().parent.parent
    schema_path = crate_root / "schema" / "core_v1.json"
    raw_bytes = schema_path.read_bytes()
    if b"\r\n" in raw_bytes:
        print("ERROR: schema/core_v1.json must use LF line endings", file=sys.stderr)
        return 1
    digest = hashlib.sha256(raw_bytes).hexdigest()
    schema = json.loads(raw_bytes.decode("utf-8"))
    layouts = compute_struct_layouts(schema["structs"])

    c_out = crate_root / "include" / "keel_engine_ipc.h"
    rs_out = crate_root / "src" / "schema_constants.rs"

    ok = True
    ok &= write_or_check(c_out, render_c_header(schema, digest, layouts), args.check)
    ok &= write_or_check(rs_out, render_rust_constants(schema, digest, layouts), args.check)
    sdk_out = crate_root.parents[1] / "python" / "keel_engine" / "ipc" / "schema_constants.py"
    python_constants = render_python_constants(schema, digest, layouts)
    ok &= write_or_check(sdk_out, python_constants, args.check)

    embedded_vllm_out = (
        crate_root.parents[1]
        / "engines"
        / "vllm"
        / "keel"
        / "ipc"
        / "schema_constants.py"
    )
    if embedded_vllm_out.parent.is_dir():
        ok &= write_or_check(embedded_vllm_out, python_constants, args.check)

    if args.vllm_root is not None:
        py_out = args.vllm_root / "vllm" / "keel" / "ipc" / "schema_constants.py"
        ok &= write_or_check(py_out, python_constants, args.check)

    if not ok:
        return 1
    print(f"OK schema={schema['schema_name']} digest={digest} structs={len(layouts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
