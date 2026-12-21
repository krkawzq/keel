# SPDX-License-Identifier: Apache-2.0
"""Environment settings shared by the runtime and its IPC transports."""

import os


def env_str(name: str, default: str = "") -> str:
    """Treat missing and whitespace-only values as unspecified."""
    return os.environ.get(name, "").strip() or default


def parse_bool(value: str) -> bool:
    match value.strip().lower():
        case "1" | "true" | "yes" | "on":
            return True
        case "0" | "false" | "no" | "off":
            return False
        case _:
            raise ValueError(f"invalid boolean value {value!r}")


def env_bool(name: str, default: bool | str = False) -> bool:
    raw = env_str(name)
    if not raw:
        if isinstance(default, bool):
            return default
        raw = default
    try:
        return parse_bool(raw)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


def env_int(name: str, default: int = 0) -> int:
    raw = env_str(name)
    return int(raw) if raw else default


def env_float(name: str, default: float = 0.0) -> float:
    raw = env_str(name)
    return float(raw) if raw else default
