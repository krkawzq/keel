# SPDX-License-Identifier: Apache-2.0
"""Exercise wheel and checkout loading with deliberately reversed timestamps."""

import os
from pathlib import Path

from vllm.keel.ipc import shm_ring


def test_installed_ipc_is_immutable(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    site.mkdir()
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setattr(shm_ring.sysconfig, "get_path", lambda name: str(site))
    builds = []

    def compile_lib(src: Path, dest: Path):
        builds.append(dest)
        return dest

    for directory in (site, tmp_path):
        src = directory / "lib.c"
        so = directory / "lib.so"
        src.write_bytes(b"code")
        so.write_bytes(b"library")
        os.utime(so, (1, 1))
        assert shm_ring._resolve_native(src, so, ".so", compile_lib) == so
        if directory == site:
            assert not builds
            so.unlink()
            dest = shm_ring._resolve_native(src, so, ".so", compile_lib)
            assert dest.is_relative_to(cache)
            assert builds.pop() == dest
        else:
            assert builds == [so]
