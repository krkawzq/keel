# SPDX-License-Identifier: Apache-2.0
import os
import re
from pathlib import Path

import pytest

from vllm.keel.models.deepseek_v41.contract import (
    FRONTIER_RESTORE_BYTES,
    FRONTIER_RESTORE_DIGEST,
)


@pytest.mark.requires_keel_repo
def test_frontier_header_matches_restore_contract():
    root = os.getenv("KEEL_REPO_ROOT")
    keel_root = Path(root) if root else Path(__file__).resolve().parents[4]
    hdr_path = (
        keel_root / "crates" / "keel-models" / "include" / "keel_deepseek_v41_ext.h"
    )
    if not root and not hdr_path.is_file():
        pytest.skip("Set KEEL_REPO_ROOT to check the Rust contract header")
    assert hdr_path.is_file(), f"Missing DEEPSEEK_V41 contract header: {hdr_path}"
    text = hdr_path.read_text(encoding="utf-8")
    m_dig = re.search(
        r'KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST\s+\\?\s*"([0-9a-f]{64})"', text
    )
    m_sz = re.search(r"KEEL_DEEPSEEK_V41_FRONTIER_RESTORE_BYTES\s+(\d+)u", text)
    assert m_dig and m_dig.group(1) == FRONTIER_RESTORE_DIGEST
    assert m_sz and int(m_sz.group(1)) == FRONTIER_RESTORE_BYTES
