# SPDX-License-Identifier: Apache-2.0
"""Select Keel tests by device and tensor parallelism before pytest applies -m."""

from pathlib import Path

import pytest

_ROOT = Path(__file__).parent


def pytest_itemcollected(item: pytest.Item) -> None:
    if not item.path.is_relative_to(_ROOT):
        return
    params = getattr(getattr(item, "callspec", None), "params", {})
    device = str(params.get("device", ""))
    if device.startswith("cuda") or params.get("native") is True:
        item.add_marker(pytest.mark.gpu)
    if item.get_closest_marker("gpu") is None:
        item.add_marker(pytest.mark.cpu)
    else:
        for key in ("tp", "tp_size", "world_size", "exchange"):
            width = params.get(key)
            if width in (4, 8):
                item.add_marker(getattr(pytest.mark, f"tp{width}"))
