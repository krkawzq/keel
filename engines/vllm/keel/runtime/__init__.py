# SPDX-License-Identifier: Apache-2.0
"""Keel engine runtime: base interface, slot table, slave coordinator, and TP worker proxy."""


def __getattr__(name):
    from importlib import import_module

    modules = {
        "EngineCoordinator": "coordinator",
        "SlaveConn": "coordinator",
        "SlaveListener": "coordinator",
        "SlotState": "slot_table",
        "SlotTable": "slot_table",
        "TpEngineProxy": "tp_worker",
    }
    if name not in __all__:
        raise AttributeError(name)
    return getattr(
        import_module("." + modules.get(name, "engine_base"), __name__), name
    )


__all__ = [
    "AttachedKvPool",
    "EngineCoordinator",
    "ExtCallError",
    "KeelModelEngine",
    "SlaveConn",
    "SlaveListener",
    "SlotState",
    "SlotTable",
    "TpEngineProxy",
]
