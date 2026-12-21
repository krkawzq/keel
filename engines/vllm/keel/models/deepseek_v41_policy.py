# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 worker settings available before loading model code."""

import os

from vllm.keel.runtime.extensions import StepExtension, descriptor
from vllm.keel.runtime.worker_gc import idle_gc_enabled

ENGRAM = StepExtension(
    descriptor(
        "vendor.deepseek_v41.engram",
        "step",
        64,
        "<8I4Q:format,buffer,generation,layers,cols,dim,tokens,reserved,rows,bytes,mask,bytes",
    ),
    pipelined_safe=True,
)


def worker_gc_enabled() -> bool:
    return idle_gc_enabled(os.getenv("KEEL_DEEPSEEK_V41_IDLE_GC", "1"))
