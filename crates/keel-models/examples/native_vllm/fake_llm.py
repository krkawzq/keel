"""Exercise both SDK adapters over real IPC with CPU-only native API doubles."""

import sys
from types import SimpleNamespace

from keel_engine.cli import main


class FakeLLM:
    def __init__(self, args):
        assert args.nnodes == 2 and args.node_rank == 0
        assert args.tensor_parallel_size == args.pipeline_parallel_size == 2
        self.scopes = {}
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=args.max_model_len,
                max_logprobs=0,
                get_vocab_size=lambda: 128,
            ),
        )

    async def generate(self, prompt, params, request_id, *, priority):
        scope = prompt["cache_salt"]
        assert scope
        token = self.scopes.setdefault(scope, len(self.scopes) + 1)
        result = SimpleNamespace(index=0, token_ids=[token], finish_reason="length")
        yield SimpleNamespace(request_id=request_id, outputs=[result], finished=True)

    async def abort(self, request_id):
        pass

    def shutdown(self):
        pass


class FakeSglang:
    def __init__(self, **kwargs):
        assert kwargs["tp_size"] == kwargs["pp_size"] == kwargs["nnodes"] == 2
        assert kwargs["node_rank"] == 0 and kwargs["skip_tokenizer_init"]
        self.tokenizer_manager = self
        self.scopes = {}
        self.model_config = SimpleNamespace(vocab_size=128, context_len=4096)

    async def generate_request(self, req):
        assert req.extra_key
        token = self.scopes.setdefault(req.extra_key, len(self.scopes) + 1)
        yield dict(output_ids=[token], meta_info=dict(finish_reason="length"))

    def shutdown(self):
        pass


class GenerateReqInput(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


sys.modules["sglang"] = SimpleNamespace(Engine=FakeSglang)
sys.modules["sglang.srt.managers.io_struct"] = SimpleNamespace(
    GenerateReqInput=GenerateReqInput
)
sys.modules["vllm.engine.arg_utils"] = SimpleNamespace(AsyncEngineArgs=SimpleNamespace)
sys.modules["vllm.v1.engine.async_llm"] = SimpleNamespace(
    AsyncLLM=SimpleNamespace(from_engine_args=FakeLLM)
)
sys.modules["vllm.sampling_params"] = SimpleNamespace(
    RequestOutputKind=SimpleNamespace(DELTA="delta"), SamplingParams=SimpleNamespace
)
raise SystemExit(main())
