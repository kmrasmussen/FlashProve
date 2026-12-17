"""End-to-End Agentic Verifiable Inference Benchmark Harness (Milestone 5.5).

Reusable across:
- CPU Reference / Live Lean M3.2b Prover (`LeanToyBackend`)
- Paper #1 Milestone 6 CUDA `cp_prove` / `cp_verify` (`FlashProveCUDABackend`)
- Paper #2 Real `vLLM` + `KV-Prove` Green Contexts (`VLLMGreenCtxBackend`)
"""

from .tokenizer import (
    PolicySpan,
    TokenWithOffset,
    TokenizerBase,
    DeterministicTokenizer,
    SimulatedBPETokenizer,
    tag_tool_call_spans,
    is_valid_partition,
    extract_tool_calls,
    try_load_hf_tokenizer,
)
from .tools import (
    InputReceipt,
    SandboxedToolExecutor,
    sign_input_receipt,
    verify_input_receipt,
    canonical_json_bytes,
    blake2b_digest,
)
from .backends import (
    SessionConfig,
    SessionHandle,
    TurnResult,
    VerifiableBackend,
    LeanToyBackend,
    FlashProveCUDABackend,
    VLLMGreenCtxBackend,
)
from .agent_runner import (
    AgentTurnSpec,
    TurnTelemetry,
    SessionResult,
    AgentRunner,
    build_default_5turn_scenario,
    format_telemetry_table,
)

__all__ = [
    "PolicySpan",
    "TokenWithOffset",
    "TokenizerBase",
    "DeterministicTokenizer",
    "SimulatedBPETokenizer",
    "tag_tool_call_spans",
    "is_valid_partition",
    "extract_tool_calls",
    "try_load_hf_tokenizer",
    "InputReceipt",
    "SandboxedToolExecutor",
    "sign_input_receipt",
    "verify_input_receipt",
    "canonical_json_bytes",
    "blake2b_digest",
    "SessionConfig",
    "SessionHandle",
    "TurnResult",
    "VerifiableBackend",
    "LeanToyBackend",
    "FlashProveCUDABackend",
    "VLLMGreenCtxBackend",
    "AgentTurnSpec",
    "TurnTelemetry",
    "SessionResult",
    "AgentRunner",
    "build_default_5turn_scenario",
    "format_telemetry_table",
]
