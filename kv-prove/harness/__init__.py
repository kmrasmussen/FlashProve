"""End-to-End Agentic Verifiable Inference Benchmark Harness (Milestone 5.5).

Reusable across:
- CPU Reference / Live Lean M3.2b Prover (`LeanToyBackend`)
- Paper #1 Milestone 6 CUDA `cp_prove` / `cp_verify` (`FlashProveCUDABackend`)
- Paper #2 Real `vLLM` + `KV-Prove` Green Contexts (`VLLMGreenCtxBackend`)
"""

from .crypto_pq_sig import (
    PQ_SIG_SCHEME_NAME,
    PQKeypair,
    SignatureScheme,
    PQHashSignatureScheme,
    DEFAULT_PQ_SCHEME,
    generate_pq_keypair,
    pq_public_key_from_private,
    pq_sign_hex,
    pq_verify_hex,
)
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
    ProviderManifest,
    InputReceipt,
    SandboxedToolExecutor,
    compute_config_hash,
    sign_provider_manifest,
    verify_provider_manifest,
    sign_input_receipt,
    verify_input_receipt,
    verify_input_receipt_pq_signature,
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
    audit_session_bundle,
    build_default_5turn_scenario,
    format_telemetry_table,
)

__all__ = [
    "PQ_SIG_SCHEME_NAME",
    "PQKeypair",
    "SignatureScheme",
    "PQHashSignatureScheme",
    "DEFAULT_PQ_SCHEME",
    "generate_pq_keypair",
    "pq_public_key_from_private",
    "pq_sign_hex",
    "pq_verify_hex",
    "PolicySpan",
    "TokenWithOffset",
    "TokenizerBase",
    "DeterministicTokenizer",
    "SimulatedBPETokenizer",
    "tag_tool_call_spans",
    "is_valid_partition",
    "extract_tool_calls",
    "try_load_hf_tokenizer",
    "ProviderManifest",
    "InputReceipt",
    "SandboxedToolExecutor",
    "compute_config_hash",
    "sign_provider_manifest",
    "verify_provider_manifest",
    "sign_input_receipt",
    "verify_input_receipt",
    "verify_input_receipt_pq_signature",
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
    "audit_session_bundle",
    "build_default_5turn_scenario",
    "format_telemetry_table",
]
