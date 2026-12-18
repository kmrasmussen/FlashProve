#!/usr/bin/env python3
"""OpenAI-Compatible Verifiable Inference HTTP Server (Milestone 5.6).

FastAPI + Pydantic v2 + Uvicorn implementation with automatic OpenAPI docs at `/docs`.
100% wire-compatible with standard out-of-the-box OpenAI SDKs (`openai` Python SDK,
Vercel AI SDK `@ai-sdk/openai`) while layering post-quantum verifiable inference:

Endpoints:
  - `GET  /.well-known/kv-prove/ca-cert`
      Returns the provider's Root-CA-signed `ProviderCert`.
  - `GET  /.well-known/kv-prove/models/{model_id}`
      Returns `ProviderCert` + provider-signed `ModelManifest` (`weight_merkle_root`,
      `policy_hash`, `provider_signature`).
  - `POST /v1/chat/completions`
      Accepts standard OpenAI Chat Completions JSON + optional additive `kv_prove` object
      (`{ session_id, prev_kv_hash, pos_offset }`).
      Returns standard OpenAI `chat.completion` JSON (`id`, `object`, `created`, `model`,
      `choices[0].message.tool_calls`, `usage`) + additive top-level `kv_prove` object
      (`{ session_id, turn_idx, weight_merkle_root, kv_in_hash, kv_out_hash, pos_offset,
      turn_seal, proof_id, proof_url, proof_bytes, prove_ms, receipt }`) AND response
      headers `X-KV-Prove-Proof-URL`, `X-KV-Prove-Turn-Hash`, `X-KV-Prove-Session-Id`,
      `X-KV-Prove-Weight-Root`.
  - `GET  /v1/kv-prove/proofs/{proof_id}`
      Serves the proof blob (JSON/binary) for local client verification.
  - `GET  /docs` & `GET /openapi.json`
      Interactive OpenAPI / Swagger UI documentation for all typed Pydantic schemas.
"""

from __future__ import annotations

import argparse
import hmac
import json
import re
import socket
import struct
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

import uvicorn
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.backends import (
    LeanToyBackend,
    SessionConfig,
    SessionHandle,
    _compress_tokens_for_toy_vocab,
)
from harness.crypto_pq_sig import PQ_SIG_SCHEME_NAME, pq_sign_hex, pq_verify_hex
from harness.pq_pki import (
    ModelManifest,
    ProviderCert,
    ProviderIdentity,
    RootCA,
    compute_policy_hash,
)
from harness.tokenizer import DeterministicTokenizer, extract_tool_calls, tag_tool_call_spans
from harness.tools import blake2b_digest, canonical_json_bytes

DOMAIN_HTTP_RESPONSE = b"KVProve/Wire/HTTPResponse/v1"
DOMAIN_WIRE_RECEIPT = b"KVProve/Wire/TurnReceipt/PQ/v1"
DOMAIN_PROOF_BLOB = b"KVProve/Wire/ProofBlob/v1"


# ============================================================================
# Wire Commitment & Post-Quantum Turn Receipt Helpers
# ============================================================================


def compute_response_hash(model_id: str, assistant_message: dict[str, Any]) -> str:
    """32-byte BLAKE2b hex digest binding `model_id`, `content`, and `tool_calls`."""
    canonical_msg = {
        "model_id": model_id,
        "role": str(assistant_message.get("role", "assistant")),
        "content": assistant_message.get("content", ""),
        "tool_calls": assistant_message.get("tool_calls") or [],
    }
    return blake2b_digest(DOMAIN_HTTP_RESPONSE, canonical_json_bytes(canonical_msg)).hex()


def compute_proof_blob_hash(proof_bytes: bytes) -> str:
    """32-byte BLAKE2b hex digest of raw proof bytes served at `proof_url`."""
    return blake2b_digest(DOMAIN_PROOF_BLOB, proof_bytes).hex()


@dataclass(frozen=True)
class WireTurnReceipt:
    """Post-quantum provider-signed receipt binding an HTTP completion turn to its proof."""

    session_id: str
    turn_idx: int
    model_id: str
    weight_merkle_root: str
    kv_in_hash: str
    kv_out_hash: str
    pos_offset: int
    turn_seal: str
    response_hash: str
    proof_id: str
    proof_blob_hash: str
    provider_id: str
    provider_signature: str
    sig_scheme: str = PQ_SIG_SCHEME_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_idx": self.turn_idx,
            "model_id": self.model_id,
            "weight_merkle_root": self.weight_merkle_root,
            "kv_in_hash": self.kv_in_hash,
            "kv_out_hash": self.kv_out_hash,
            "pos_offset": self.pos_offset,
            "turn_seal": self.turn_seal,
            "response_hash": self.response_hash,
            "proof_id": self.proof_id,
            "proof_blob_hash": self.proof_blob_hash,
            "provider_id": self.provider_id,
            "provider_signature": self.provider_signature,
            "sig_scheme": self.sig_scheme,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WireTurnReceipt":
        return cls(
            session_id=str(d["session_id"]),
            turn_idx=int(d["turn_idx"]),
            model_id=str(d["model_id"]),
            weight_merkle_root=str(d["weight_merkle_root"]),
            kv_in_hash=str(d["kv_in_hash"]),
            kv_out_hash=str(d["kv_out_hash"]),
            pos_offset=int(d["pos_offset"]),
            turn_seal=str(d["turn_seal"]),
            response_hash=str(d["response_hash"]),
            proof_id=str(d["proof_id"]),
            proof_blob_hash=str(d["proof_blob_hash"]),
            provider_id=str(d["provider_id"]),
            provider_signature=str(d["provider_signature"]),
            sig_scheme=str(d.get("sig_scheme", PQ_SIG_SCHEME_NAME)),
        )


def _wire_receipt_signing_message(
    *,
    session_id: str,
    turn_idx: int,
    model_id: str,
    weight_merkle_root: str,
    kv_in_hash: str,
    kv_out_hash: str,
    pos_offset: int,
    turn_seal: str,
    response_hash: str,
    proof_id: str,
    proof_blob_hash: str,
    provider_id: str,
    sig_scheme: str = PQ_SIG_SCHEME_NAME,
) -> bytes:
    payload = canonical_json_bytes(
        {
            "session_id": session_id,
            "turn_idx": turn_idx,
            "model_id": model_id,
            "weight_merkle_root": weight_merkle_root.lower(),
            "kv_in_hash": kv_in_hash.lower(),
            "kv_out_hash": kv_out_hash.lower(),
            "pos_offset": pos_offset,
            "turn_seal": turn_seal.lower(),
            "response_hash": response_hash.lower(),
            "proof_id": proof_id,
            "proof_blob_hash": proof_blob_hash.lower(),
            "provider_id": provider_id,
            "sig_scheme": sig_scheme,
        }
    )
    return struct.pack("<Q", len(DOMAIN_WIRE_RECEIPT)) + DOMAIN_WIRE_RECEIPT + payload


def sign_wire_turn_receipt(
    provider: ProviderIdentity,
    *,
    session_id: str,
    turn_idx: int,
    model_id: str,
    weight_merkle_root: str,
    kv_in_hash: str,
    kv_out_hash: str,
    pos_offset: int,
    turn_seal: str,
    response_hash: str,
    proof_id: str,
    proof_blob_hash: str,
) -> WireTurnReceipt:
    msg = _wire_receipt_signing_message(
        session_id=session_id,
        turn_idx=turn_idx,
        model_id=model_id,
        weight_merkle_root=weight_merkle_root,
        kv_in_hash=kv_in_hash,
        kv_out_hash=kv_out_hash,
        pos_offset=pos_offset,
        turn_seal=turn_seal,
        response_hash=response_hash,
        proof_id=proof_id,
        proof_blob_hash=proof_blob_hash,
        provider_id=provider.provider_id,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )
    sig_hex = pq_sign_hex(provider.private_key_hex, msg, leaf_idx=provider.next_leaf_idx())
    return WireTurnReceipt(
        session_id=session_id,
        turn_idx=turn_idx,
        model_id=model_id,
        weight_merkle_root=weight_merkle_root.lower(),
        kv_in_hash=kv_in_hash.lower(),
        kv_out_hash=kv_out_hash.lower(),
        pos_offset=pos_offset,
        turn_seal=turn_seal.lower(),
        response_hash=response_hash.lower(),
        proof_id=proof_id,
        proof_blob_hash=proof_blob_hash.lower(),
        provider_id=provider.provider_id,
        provider_signature=sig_hex,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )


def verify_wire_turn_receipt(
    receipt: WireTurnReceipt,
    provider_cert: ProviderCert,
    *,
    expected_session_id: str,
    expected_turn_idx: int,
    expected_model_id: str,
    expected_weight_merkle_root: str,
    expected_kv_in_hash: str,
    expected_kv_out_hash: str,
    expected_response_hash: str,
    expected_proof_blob_hash: str,
) -> tuple[bool, str]:
    """Verify the provider's PQ signature and all field bindings on a `WireTurnReceipt`."""
    if receipt.sig_scheme != PQ_SIG_SCHEME_NAME:
        return (False, f"unsupported receipt sig_scheme {receipt.sig_scheme!r}")
    if receipt.provider_id != provider_cert.provider_id:
        return (
            False,
            f"receipt provider_id mismatch: {receipt.provider_id!r} != {provider_cert.provider_id!r}",
        )
    if receipt.session_id != expected_session_id:
        return (False, f"receipt session_id mismatch: {receipt.session_id!r} != {expected_session_id!r}")
    if receipt.turn_idx != expected_turn_idx:
        return (False, f"receipt turn_idx mismatch: {receipt.turn_idx} != {expected_turn_idx}")
    if receipt.model_id != expected_model_id:
        return (False, f"receipt model_id mismatch: {receipt.model_id!r} != {expected_model_id!r}")
    if not hmac.compare_digest(receipt.weight_merkle_root.lower(), expected_weight_merkle_root.lower()):
        return (False, "receipt weight_merkle_root mismatch against pinned ModelManifest")
    if not hmac.compare_digest(receipt.kv_in_hash.lower(), expected_kv_in_hash.lower()):
        return (False, "receipt kv_in_hash mismatch against session chain")
    if not hmac.compare_digest(receipt.kv_out_hash.lower(), expected_kv_out_hash.lower()):
        return (False, "receipt kv_out_hash mismatch")
    if not hmac.compare_digest(receipt.response_hash.lower(), expected_response_hash.lower()):
        return (False, "receipt response_hash mismatch: HTTP response or <tool_call> was tampered")
    if not hmac.compare_digest(receipt.proof_blob_hash.lower(), expected_proof_blob_hash.lower()):
        return (False, "receipt proof_blob_hash mismatch: proof bytes at proof_url were tampered")

    msg = _wire_receipt_signing_message(
        session_id=receipt.session_id,
        turn_idx=receipt.turn_idx,
        model_id=receipt.model_id,
        weight_merkle_root=receipt.weight_merkle_root,
        kv_in_hash=receipt.kv_in_hash,
        kv_out_hash=receipt.kv_out_hash,
        pos_offset=receipt.pos_offset,
        turn_seal=receipt.turn_seal,
        response_hash=receipt.response_hash,
        proof_id=receipt.proof_id,
        proof_blob_hash=receipt.proof_blob_hash,
        provider_id=receipt.provider_id,
        sig_scheme=receipt.sig_scheme,
    )
    if not pq_verify_hex(provider_cert.provider_pq_pubkey, msg, receipt.provider_signature):
        return (False, "receipt provider pq_hash_sig verification failed")
    return (True, "ok")


# ============================================================================
# Typed Pydantic v2 Wire Protocol Schemas (OpenAI + OpenRouter + KV-Prove)
# ============================================================================


class ProviderCertSchema(BaseModel):
    """Root-CA-signed post-quantum provider certificate."""

    model_config = ConfigDict(title="ProviderCert")

    ca_id: str
    provider_id: str
    provider_pq_pubkey: str
    valid_from: str
    valid_until: str
    ca_signature: str
    sig_scheme: str = PQ_SIG_SCHEME_NAME


class ModelManifestSchema(BaseModel):
    """Provider-signed model manifest binding model_id to weight_merkle_root (C_M)."""

    model_config = ConfigDict(title="ModelManifest")

    model_id: str
    weight_merkle_root: str
    policy_hash: str
    provider_id: str
    provider_signature: str
    issued_at: str = ""
    sig_scheme: str = PQ_SIG_SCHEME_NAME


class CACertResponse(BaseModel):
    """Response for `GET /.well-known/kv-prove/ca-cert`."""

    ca_id: str
    sig_scheme: str
    provider_cert: ProviderCertSchema


class ModelManifestResponse(BaseModel):
    """Response for `GET /.well-known/kv-prove/models/{model_id}`."""

    provider_cert: ProviderCertSchema
    model_manifest: ModelManifestSchema


class ToolFunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolFunctionCall


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Optional[Any] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None


class KVProveRequestExtension(BaseModel):
    """Additive `kv_prove` request field passed via OpenAI SDK `extra_body={"kv_prove": ...}`."""

    model_config = ConfigDict(extra="allow")

    session_id: Optional[str] = None
    prev_kv_hash: Optional[str] = None
    pos_offset: Optional[int] = None
    tamper_exact_span: bool = False


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible `POST /v1/chat/completions` request with additive `kv_prove` field."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., min_length=1)
    messages: list[ChatMessage] = Field(..., min_length=1)
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    kv_prove: Optional[KVProveRequestExtension] = None


class WireTurnReceiptSchema(BaseModel):
    """Post-quantum provider-signed turn receipt binding response + proof bytes."""

    model_config = ConfigDict(title="WireTurnReceipt")

    session_id: str
    turn_idx: int
    model_id: str
    weight_merkle_root: str
    kv_in_hash: str
    kv_out_hash: str
    pos_offset: int
    turn_seal: str
    response_hash: str
    proof_id: str
    proof_blob_hash: str
    provider_id: str
    provider_signature: str
    sig_scheme: str = PQ_SIG_SCHEME_NAME


class KVProveExtension(BaseModel):
    """Additive `kv_prove` response field attached to OpenAI `ChatCompletion` responses."""

    session_id: str
    turn_idx: int
    weight_merkle_root: str
    kv_in_hash: str
    kv_out_hash: str
    pos_offset: int
    next_pos_offset: int
    turn_seal: str
    proof_id: str
    proof_url: str
    proof_bytes: int
    zk_proof_bytes: int
    prove_ms: float
    lean_prove_ms: float
    receipt: WireTurnReceiptSchema


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None
    refusal: Optional[str] = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    logprobs: Optional[Any] = None
    finish_reason: Literal["stop", "tool_calls", "length", "content_filter", "error"] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible `chat.completion` response with additive `kv_prove` metadata."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo
    kv_prove: KVProveExtension


class ErrorDetail(BaseModel):
    """Error payload compatible with both OpenAI SDK and OpenRouter `{code, message, metadata?}`."""

    code: int
    message: str
    type: str = "invalid_request_error"
    metadata: Optional[dict[str, Any]] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str = "ok"
    models: list[str]


# ============================================================================
# Default Deterministic Agentic Responder (for 5-Turn Demo & OpenAI SDK Calls)
# ============================================================================


def default_agentic_responder(
    messages: list[dict[str, Any]],
    turn_idx: int,
    _kv_prove_req: dict[str, Any],
) -> str:
    """Deterministic assistant responder supporting both the 5-turn financial scenario and general prompts."""
    last_msg = messages[-1] if messages else {}
    last_role = str(last_msg.get("role", "user"))
    last_content = str(last_msg.get("content", ""))

    # Detect the 5-turn Q4_BUDGET financial reserve workflow
    first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
    if "Q4_BUDGET" in first_user or "q4_reserve_usd" in first_user:
        if turn_idx == 0:
            return (
                "I will first search the sandbox files for the Q4_BUDGET figure. "
                '<tool_call>{"tool": "file_search", "args": {"query": "Q4_BUDGET"}}</tool_call>'
            )
        if turn_idx == 1:
            m = re.search(r"Q4_BUDGET=(\d+(?:\.\d+)?)", last_content)
            budget_val = m.group(1) if m else "48000"
            return (
                f"Found Q4_BUDGET={budget_val}. Now computing the 15% reserve via calculator. "
                f'<tool_call>{{"tool": "calculator", "args": {{"expr": "{budget_val} * 0.15"}}}}</tool_call>'
            )
        if turn_idx == 2:
            reserve = "7200.0"
            try:
                parsed = json.loads(last_content)
                if isinstance(parsed, dict) and "result" in parsed:
                    reserve = str(parsed["result"])
            except Exception:
                pass
            return (
                f"The 15% reserve is {reserve} USD. Storing this value in the sandbox KV store. "
                f'<tool_call>{{"tool": "kv_store_put", "args": {{"key": "q4_reserve_usd", "val": "{reserve}"}}}}</tool_call>'
            )
        if turn_idx == 3:
            return (
                "Verifying the persisted reserve value from the KV store before final commit. "
                '<tool_call>{"tool": "kv_store_get", "args": {"key": "q4_reserve_usd"}}</tool_call>'
            )
        if turn_idx == 4:
            audited = "7200.0"
            try:
                parsed = json.loads(last_content)
                if isinstance(parsed, dict) and parsed.get("val") is not None:
                    audited = str(parsed["val"])
            except Exception:
                pass
            return (
                f"Audit confirmed q4_reserve_usd={audited}. Executing irreversible commit action. "
                f'<tool_call>{{"tool": "kv_store_put", "args": {{"key": "q4_commit_status", "val": "APPROVED:{audited}"}}}}</tool_call>'
            )
        return "All Q4 reserve workflow steps have been verified and committed."

    # Generic OpenAI SDK / chat prompt fallback
    if last_role == "tool":
        return f"Verified tool result received: {last_content[:120]}"
    return f"Verified response for turn {turn_idx}: {last_content[:120]}"


# ============================================================================
# Server State & Model Registration
# ============================================================================


@dataclass
class RegisteredModel:
    model_id: str
    backend: LeanToyBackend
    config: SessionConfig
    manifest: ModelManifest
    weight_merkle_root: str
    policy_hash: str
    responder: Callable[[list[dict[str, Any]], int, dict[str, Any]], str] = default_agentic_responder


@dataclass
class ServerSession:
    session_id: str
    model_id: str
    handle: SessionHandle
    kv_hash: str
    pos_offset: int = 0
    turn_idx: int = 0


class KVProveServiceState:
    """Thread-safe server state backing `KVProveHTTPServer`."""

    def __init__(
        self,
        provider: ProviderIdentity,
        *,
        cert_override: Optional[ProviderCert] = None,
        manifest_overrides: Optional[dict[str, ModelManifest]] = None,
        response_tamper_hook: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        proof_tamper_hook: Optional[Callable[[str, bytes], bytes]] = None,
    ) -> None:
        if provider.provider_cert is None and cert_override is None:
            raise ValueError("ProviderIdentity must carry a Root-CA-signed provider_cert")
        self.provider = provider
        self.cert_override = cert_override
        self.manifest_overrides: dict[str, ModelManifest] = dict(manifest_overrides or {})
        self.response_tamper_hook = response_tamper_hook
        self.proof_tamper_hook = proof_tamper_hook
        self.tokenizer = DeterministicTokenizer()
        self.models: dict[str, RegisteredModel] = {}
        self.sessions: dict[str, ServerSession] = {}
        self.proofs: dict[str, tuple[bytes, str]] = {}
        self._lock = threading.Lock()

    @property
    def active_provider_cert(self) -> ProviderCert:
        if self.cert_override is not None:
            return self.cert_override
        assert self.provider.provider_cert is not None
        return self.provider.provider_cert

    def register_model(
        self,
        model_id: str,
        backend: LeanToyBackend,
        *,
        config: Optional[SessionConfig] = None,
        responder: Optional[Callable[[list[dict[str, Any]], int, dict[str, Any]], str]] = None,
    ) -> RegisteredModel:
        cfg = config if config is not None else SessionConfig(mode="dense", policy="mixed", num_queries=4)
        probe_handle = backend.init_session(cfg)
        weight_root = probe_handle.weight_root
        policy_hash = compute_policy_hash(
            {
                "mode": cfg.mode,
                "policy": cfg.policy,
                "num_queries": cfg.num_queries,
                "max_positions": cfg.max_positions,
            }
        )
        manifest = self.provider.sign_manifest(
            model_id=model_id,
            weight_merkle_root=weight_root,
            policy_hash=policy_hash,
        )
        reg = RegisteredModel(
            model_id=model_id,
            backend=backend,
            config=cfg,
            manifest=manifest,
            weight_merkle_root=weight_root,
            policy_hash=policy_hash,
            responder=responder if responder is not None else default_agentic_responder,
        )
        with self._lock:
            self.models[model_id] = reg
        return reg

    def get_model_manifest(self, model_id: str) -> Optional[ModelManifest]:
        if model_id in self.manifest_overrides:
            return self.manifest_overrides[model_id]
        reg = self.models.get(model_id)
        return reg.manifest if reg is not None else None

    def handle_chat_completions(self, body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Process `POST /v1/chat/completions` and return `(http_status, json_body, extra_headers)`."""
        model_id = str(body.get("model", ""))
        messages = body.get("messages")
        if not model_id or not isinstance(messages, list) or not messages:
            return (
                HTTPStatus.BAD_REQUEST,
                {"error": {"message": "Request must include non-empty 'model' and 'messages'", "type": "invalid_request_error"}},
                {},
            )

        with self._lock:
            reg = self.models.get(model_id)
            if reg is None:
                return (
                    HTTPStatus.NOT_FOUND,
                    {"error": {"message": f"Unknown model: {model_id!r}", "type": "invalid_request_error"}},
                    {},
                )

            kv_req = body.get("kv_prove")
            if not isinstance(kv_req, dict):
                kv_req = {}

            session_id = str(kv_req.get("session_id") or f"sess-{uuid.uuid4().hex[:12]}")
            session = self.sessions.get(session_id)
            if session is None:
                handle = reg.backend.init_session(reg.config)
                handle.session_id = session_id
                session = ServerSession(
                    session_id=session_id,
                    model_id=model_id,
                    handle=handle,
                    kv_hash=handle.transcript_seal,
                    pos_offset=0,
                    turn_idx=0,
                )
                self.sessions[session_id] = session

            if session.model_id != model_id:
                return (
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": f"Session {session_id!r} is bound to model {session.model_id!r}, not {model_id!r}"}},
                    {},
                )

            req_prev_kv = kv_req.get("prev_kv_hash")
            if req_prev_kv is not None and not hmac.compare_digest(str(req_prev_kv).lower(), session.kv_hash.lower()):
                return (
                    HTTPStatus.CONFLICT,
                    {"error": {"message": "kv_prove.prev_kv_hash does not match server session state"}},
                    {},
                )

            turn_idx = session.turn_idx
            kv_in_hash = session.kv_hash
            prev_turn_seal = session.handle.transcript_seal
            pos_offset = int(kv_req.get("pos_offset", session.pos_offset))
            tamper_exact_span = bool(kv_req.get("tamper_exact_span", False))

            # 1. Generate assistant text + OpenAI-standard `tool_calls`
            assistant_text = reg.responder(messages, turn_idx, kv_req)
            parsed_calls = extract_tool_calls(assistant_text)
            openai_tool_calls: list[dict[str, Any]] = []
            for idx_tc, tc in enumerate(parsed_calls):
                openai_tool_calls.append(
                    {
                        "id": f"call_{session_id[-6:]}_{turn_idx}_{idx_tc}",
                        "type": "function",
                        "function": {
                            "name": str(tc["tool"]),
                            "arguments": json.dumps(tc.get("args", {}), sort_keys=True),
                        },
                    }
                )

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_text,
            }
            if openai_tool_calls:
                assistant_message["tool_calls"] = openai_tool_calls

            # 2. Tokenize input & output, tag `<tool_call>` spans as `.exact`
            latest_input_text = "\n".join(
                f"{m.get('role', '')}:{m.get('content', '')}" for m in messages[-2:]
            )
            prompt_tokens_list = self.tokenizer.encode_with_offsets(latest_input_text)
            output_tokens_list = self.tokenizer.encode_with_offsets(assistant_text)
            policy_spans = tag_tool_call_spans(
                assistant_text, output_tokens_list, prose_policy="clippedGap"
            )

            # Bind response_hash into the external tokens fed to the Lean prover
            response_hash = compute_response_hash(model_id, assistant_message)
            ext_token_ids = [t.token_id for t in prompt_tokens_list] + list(
                bytes.fromhex(response_hash)[:8]
            )

            # Snapshot verified turns before stepping so we can serialize the exact Lean CLI proof payload
            verified_turns_before = list(session.handle.backend_state.get("verified_turns", []))
            toy_ext = _compress_tokens_for_toy_vocab(ext_token_ids, vocab_size=reg.backend.TOY_VOCAB)
            has_clipped = any(sp.policy == "clippedGap" for sp in policy_spans)
            cli_policy = "mixed" if (has_clipped and reg.config.policy == "mixed") else "exact"

            t_backend0 = time.perf_counter()
            turn_result = reg.backend.step_turn(
                session.handle,
                ext_token_ids,
                policy_spans,
                gen_steps=reg.config.gen_steps,
                tamper_exact_span=tamper_exact_span,
            )
            server_backend_ms = round((time.perf_counter() - t_backend0) * 1000.0, 3)

            kv_out_hash = turn_result.new_kv_root or turn_result.turn_seal
            new_pos_offset = pos_offset + len(prompt_tokens_list) + len(output_tokens_list)

            # Build the verifiable proof blob served at `GET /v1/kv-prove/proofs/{proof_id}`
            proof_id = f"prf-{session_id[-8:]}-t{turn_idx}-{uuid.uuid4().hex[:8]}"
            cli_turns_for_proof = verified_turns_before + [
                {"externalInput": toy_ext, "modelOutput": list(turn_result.output_tokens)}
            ]
            proof_obj = {
                "schema": "kv-prove-wire-proof-v1",
                "backend": "lean-cli",
                "proof_id": proof_id,
                "session_id": session_id,
                "turn_idx": turn_idx,
                "model_id": model_id,
                "weight_merkle_root": session.handle.weight_root,
                "kv_in_hash": kv_in_hash,
                "kv_out_hash": kv_out_hash,
                "pos_offset": pos_offset,
                "prev_turn_seal": prev_turn_seal,
                "turn_seal": turn_result.turn_seal,
                "trace_root": turn_result.trace_root,
                "new_kv_root": turn_result.new_kv_root,
                "response_hash": response_hash,
                "policy_spans": [sp.to_dict() for sp in policy_spans],
                "reported_verdict": turn_result.verdict,
                "reported_proof_bytes": turn_result.proof_bytes,
                "cli_request": {
                    "mode": reg.config.mode,
                    "policy": cli_policy,
                    "numQueries": reg.config.num_queries,
                    "maxPositions": reg.config.max_positions,
                    "turns": cli_turns_for_proof,
                },
            }
            proof_bytes = canonical_json_bytes(proof_obj)
            proof_blob_hash = compute_proof_blob_hash(proof_bytes)
            self.proofs[proof_id] = (proof_bytes, "application/json")

            receipt = sign_wire_turn_receipt(
                self.provider,
                session_id=session_id,
                turn_idx=turn_idx,
                model_id=model_id,
                weight_merkle_root=session.handle.weight_root,
                kv_in_hash=kv_in_hash,
                kv_out_hash=kv_out_hash,
                pos_offset=pos_offset,
                turn_seal=turn_result.turn_seal,
                response_hash=response_hash,
                proof_id=proof_id,
                proof_blob_hash=proof_blob_hash,
            )

            # Advance server session state only if accepted
            if turn_result.verdict_accepted:
                session.kv_hash = kv_out_hash
                session.pos_offset = new_pos_offset
                session.turn_idx = turn_idx + 1

            proof_url = f"/v1/kv-prove/proofs/{proof_id}"
            completion_resp: dict[str, Any] = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_message,
                        "logprobs": None,
                        "finish_reason": "tool_calls" if openai_tool_calls else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_tokens_list),
                    "completion_tokens": len(output_tokens_list),
                    "total_tokens": len(prompt_tokens_list) + len(output_tokens_list),
                },
                "kv_prove": {
                    "session_id": session_id,
                    "turn_idx": turn_idx,
                    "weight_merkle_root": session.handle.weight_root,
                    "kv_in_hash": kv_in_hash,
                    "kv_out_hash": kv_out_hash,
                    "pos_offset": pos_offset,
                    "next_pos_offset": new_pos_offset,
                    "turn_seal": turn_result.turn_seal,
                    "proof_id": proof_id,
                    "proof_url": proof_url,
                    "proof_bytes": max(turn_result.proof_bytes, len(proof_bytes)),
                    "zk_proof_bytes": turn_result.proof_bytes,
                    "prove_ms": server_backend_ms,
                    "lean_prove_ms": turn_result.prove_ms,
                    "receipt": receipt.to_dict(),
                },
            }

            # Validate response against typed Pydantic schema before any test tamper hook
            validated = ChatCompletionResponse.model_validate(completion_resp)
            completion_resp = validated.model_dump(exclude_none=True)
            # Keep `logprobs: None` explicitly for strict OpenAI ChatCompletion parity
            completion_resp["choices"][0]["logprobs"] = None

            if self.response_tamper_hook is not None:
                completion_resp = self.response_tamper_hook(completion_resp)

            headers = {
                "X-KV-Prove-Proof-URL": proof_url,
                "X-KV-Prove-Turn-Hash": kv_out_hash,
                "X-KV-Prove-Session-Id": session_id,
                "X-KV-Prove-Weight-Root": session.handle.weight_root,
            }
            return (HTTPStatus.OK, completion_resp, headers)


# ============================================================================
# FastAPI Application & Uvicorn Server
# ============================================================================


def _error_json(status: int, message: str, *, err_type: str = "invalid_request_error") -> JSONResponse:
    payload = ErrorResponse(error=ErrorDetail(code=int(status), message=message, type=err_type))
    return JSONResponse(status_code=int(status), content=payload.model_dump(exclude_none=True))


def create_app(state: KVProveServiceState) -> FastAPI:
    """Create the FastAPI application serving all KV-Prove + OpenAI wire endpoints."""
    app = FastAPI(
        title="KV-Prove Verifiable Inference API",
        version="0.5.6",
        description=(
            "OpenAI-compatible Chat Completions server with post-quantum 2-tier PKI "
            "and verifiable KV-cache inference proofs (Milestone 5.6)."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        expose_headers=[
            "X-KV-Prove-Proof-URL",
            "X-KV-Prove-Turn-Hash",
            "X-KV-Prove-Session-Id",
            "X-KV-Prove-Weight-Root",
        ],
    )

    @app.get(
        "/.well-known/kv-prove/ca-cert",
        response_model=CACertResponse,
        tags=["kv-prove-pki"],
        summary="Fetch Root-CA-signed ProviderCert",
    )
    def get_ca_cert() -> CACertResponse:
        cert = state.active_provider_cert
        return CACertResponse(
            ca_id=cert.ca_id,
            sig_scheme=cert.sig_scheme,
            provider_cert=ProviderCertSchema.model_validate(cert.to_dict()),
        )

    @app.get(
        "/.well-known/kv-prove/models/{model_id:path}",
        response_model=ModelManifestResponse,
        responses={404: {"model": ErrorResponse}},
        tags=["kv-prove-pki"],
        summary="Fetch ProviderCert and signed ModelManifest",
    )
    def get_model_manifest(model_id: str) -> Any:
        manifest = state.get_model_manifest(model_id)
        if manifest is None:
            return _error_json(HTTPStatus.NOT_FOUND, f"Model manifest not found: {model_id!r}")
        return ModelManifestResponse(
            provider_cert=ProviderCertSchema.model_validate(state.active_provider_cert.to_dict()),
            model_manifest=ModelManifestSchema.model_validate(manifest.to_dict()),
        )

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletionResponse,
        responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
        tags=["openai-chat"],
        summary="OpenAI-compatible Chat Completions with KV-Prove attestation",
    )
    def post_chat_completions(request: ChatCompletionRequest) -> JSONResponse:
        status, resp_body, extra_headers = state.handle_chat_completions(
            request.model_dump(exclude_none=True)
        )
        return JSONResponse(
            status_code=int(status),
            content=resp_body,
            headers=extra_headers,
        )

    @app.get(
        "/v1/kv-prove/proofs/{proof_id}",
        responses={404: {"model": ErrorResponse}},
        tags=["kv-prove-proofs"],
        summary="Download verifiable proof blob for a completion turn",
    )
    def get_proof_blob(proof_id: str) -> Response:
        entry = state.proofs.get(proof_id)
        if entry is None:
            return _error_json(HTTPStatus.NOT_FOUND, f"Proof not found: {proof_id!r}")
        raw, ctype = entry
        if state.proof_tamper_hook is not None:
            raw = state.proof_tamper_hook(proof_id, raw)
        return Response(content=raw, media_type=ctype, status_code=int(HTTPStatus.OK))

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["system"],
        summary="Server health and registered models",
    )
    def get_health() -> HealthResponse:
        return HealthResponse(status="ok", models=sorted(state.models.keys()))

    return app


class KVProveHTTPServer:
    """Managed FastAPI + Uvicorn OpenAI-compatible KV-Prove HTTP server (context-manager friendly)."""

    def __init__(
        self,
        state: KVProveServiceState,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.state = state
        self.host = host
        self.app: FastAPI = create_app(state)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, port))
        self._port: int = int(self._socket.getsockname()[1])
        self._config = uvicorn.Config(
            self.app,
            host=host,
            port=self._port,
            log_level="warning",
            access_log=False,
        )
        self._uvicorn_server = uvicorn.Server(self._config)
        # Prevent uvicorn from attempting to install signal handlers in a non-main thread
        self._uvicorn_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: Optional[threading.Thread] = None

    @property
    def server_port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.server_port}"

    def start(self) -> "KVProveHTTPServer":
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._uvicorn_server.run,
                kwargs={"sockets": [self._socket]},
                daemon=True,
                name=f"kv-prove-uvicorn-{self.server_port}",
            )
            self._thread.start()
            deadline = time.monotonic() + 5.0
            while not self._uvicorn_server.started and time.monotonic() < deadline:
                if not self._thread.is_alive():
                    raise RuntimeError("Uvicorn server thread exited prematurely during startup")
                time.sleep(0.01)
            if not self._uvicorn_server.started:
                raise RuntimeError("Timed out waiting for Uvicorn server startup")
        return self

    def stop(self) -> None:
        self._uvicorn_server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        try:
            self._socket.close()
        except OSError:
            pass

    def __enter__(self) -> "KVProveHTTPServer":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the OpenAI-compatible KV-Prove Verifiable Inference FastAPI/Uvicorn Server (M5.6)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--model-id", default="kv-prove-lean-toy-m32b", help="Model ID to serve")
    parser.add_argument("--mode", choices=["dense", "moe"], default="dense")
    parser.add_argument("--policy", choices=["mixed", "exact"], default="mixed")
    parser.add_argument("--cli-bin", default=None, help="Optional path to compiled kv-prove-cli")
    args = parser.parse_args(argv)

    root_ca = RootCA(ca_id="kv-prove-root-ca-v1")
    provider = ProviderIdentity(provider_id="kv-prove-provider-v1")
    provider.provider_cert = root_ca.issue_provider_cert(
        provider_id=provider.provider_id,
        provider_pq_pubkey=provider.pubkey_hex,
    )
    state = KVProveServiceState(provider)
    backend = LeanToyBackend(cli_bin=args.cli_bin, model_id=args.model_id)
    reg = state.register_model(
        args.model_id,
        backend,
        config=SessionConfig(mode=args.mode, policy=args.policy, num_queries=4),
    )

    app = create_app(state)
    base_url = f"http://{args.host}:{args.port}"
    print(f"KV-Prove OpenAI-compatible FastAPI server listening at {base_url}", flush=True)
    print(f"  OpenAPI Docs:       {base_url}/docs", flush=True)
    print(f"  Root CA ID:         {root_ca.ca_id}", flush=True)
    print(f"  Root CA PQ PubKey:  {root_ca.pubkey_hex}", flush=True)
    print(f"  Model ID:           {reg.model_id}", flush=True)
    print(f"  Weight Merkle Root: {reg.weight_merkle_root}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


__all__ = [
    "DOMAIN_HTTP_RESPONSE",
    "DOMAIN_WIRE_RECEIPT",
    "DOMAIN_PROOF_BLOB",
    "compute_response_hash",
    "compute_proof_blob_hash",
    "WireTurnReceipt",
    "sign_wire_turn_receipt",
    "verify_wire_turn_receipt",
    "ProviderCertSchema",
    "ModelManifestSchema",
    "CACertResponse",
    "ModelManifestResponse",
    "ToolFunctionCall",
    "ToolCall",
    "ChatMessage",
    "KVProveRequestExtension",
    "ChatCompletionRequest",
    "WireTurnReceiptSchema",
    "KVProveExtension",
    "ChatCompletionMessage",
    "ChatCompletionChoice",
    "UsageInfo",
    "ChatCompletionResponse",
    "ErrorDetail",
    "ErrorResponse",
    "HealthResponse",
    "default_agentic_responder",
    "RegisteredModel",
    "ServerSession",
    "KVProveServiceState",
    "create_app",
    "KVProveHTTPServer",
]

if __name__ == "__main__":
    raise SystemExit(main())
