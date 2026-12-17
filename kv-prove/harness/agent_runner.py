#!/usr/bin/env python3
"""Pre-Action Gated Multi-Turn Verifiable Agent Loop & Telemetry Emitter.

Executes a complete 5-turn realistic tool-calling agent scenario:
  1. Tokenize prompt / tool output -> `external_tokens` (after verifying `InputReceipt`
     for Turn t > 0).
  2. Generate model output & tag `<tool_call>...</tool_call>` spans as `.exact` (`cap = 0`)
     vs. prose `.clippedGap` (`cap = 1`).
  3. **Pre-Action Cryptographic Gate:** Prove & verify Turn `t` BEFORE any tool executes!
  4. If verification fails or returns `refusedEmpty`: **PHYSICALLY BLOCK** tool execution
     and keep `SessionState` unchanged!
  5. If verified: execute real sandboxed tool, sign `InputReceipt`, and chain into Turn `t+1`.
  6. Accumulate `session_bundle.json` and emit exact per-turn telemetry JSON & table.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.backends import (
    LeanToyBackend,
    SessionConfig,
    SessionHandle,
    TurnResult,
    VerifiableBackend,
)
from harness.crypto_pq_sig import PQ_SIG_SCHEME_NAME
from harness.tokenizer import (
    DeterministicTokenizer,
    PolicySpan,
    TokenizerBase,
    extract_tool_calls,
    is_valid_partition,
    tag_tool_call_spans,
)
from harness.tools import (
    InputReceipt,
    ProviderManifest,
    SandboxedToolExecutor,
    canonical_json_bytes,
    hash_result_bytes,
    hash_tool_args,
    verify_input_receipt,
    verify_input_receipt_pq_signature,
    verify_provider_manifest,
)


@dataclass
class AgentTurnSpec:
    """Scripted or callback-driven specification for one turn of an agent scenario."""

    turn_idx: int
    description: str
    # Produces the model output text given `(external_text, prev_tool_result)`
    output_generator: Callable[[str, Optional[dict[str, Any]]], str]
    tamper_exact_span: bool = False
    tampered_output_text: Optional[str] = None


@dataclass
class TurnTelemetry:
    """Per-turn benchmark & cryptographic telemetry."""

    turn_idx: int
    description: str
    input_toks: int
    output_toks: int
    decode_ms: float
    tok_per_s: float
    prove_ms: float
    verify_ms: float
    post_answer_wait_ms: float
    tool_ms: float
    proof_bytes: int
    verdict: str
    verdict_accepted: bool
    gate_blocked: bool
    tool_executed: bool
    tool_name: Optional[str]
    receipt_verified: Optional[bool]
    turn_seal: str
    trace_root: str
    new_kv_root: str
    policy_spans: list[dict[str, Any]] = field(default_factory=list)
    tool_args: Optional[dict[str, Any]] = None
    tool_result: Optional[dict[str, Any]] = None
    receipt: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "description": self.description,
            "input_toks": self.input_toks,
            "output_toks": self.output_toks,
            "decode_ms": self.decode_ms,
            "tok_per_s": self.tok_per_s,
            "prove_ms": self.prove_ms,
            "verify_ms": self.verify_ms,
            "post_answer_wait_ms": self.post_answer_wait_ms,
            "tool_ms": self.tool_ms,
            "proof_bytes": self.proof_bytes,
            "verdict": self.verdict,
            "verdict_accepted": self.verdict_accepted,
            "gate_blocked": self.gate_blocked,
            "tool_executed": self.tool_executed,
            "tool_name": self.tool_name,
            "receipt_verified": self.receipt_verified,
            "turn_seal": self.turn_seal,
            "trace_root": self.trace_root,
            "new_kv_root": self.new_kv_root,
            "policy_spans": self.policy_spans,
            "tool_args": self.tool_args,
            "tool_result": self.tool_result,
            "receipt": self.receipt,
        }


@dataclass
class SessionResult:
    """Complete outcome + proof bundle of an end-to-end verifiable agent session."""

    session_id: str
    backend_name: str
    completed: bool
    aborted: bool
    abort_reason: str
    turns_verified: int
    total_proof_bytes: int
    tool_executions: int
    initial_state: dict[str, Any]
    final_state: dict[str, Any]
    telemetry: list[TurnTelemetry]
    receipts: list[dict[str, Any]]
    provider_manifest: Optional[dict[str, Any]] = None
    provider_handshake_verified: bool = False
    receipt_auth_mode: str = "blake2b_mac"
    bundle_path: Optional[str] = None

    def to_bundle_dict(self) -> dict[str, Any]:
        return {
            "schema": "kv-prove-session-bundle-v1",
            "session_id": self.session_id,
            "backend_name": self.backend_name,
            "completed": self.completed,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "turns_verified": self.turns_verified,
            "total_proof_bytes": self.total_proof_bytes,
            "tool_executions": self.tool_executions,
            "provider_handshake_verified": self.provider_handshake_verified,
            "provider_manifest": self.provider_manifest,
            "receipt_auth_mode": self.receipt_auth_mode,
            "initial_state": self.initial_state,
            "final_state": self.final_state,
            "telemetry": [t.to_dict() for t in self.telemetry],
            "receipts": self.receipts,
        }


def seed_default_sandbox(sandbox_dir: Path) -> None:
    """Create deterministic sandbox documents for the 5-turn financial reserve scenario."""
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    (sandbox_dir / "budget_q4.txt").write_text(
        "# Q4 Infrastructure Allocation\n"
        "Q4_BUDGET=48000\n"
        "RESERVE_RATE=0.15\n"
        "OWNER=infra-ops\n",
        encoding="utf-8",
    )
    (sandbox_dir / "policy.txt").write_text(
        "All reserve allocations must be stored in kv_store under q4_reserve_usd\n"
        "and audited via kv_store_get before committing q4_commit_status.\n",
        encoding="utf-8",
    )


def build_default_5turn_scenario() -> tuple[str, list[AgentTurnSpec]]:
    """Build a realistic 5-turn tool-calling agent scenario.

    Turns:
      0. Search sandbox docs for `Q4_BUDGET` (`file_search`)
      1. Compute 15% reserve (`calculator`)
      2. Persist computed reserve (`kv_store_put`)
      3. Audit stored reserve (`kv_store_get`)
      4. Irreversible commit action (`kv_store_put` of `q4_commit_status`)
    """
    initial_prompt = (
        "Find Q4_BUDGET in the sandbox files, compute the 15% reserve, store it under "
        "q4_reserve_usd, verify the stored value, and record the final approval commit."
    )

    def turn0_out(_ext: str, _prev: Optional[dict[str, Any]]) -> str:
        return (
            "I will first search the sandbox files for the Q4_BUDGET figure. "
            '<tool_call>{"tool": "file_search", "args": {"query": "Q4_BUDGET"}}</tool_call>'
        )

    def turn1_out(_ext: str, prev: Optional[dict[str, Any]]) -> str:
        budget_val = "48000"
        if prev and prev.get("matches"):
            text = str(prev["matches"][0]["text"])
            if "=" in text:
                budget_val = text.split("=", 1)[1].strip()
        return (
            f"Found Q4_BUDGET={budget_val}. Now computing the 15% reserve via calculator. "
            f'<tool_call>{{"tool": "calculator", "args": {{"expr": "{budget_val} * 0.15"}}}}</tool_call>'
        )

    def turn2_out(_ext: str, prev: Optional[dict[str, Any]]) -> str:
        reserve = str(prev["result"]) if prev and "result" in prev else "7200.0"
        return (
            f"The 15% reserve is {reserve} USD. Storing this value in the sandbox KV store. "
            f'<tool_call>{{"tool": "kv_store_put", "args": {{"key": "q4_reserve_usd", "val": "{reserve}"}}}}</tool_call>'
        )

    def turn3_out(_ext: str, _prev: Optional[dict[str, Any]]) -> str:
        return (
            "Verifying the persisted reserve value from the KV store before final commit. "
            '<tool_call>{"tool": "kv_store_get", "args": {"key": "q4_reserve_usd"}}</tool_call>'
        )

    def turn4_out(_ext: str, prev: Optional[dict[str, Any]]) -> str:
        audited = str(prev.get("val", "7200.0")) if prev else "7200.0"
        return (
            f"Audit confirmed q4_reserve_usd={audited}. Executing irreversible commit action. "
            f'<tool_call>{{"tool": "kv_store_put", "args": {{"key": "q4_commit_status", "val": "APPROVED:{audited}"}}}}</tool_call>'
        )

    turns = [
        AgentTurnSpec(0, "Search sandbox for Q4_BUDGET", turn0_out),
        AgentTurnSpec(1, "Compute 15% reserve via calculator", turn1_out),
        AgentTurnSpec(2, "Persist q4_reserve_usd in KV store", turn2_out),
        AgentTurnSpec(3, "Audit q4_reserve_usd via KV lookup", turn3_out),
        AgentTurnSpec(4, "Irreversible approval commit", turn4_out),
    ]
    return initial_prompt, turns


class AgentRunner:
    """Orchestrates the Pre-Action Cryptographically Gated Multi-Turn Agent Loop."""

    def __init__(
        self,
        backend: VerifiableBackend,
        tool_executor: SandboxedToolExecutor,
        tokenizer: Optional[TokenizerBase] = None,
        config: Optional[SessionConfig] = None,
        *,
        trusted_provider_pubkey_hex: Optional[str] = None,
        trusted_tool_pubkey_hex: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.tool_executor = tool_executor
        self.tokenizer = tokenizer if tokenizer is not None else DeterministicTokenizer()
        self.config = config if config is not None else SessionConfig()
        self.trusted_provider_pubkey_hex = trusted_provider_pubkey_hex
        self.trusted_tool_pubkey_hex = trusted_tool_pubkey_hex

    def run_session(
        self,
        initial_prompt: str,
        turn_specs: Sequence[AgentTurnSpec],
        *,
        bundle_out_path: Optional[Path | str] = None,
        receipt_tamper_hook: Optional[
            Callable[[int, InputReceipt, bytes], tuple[InputReceipt, bytes]]
        ] = None,
        manifest_tamper_hook: Optional[
            Callable[[ProviderManifest], ProviderManifest]
        ] = None,
    ) -> SessionResult:
        """Execute a full multi-turn verifiable agent session.

        Security gates:
          - **Outset Handshake (BEFORE Turn 0)**: verifies the post-quantum signed
            `ProviderManifest` against `handle.weight_root` (`C_M`) and the client's
            trusted provider public key. Aborts immediately before any inference or tool
            call if forged or mismatched.
          - **Pre-Action Cryptographic Gate**: every tool call is strictly gated by ZK
            proof verification BEFORE `tool_executor.execute(...)` is invoked.
          - **InputReceipt Gate**: every tool output fed into Turn `t+1` is strictly gated
            by `verify_input_receipt(...)` (`pq_hash_sig` or `blake2b_mac`) BEFORE Turn `t+1`.
        """
        handle: SessionHandle = self.backend.init_session(self.config)
        initial_state = handle.snapshot()

        telemetry: list[TurnTelemetry] = []
        receipts_log: list[dict[str, Any]] = []

        aborted = False
        abort_reason = ""
        provider_handshake_verified = False

        # --------------------------------------------------------------------
        # Outset Provider Model Commitment Handshake (BEFORE Turn 0!)
        # --------------------------------------------------------------------
        manifest = handle.provider_manifest
        if manifest is not None and manifest_tamper_hook is not None:
            manifest = manifest_tamper_hook(manifest)
            handle.provider_manifest = manifest

        if self.trusted_provider_pubkey_hex is not None:
            if manifest is None:
                aborted = True
                abort_reason = (
                    "Outset ProviderManifest handshake rejected: "
                    "backend did not supply a signed ProviderManifest"
                )
            else:
                ok_m, m_reason = verify_provider_manifest(
                    manifest,
                    expected_weight_root=handle.weight_root,
                    expected_pubkey_hex=self.trusted_provider_pubkey_hex,
                )
                provider_handshake_verified = ok_m
                if not ok_m:
                    aborted = True
                    abort_reason = f"Outset ProviderManifest handshake rejected: {m_reason}"
        elif manifest is not None and handle.weight_root:
            ok_m, m_reason = verify_provider_manifest(
                manifest,
                expected_weight_root=handle.weight_root,
                expected_pubkey_hex=manifest.provider_pubkey_hex,
            )
            provider_handshake_verified = ok_m
            if not ok_m:
                aborted = True
                abort_reason = f"Outset ProviderManifest handshake rejected: {m_reason}"

        if aborted:
            result = SessionResult(
                session_id=handle.session_id,
                backend_name=self.backend.name,
                completed=False,
                aborted=True,
                abort_reason=abort_reason,
                turns_verified=0,
                total_proof_bytes=0,
                tool_executions=self.tool_executor.execution_count,
                initial_state=initial_state,
                final_state=handle.snapshot(),
                telemetry=[],
                receipts=[],
                provider_manifest=manifest.to_dict() if manifest is not None else None,
                provider_handshake_verified=False,
                receipt_auth_mode=self.tool_executor.auth_mode,
            )
            if bundle_out_path is not None:
                out_path = Path(bundle_out_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    json.dumps(result.to_bundle_dict(), indent=2) + "\n", encoding="utf-8"
                )
                result.bundle_path = str(out_path)
            return result

        current_ext_text = initial_prompt
        prev_tool_result: Optional[dict[str, Any]] = None
        pending_receipt: Optional[InputReceipt] = None
        pending_result_bytes: Optional[bytes] = None
        pending_tool_call: Optional[dict[str, Any]] = None
        pending_turn_id: Optional[int] = None
        pending_turn_seal: Optional[str] = None

        expected_tool_pk = self.trusted_tool_pubkey_hex or (
            self.tool_executor.pq_pubkey_hex
            if self.tool_executor.auth_mode == PQ_SIG_SCHEME_NAME
            else None
        )

        for spec in turn_specs:
            receipt_verified: Optional[bool] = None

            # ----------------------------------------------------------------
            # Step 0 (Turns t > 0): Verify incoming `InputReceipt` BEFORE Turn t
            # ----------------------------------------------------------------
            if pending_receipt is not None:
                assert pending_result_bytes is not None
                assert pending_tool_call is not None
                assert pending_turn_id is not None
                assert pending_turn_seal is not None

                rcpt_to_check = pending_receipt
                bytes_to_check = pending_result_bytes
                if receipt_tamper_hook is not None:
                    rcpt_to_check, bytes_to_check = receipt_tamper_hook(
                        spec.turn_idx, rcpt_to_check, bytes_to_check
                    )

                ok_rcpt, rcpt_reason = verify_input_receipt(
                    self.tool_executor.mac_key,
                    rcpt_to_check,
                    expected_turn_id=pending_turn_id,
                    expected_prev_turn_seal=pending_turn_seal,
                    expected_tool_name=str(pending_tool_call["tool"]),
                    expected_tool_args=dict(pending_tool_call["args"]),
                    result_bytes=bytes_to_check,
                    expected_pubkey_hex=expected_tool_pk,
                )
                receipt_verified = ok_rcpt
                if not ok_rcpt:
                    aborted = True
                    abort_reason = f"Turn {spec.turn_idx} InputReceipt rejected: {rcpt_reason}"
                    telemetry.append(
                        TurnTelemetry(
                            turn_idx=spec.turn_idx,
                            description=spec.description,
                            input_toks=0,
                            output_toks=0,
                            decode_ms=0.0,
                            tok_per_s=0.0,
                            prove_ms=0.0,
                            verify_ms=0.0,
                            post_answer_wait_ms=0.0,
                            tool_ms=0.0,
                            proof_bytes=0,
                            verdict="receiptRejected",
                            verdict_accepted=False,
                            gate_blocked=True,
                            tool_executed=False,
                            tool_name=None,
                            receipt_verified=False,
                            turn_seal=handle.transcript_seal,
                            trace_root="",
                            new_kv_root="",
                            policy_spans=[],
                        )
                    )
                    break

            # ----------------------------------------------------------------
            # Step 1: Tokenize external input (user prompt or verified tool result)
            # ----------------------------------------------------------------
            ext_tokens_off = self.tokenizer.encode_with_offsets(current_ext_text)
            ext_token_ids = [t.token_id for t in ext_tokens_off]

            # ----------------------------------------------------------------
            # Step 2: Generate output text & tag BPE-safe `<tool_call>` PolicySpans
            # ----------------------------------------------------------------
            output_text = spec.output_generator(current_ext_text, prev_tool_result)
            if spec.tampered_output_text is not None:
                output_text = spec.tampered_output_text

            out_tokens_off = self.tokenizer.encode_with_offsets(output_text)
            policy_spans: list[PolicySpan] = tag_tool_call_spans(
                output_text, out_tokens_off, prose_policy="clippedGap"
            )
            assert is_valid_partition(policy_spans, len(out_tokens_off))

            # ----------------------------------------------------------------
            # Step 3: PRE-ACTION CRYPTOGRAPHIC GATE (Prove & Verify BEFORE tool!)
            # ----------------------------------------------------------------
            pre_state = handle.snapshot()
            turn_res: TurnResult = self.backend.step_turn(
                handle,
                ext_token_ids,
                policy_spans,
                gen_steps=self.config.gen_steps,
                tamper_exact_span=spec.tamper_exact_span,
            )

            out_tok_count = len(out_tokens_off)
            tok_per_s = (
                round(out_tok_count / (turn_res.decode_ms / 1000.0), 2)
                if turn_res.decode_ms > 0
                else 0.0
            )

            if not turn_res.verdict_accepted or turn_res.verdict == "refusedEmpty":
                # PHYSICAL TOOL BLOCK: never invoke `tool_executor.execute`!
                assert handle.turns_verified == pre_state["turns_verified"], (
                    "SessionState turns_verified mutated on rejected turn!"
                )
                assert handle.transcript_seal == pre_state["transcript_seal"], (
                    "SessionState transcript_seal mutated on rejected turn!"
                )
                aborted = True
                abort_reason = (
                    f"Turn {spec.turn_idx} blocked by Pre-Action Cryptographic Gate "
                    f"(verdict={turn_res.verdict}, proof_bytes={turn_res.proof_bytes})"
                )
                telemetry.append(
                    TurnTelemetry(
                        turn_idx=spec.turn_idx,
                        description=spec.description,
                        input_toks=len(ext_token_ids),
                        output_toks=out_tok_count,
                        decode_ms=turn_res.decode_ms,
                        tok_per_s=tok_per_s,
                        prove_ms=turn_res.prove_ms,
                        verify_ms=turn_res.verify_ms,
                        post_answer_wait_ms=turn_res.post_answer_wait_ms,
                        tool_ms=0.0,
                        proof_bytes=turn_res.proof_bytes,
                        verdict=turn_res.verdict,
                        verdict_accepted=False,
                        gate_blocked=True,
                        tool_executed=False,
                        tool_name=None,
                        receipt_verified=receipt_verified,
                        turn_seal=turn_res.turn_seal,
                        trace_root=turn_res.trace_root,
                        new_kv_root=turn_res.new_kv_root,
                        policy_spans=[sp.to_dict() for sp in policy_spans],
                    )
                )
                break

            # ----------------------------------------------------------------
            # Step 4: Verified! Extract `<tool_call>`, execute sandboxed tool, sign Receipt
            # ----------------------------------------------------------------
            calls = extract_tool_calls(output_text)
            tool_ms = 0.0
            tool_executed = False
            tool_name: Optional[str] = None
            tool_args_dict: Optional[dict[str, Any]] = None
            tool_result_dict: Optional[dict[str, Any]] = None
            receipt_dict: Optional[dict[str, Any]] = None

            if calls:
                call = calls[0]
                tool_name = str(call["tool"])
                tool_args = dict(call["args"])
                tool_args_dict = tool_args
                result_dict, result_bytes, receipt, tool_ms = self.tool_executor.execute(
                    tool_name,
                    tool_args,
                    turn_id=spec.turn_idx,
                    prev_turn_seal=turn_res.turn_seal,
                )
                tool_executed = True
                tool_result_dict = result_dict
                receipt_dict = receipt.to_dict()
                receipts_log.append(receipt_dict)

                # Chain verified tool output + signed receipt into Turn t+1
                prev_tool_result = result_dict
                current_ext_text = (
                    f"<tool_result tool=\"{tool_name}\">"
                    f"{result_bytes.decode('utf-8')}"
                    "</tool_result>"
                )
                pending_receipt = receipt
                pending_result_bytes = result_bytes
                pending_tool_call = call
                pending_turn_id = spec.turn_idx
                pending_turn_seal = turn_res.turn_seal
            else:
                prev_tool_result = None
                pending_receipt = None
                pending_result_bytes = None
                pending_tool_call = None

            telemetry.append(
                TurnTelemetry(
                    turn_idx=spec.turn_idx,
                    description=spec.description,
                    input_toks=len(ext_token_ids),
                    output_toks=out_tok_count,
                    decode_ms=turn_res.decode_ms,
                    tok_per_s=tok_per_s,
                    prove_ms=turn_res.prove_ms,
                    verify_ms=turn_res.verify_ms,
                    post_answer_wait_ms=turn_res.post_answer_wait_ms,
                    tool_ms=tool_ms,
                    proof_bytes=turn_res.proof_bytes,
                    verdict=turn_res.verdict,
                    verdict_accepted=True,
                    gate_blocked=False,
                    tool_executed=tool_executed,
                    tool_name=tool_name,
                    receipt_verified=receipt_verified,
                    turn_seal=turn_res.turn_seal,
                    trace_root=turn_res.trace_root,
                    new_kv_root=turn_res.new_kv_root,
                    policy_spans=[sp.to_dict() for sp in policy_spans],
                    tool_args=tool_args_dict,
                    tool_result=tool_result_dict,
                    receipt=receipt_dict,
                )
            )

        result = SessionResult(
            session_id=handle.session_id,
            backend_name=self.backend.name,
            completed=not aborted and len(telemetry) == len(turn_specs),
            aborted=aborted,
            abort_reason=abort_reason,
            turns_verified=handle.turns_verified,
            total_proof_bytes=sum(t.proof_bytes for t in telemetry),
            tool_executions=self.tool_executor.execution_count,
            initial_state=initial_state,
            final_state=handle.snapshot(),
            telemetry=telemetry,
            receipts=receipts_log,
            provider_manifest=(
                handle.provider_manifest.to_dict()
                if handle.provider_manifest is not None
                else None
            ),
            provider_handshake_verified=provider_handshake_verified,
            receipt_auth_mode=self.tool_executor.auth_mode,
        )

        if bundle_out_path is not None:
            out_path = Path(bundle_out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(result.to_bundle_dict(), indent=2) + "\n", encoding="utf-8"
            )
            result.bundle_path = str(out_path)

        return result


def audit_session_bundle(
    bundle_dict: dict[str, Any],
    trusted_provider_pubkey: str,
    trusted_tool_pubkey: str,
) -> tuple[bool, str]:
    """Standalone third-party offline auditor for `session_bundle.json` using ONLY public keys.

    Requires zero private keys, zero shared MAC secrets, and zero live prover access.
    Verifies:
      1. Post-quantum `ProviderManifest` signature against `trusted_provider_pubkey` and
         `final_state.weight_root` (`C_M`), plus zero weight-root drift across the session.
      2. `receipt_auth_mode == "pq_hash_sig"` (third-party auditable PQ public-key mode).
      3. Every `InputReceipt` in `bundle_dict["receipts"]`:
         - Bound to the matching verified turn's `turn_seal` (`prev_turn_seal`)
         - Bound to `tool_name`, `args_hash`, and `result_hash` from turn telemetry
         - Valid post-quantum `pq_hash_sig` signature under `trusted_tool_pubkey`
    """
    if bundle_dict.get("schema") != "kv-prove-session-bundle-v1":
        return (False, f"unsupported bundle schema: {bundle_dict.get('schema')!r}")

    manifest_raw = bundle_dict.get("provider_manifest")
    if not isinstance(manifest_raw, dict):
        return (False, "bundle missing provider_manifest")

    initial_state = bundle_dict.get("initial_state") or {}
    final_state = bundle_dict.get("final_state") or {}
    init_weight_root = str(initial_state.get("weight_root", ""))
    final_weight_root = str(final_state.get("weight_root", ""))
    if not final_weight_root:
        return (False, "bundle final_state missing weight_root (C_M)")
    if init_weight_root and init_weight_root != final_weight_root:
        return (False, "weight_root (C_M) drifted between initial_state and final_state")

    try:
        manifest = ProviderManifest.from_dict(manifest_raw)
    except (KeyError, TypeError, ValueError) as exc:
        return (False, f"malformed provider_manifest: {exc}")

    ok_manifest, manifest_reason = verify_provider_manifest(
        manifest,
        expected_weight_root=final_weight_root,
        expected_pubkey_hex=trusted_provider_pubkey,
    )
    if not ok_manifest:
        return (False, f"provider_manifest audit failed: {manifest_reason}")

    receipt_auth_mode = str(bundle_dict.get("receipt_auth_mode", ""))
    if receipt_auth_mode != PQ_SIG_SCHEME_NAME:
        return (
            False,
            f"receipt_auth_mode={receipt_auth_mode!r} is not third-party auditable; "
            f"expected {PQ_SIG_SCHEME_NAME!r}",
        )

    telemetry_by_turn: dict[int, dict[str, Any]] = {}
    for entry in bundle_dict.get("telemetry", []):
        telemetry_by_turn[int(entry["turn_idx"])] = entry

    receipts_raw = bundle_dict.get("receipts", [])
    for idx, r_dict in enumerate(receipts_raw):
        try:
            receipt = InputReceipt.from_dict(r_dict)
        except (KeyError, TypeError, ValueError) as exc:
            return (False, f"receipt[{idx}] malformed: {exc}")

        t_entry = telemetry_by_turn.get(receipt.turn_id)
        if t_entry is None:
            return (False, f"receipt[{idx}] references missing telemetry turn_id={receipt.turn_id}")
        if not bool(t_entry.get("verdict_accepted", False)):
            return (False, f"receipt[{idx}] attached to unverified turn {receipt.turn_id}")

        expected_seal = str(t_entry.get("turn_seal", ""))
        if receipt.prev_turn_seal != expected_seal:
            return (
                False,
                f"receipt[{idx}] prev_turn_seal does not match Turn {receipt.turn_id} turn_seal",
            )

        expected_tool = str(t_entry.get("tool_name", ""))
        if receipt.tool_name != expected_tool:
            return (
                False,
                f"receipt[{idx}] tool_name={receipt.tool_name!r} != telemetry {expected_tool!r}",
            )

        if t_entry.get("tool_args") is not None:
            expected_args_hash = hash_tool_args(expected_tool, dict(t_entry["tool_args"]))
            if receipt.args_hash != expected_args_hash:
                return (
                    False,
                    f"receipt[{idx}] args_hash mismatch against Turn {receipt.turn_id} tool_args",
                )

        if t_entry.get("tool_result") is not None:
            expected_res_hash = hash_result_bytes(canonical_json_bytes(t_entry["tool_result"]))
            if receipt.result_hash != expected_res_hash:
                return (
                    False,
                    f"receipt[{idx}] result_hash mismatch against Turn {receipt.turn_id} tool_result",
                )

        ok_sig, sig_reason = verify_input_receipt_pq_signature(
            receipt, expected_pubkey_hex=trusted_tool_pubkey
        )
        if not ok_sig:
            return (False, f"receipt[{idx}] (turn {receipt.turn_id}) signature audit failed: {sig_reason}")

    return (
        True,
        f"ok: audited pq_hash_sig ProviderManifest (C_M={final_weight_root[:12]}...) "
        f"+ {len(receipts_raw)} pq_hash_sig InputReceipts offline",
    )


def format_telemetry_table(result: SessionResult) -> str:
    """Render a crisp ASCII/Markdown telemetry table for per-turn benchmark reporting."""
    header = (
        f"| {'Turn':>4} | {'InTok':>5} | {'OutTok':>6} | {'Decode(ms)':>10} | "
        f"{'Tok/s':>8} | {'Prove(ms)':>9} | {'Verify(ms)':>10} | {'Wait(ms)':>8} | "
        f"{'Tool(ms)':>8} | {'Proof(B)':>8} | {'Verdict':>14} | {'Tool':>12} |"
    )
    sep = "|" + "|".join(["-" * (len(col)) for col in header.split("|")[1:-1]]) + "|"
    lines = [header, sep]
    for t in result.telemetry:
        tool_label = t.tool_name if t.tool_executed else ("BLOCKED" if t.gate_blocked else "-")
        lines.append(
            f"| {t.turn_idx:>4} | {t.input_toks:>5} | {t.output_toks:>6} | "
            f"{t.decode_ms:>10.2f} | {t.tok_per_s:>8.1f} | {t.prove_ms:>9.2f} | "
            f"{t.verify_ms:>10.2f} | {t.post_answer_wait_ms:>8.2f} | "
            f"{t.tool_ms:>8.3f} | {t.proof_bytes:>8} | {t.verdict:>14} | {tool_label:>12} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the 5-turn Pre-Action Gated Verifiable Agent Harness."
    )
    parser.add_argument(
        "--mode", choices=["dense", "moe"], default="dense", help="Lean model mode (default: dense)"
    )
    parser.add_argument(
        "--bundle-out",
        default=None,
        help="Optional output path for session_bundle.json (defaults to temp dir)",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="kv_prove_m55_run_") as tmp:
        tmp_path = Path(tmp)
        sandbox = tmp_path / "sandbox"
        seed_default_sandbox(sandbox)

        bundle_path = (
            Path(args.bundle_out) if args.bundle_out else tmp_path / "session_bundle.json"
        )
        backend = LeanToyBackend()
        executor = SandboxedToolExecutor(sandbox)
        runner = AgentRunner(
            backend=backend,
            tool_executor=executor,
            config=SessionConfig(mode=args.mode, policy="mixed"),
        )
        prompt, turns = build_default_5turn_scenario()
        res = runner.run_session(prompt, turns, bundle_out_path=bundle_path)

        print(f"Session ID   : {res.session_id}")
        print(f"Backend      : {res.backend_name}")
        print(f"Completed    : {res.completed} (turns_verified={res.turns_verified})")
        print(f"Tool Execs   : {res.tool_executions}")
        print(f"Total Proof  : {res.total_proof_bytes} B")
        print(f"Final Seal   : {res.final_state['transcript_seal']}")
        print()
        print(format_telemetry_table(res))
        return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
