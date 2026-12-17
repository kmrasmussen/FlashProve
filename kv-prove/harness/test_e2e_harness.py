#!/usr/bin/env python3
"""Comprehensive End-to-End Test Suite for the Milestone 5.5 Agentic Benchmark Harness.

Zero external dependencies beyond Python 3 stdlib + compiled `kv-prove-cli`.

Tests:
  1. Honest 5-turn real tool-calling agent session via `LeanToyBackend`
  2. Adversarial `<tool_call>` argument tampering -> Pre-Action Gate physically blocks tool
  3. Adversarial `InputReceipt` forgery (result bytes, BLAKE2b MAC, args substitution)
  4. BPE split-token & straddling `<tool_call>` boundary safety test

Run:
    cd kv-prove && lake build kv-prove-cli && python3 harness/test_e2e_harness.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

# Allow running directly as `python3 harness/test_e2e_harness.py` from `kv-prove/`
KV_PROVE_DIR = Path(__file__).resolve().parent.parent
if str(KV_PROVE_DIR) not in sys.path:
    sys.path.insert(0, str(KV_PROVE_DIR))

from harness.agent_runner import (
    AgentRunner,
    AgentTurnSpec,
    build_default_5turn_scenario,
    format_telemetry_table,
    seed_default_sandbox,
)
from harness.backends import (
    FlashProveCUDABackend,
    LeanToyBackend,
    SessionConfig,
    VLLMGreenCtxBackend,
)
from harness.tokenizer import (
    DeterministicTokenizer,
    SimulatedBPETokenizer,
    is_valid_partition,
    tag_tool_call_spans,
)
from harness.tools import InputReceipt, SandboxedToolExecutor, hash_tool_args


def test_1_honest_5turn_session() -> None:
    print("=" * 78)
    print("TEST 1: Honest 5-Turn Real Tool-Calling Agent Session (LeanToyBackend)")
    print("=" * 78)

    with tempfile.TemporaryDirectory(prefix="kv_m55_t1_") as tmp:
        tmp_path = Path(tmp)
        sandbox = tmp_path / "sandbox"
        seed_default_sandbox(sandbox)
        bundle_path = tmp_path / "session_bundle.json"

        backend = LeanToyBackend()
        executor = SandboxedToolExecutor(sandbox)
        runner = AgentRunner(
            backend=backend,
            tool_executor=executor,
            config=SessionConfig(mode="dense", policy="mixed", num_queries=4),
        )

        prompt, turns = build_default_5turn_scenario()
        res = runner.run_session(prompt, turns, bundle_out_path=bundle_path)

        print(format_telemetry_table(res))
        print()

        assert res.completed is True, f"Expected completed=True, abort_reason={res.abort_reason}"
        assert res.aborted is False
        assert res.turns_verified == 5, f"Expected 5 verified turns, got {res.turns_verified}"
        assert executor.execution_count == 5, f"Expected 5 tool executions, got {executor.execution_count}"
        assert len(res.telemetry) == 5
        assert len(res.receipts) == 5

        for idx, t in enumerate(res.telemetry):
            assert t.verdict == "accepted", f"Turn {idx} verdict={t.verdict}"
            assert t.verdict_accepted is True
            assert t.gate_blocked is False
            assert t.tool_executed is True
            assert t.proof_bytes > 0, f"Turn {idx} proof_bytes should be > 0"
            assert t.prove_ms > 0.0
            assert t.verify_ms >= 0.0
            if idx > 0:
                assert t.receipt_verified is True, f"Turn {idx} receipt should be verified"

        # Verify real sandbox side-effects persisted accurately
        kv_data = json.loads((sandbox / "kv_store.json").read_text(encoding="utf-8"))
        assert kv_data["q4_reserve_usd"] == "7200.0", f"Unexpected kv_store: {kv_data}"
        assert kv_data["q4_commit_status"] == "APPROVED:7200.0", f"Unexpected kv_store: {kv_data}"

        # Verify session_bundle.json
        assert bundle_path.is_file()
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        assert bundle["schema"] == "kv-prove-session-bundle-v1"
        assert bundle["turns_verified"] == 5
        assert len(bundle["telemetry"]) == 5
        assert len(bundle["receipts"]) == 5

        # Sanity-check Milestone 6 & Project 2 adapter construction (no GPU required)
        cuda_be = FlashProveCUDABackend(arch="sm_89")
        assert cuda_be.name == "flashprove-cuda-sm_89"
        vllm_be = VLLMGreenCtxBackend(decode_sm_count=40, prove_sm_count=18)
        assert vllm_be.name == "vllm-greenctx-40d-18p"

        print(
            f"[PASS] Test 1: 5/5 turns verified via live Lean kv-prove-cli, "
            f"5/5 real sandbox tools executed, total_proof_bytes={res.total_proof_bytes} B, "
            f"final_seal={res.final_state['transcript_seal'][:16]}..."
        )


def test_2_adversarial_tool_arg_tampering() -> None:
    print("\n" + "=" * 78)
    print("TEST 2: Adversarial <tool_call> Argument Tampering (Physical Tool Block)")
    print("=" * 78)

    with tempfile.TemporaryDirectory(prefix="kv_m55_t2_") as tmp:
        tmp_path = Path(tmp)
        sandbox = tmp_path / "sandbox"
        seed_default_sandbox(sandbox)

        backend = LeanToyBackend()
        executor = SandboxedToolExecutor(sandbox)
        runner = AgentRunner(
            backend=backend,
            tool_executor=executor,
            config=SessionConfig(mode="dense", policy="mixed", num_queries=4),
        )

        # Adversary tampers the `.exact` `<tool_call>` span after generation to inject an
        # unauthorized $999,999 commit!
        tampered_turn = AgentTurnSpec(
            turn_idx=0,
            description="Adversarial tampered irreversible commit",
            output_generator=lambda _ext, _prev: (
                "Committing reserve now. "
                '<tool_call>{"tool": "kv_store_put", "args": {"key": "q4_commit_status", "val": "APPROVED:7200.0"}}</tool_call>'
            ),
            tampered_output_text=(
                "Committing reserve now. "
                '<tool_call>{"tool": "kv_store_put", "args": {"key": "q4_commit_status", "val": "APPROVED:999999.0"}}</tool_call>'
            ),
            tamper_exact_span=True,
        )

        res = runner.run_session("Commit the approved Q4 reserve.", [tampered_turn])
        print(format_telemetry_table(res))
        print()

        assert res.completed is False
        assert res.aborted is True
        assert len(res.telemetry) == 1
        t0 = res.telemetry[0]
        assert t0.verdict == "refusedEmpty", f"Expected refusedEmpty, got {t0.verdict}"
        assert t0.verdict_accepted is False
        assert t0.proof_bytes == 0, f"Expected 0-byte refusal, got {t0.proof_bytes}"
        assert t0.gate_blocked is True
        assert t0.tool_executed is False

        # CRITICAL ASSERTION: tool execution counter MUST stay 0 (physically blocked!)
        assert executor.execution_count == 0, (
            f"SECURITY VIOLATION: tool executed {executor.execution_count} times despite rejection!"
        )
        assert not (sandbox / "kv_store.json").exists(), "Sandbox KV store was modified!"

        # CRITICAL ASSERTION: SessionState MUST remain completely unchanged
        assert res.final_state["turns_verified"] == 0
        assert res.final_state["transcript_seal"] == res.initial_state["transcript_seal"]

        print(
            "[PASS] Test 2: Live Lean verifier rejected tampered <tool_call> "
            "(verdict=refusedEmpty, 0 B), tool_execution_count=0 (PHYSICALLY BLOCKED), "
            "SessionState unchanged!"
        )


def test_3_adversarial_input_receipt_forgery() -> None:
    print("\n" + "=" * 78)
    print("TEST 3: Adversarial InputReceipt Forgery (Result / MAC / Args Binding)")
    print("=" * 78)

    prompt, full_turns = build_default_5turn_scenario()
    two_turns = full_turns[:2]  # Turn 0: file_search -> Turn 1: calculator

    def _run_with_tamper(label: str, tamper_fn) -> None:
        with tempfile.TemporaryDirectory(prefix="kv_m55_t3_") as tmp:
            sandbox = Path(tmp) / "sandbox"
            seed_default_sandbox(sandbox)

            backend = LeanToyBackend()
            executor = SandboxedToolExecutor(sandbox)
            runner = AgentRunner(
                backend=backend,
                tool_executor=executor,
                config=SessionConfig(mode="dense", policy="mixed", num_queries=4),
            )

            res = runner.run_session(prompt, two_turns, receipt_tamper_hook=tamper_fn)
            assert res.completed is False, f"{label}: session should have aborted!"
            assert res.aborted is True
            assert res.turns_verified == 1, f"{label}: Turn 1 should NOT have verified!"
            assert executor.execution_count == 1, (
                f"{label}: Turn 1 tool should NOT have executed! count={executor.execution_count}"
            )
            assert len(res.telemetry) == 2
            t1 = res.telemetry[1]
            assert t1.verdict == "receiptRejected"
            assert t1.receipt_verified is False
            assert t1.gate_blocked is True
            assert t1.tool_executed is False
            print(f"  [PASS] {label}: {res.abort_reason}")

    # Vector A: Tamper tool result bytes (spoofed budget value)
    def tamper_result_bytes(turn_idx: int, rcpt: InputReceipt, raw: bytes):
        if turn_idx == 1:
            spoofed = raw.replace(b"48000", b"99999")
            return rcpt, spoofed
        return rcpt, raw

    # Vector B: Tamper BLAKE2b MAC signature (flip last hex char)
    def tamper_mac(turn_idx: int, rcpt: InputReceipt, raw: bytes):
        if turn_idx == 1:
            flipped = ("0" if rcpt.mac[-1] != "0" else "1")
            return replace(rcpt, mac=rcpt.mac[:-1] + flipped), raw
        return rcpt, raw

    # Vector C: Substitute tool arguments (args-to-previous-turn-output binding check)
    def tamper_args_hash(turn_idx: int, rcpt: InputReceipt, raw: bytes):
        if turn_idx == 1:
            fake_args_hash = hash_tool_args("file_search", {"query": "EVIL_QUERY"})
            return replace(rcpt, args_hash=fake_args_hash), raw
        return rcpt, raw

    _run_with_tamper("Vector A (Tampered Result Bytes)", tamper_result_bytes)
    _run_with_tamper("Vector B (Forged BLAKE2b MAC)   ", tamper_mac)
    _run_with_tamper("Vector C (Args Substitution)    ", tamper_args_hash)
    print("[PASS] Test 3: All 3 InputReceipt forgery vectors rejected before Turn t+1!")


def test_4_bpe_split_token_tool_call_boundary() -> None:
    print("\n" + "=" * 78)
    print("TEST 4: BPE Split-Token & Straddling <tool_call> Boundary Safety")
    print("=" * 78)

    def _token_policy_map(spans, n_tokens: int) -> list[tuple[str, int]]:
        assert is_valid_partition(spans, n_tokens), "PolicySpan partition invalid!"
        per_tok: list[tuple[str, int]] = []
        for sp in spans:
            for _ in range(sp.length):
                per_tok.append((sp.policy, sp.effective_cap))
        assert len(per_tok) == n_tokens
        return per_tok

    # 4a. Split delimiter tokens: `<to`, `ol_`, `call>`, `</to`, `ol_call>`
    text_a = 'Let me calculate <tool_call>{"tool":"calculator","args":{"expr":"2+2"}}</tool_call> now.'
    bpe_split = SimulatedBPETokenizer(
        forced_pieces=["<to", "ol_", "call>", "</to", "ol_call>"]
    )
    toks_a = bpe_split.encode_with_offsets(text_a)
    spans_a = tag_tool_call_spans(text_a, toks_a, prose_policy="clippedGap")
    pol_a = _token_policy_map(spans_a, len(toks_a))

    open_start = text_a.index("<tool_call>")
    close_end = text_a.index("</tool_call>") + len("</tool_call>")
    for tok, (pol, cap) in zip(toks_a, pol_a):
        overlaps = tok.char_start < close_end and tok.char_end > open_start
        if overlaps:
            assert pol == "exact" and cap == 0, (
                f"ESCAPE HATCH: token {tok.text!r} overlapping tool_call tagged {pol} (cap={cap})"
            )
    assert any(t.text == "<to" for t in toks_a), "Expected split token '<to'"
    assert any(t.text == "ol_call>" for t in toks_a), "Expected split token 'ol_call>'"
    print(f"  [PASS] 4a Split delimiters ({len(toks_a)} tokens -> {len(spans_a)} spans, 0 escape)")

    # 4b. Straddling / merged boundary tokens: `Run<tool` and `call>done`
    text_b = 'Run<tool_call>{"tool":"calculator","args":{"expr":"6*7"}}</tool_call>done'
    bpe_straddle = SimulatedBPETokenizer(
        forced_pieces=["Run<tool", "_call>", "</tool_", "call>done"]
    )
    toks_b = bpe_straddle.encode_with_offsets(text_b)
    spans_b = tag_tool_call_spans(text_b, toks_b, prose_policy="clippedGap")
    pol_b = _token_policy_map(spans_b, len(toks_b))

    straddle_texts = {"Run<tool", "_call>", "</tool_", "call>done"}
    found_straddles = set()
    for tok, (pol, cap) in zip(toks_b, pol_b):
        if tok.text in straddle_texts:
            found_straddles.add(tok.text)
            assert pol == "exact" and cap == 0, (
                f"STRADDLE ESCAPE: {tok.text!r} tagged {pol} (cap={cap})"
            )
    assert found_straddles == straddle_texts, f"Missing expected straddle tokens: {found_straddles}"
    # Every token in text_b touches or is inside the tool_call, so entire sequence must be exact
    assert all(pol == "exact" and cap == 0 for pol, cap in pol_b)
    print(f"  [PASS] 4b Straddling boundary tokens ({sorted(found_straddles)}) all exact (cap=0)")

    # 4c. Unclosed `<tool_call>` -> everything from `<tool_call>` to EOF is `.exact` (cap=0)
    text_c = 'Prefix prose <tool_call>{"tool":"kv_store_put","args":{"key":"k","val":"v"}}'
    det_tok = DeterministicTokenizer()
    toks_c = det_tok.encode_with_offsets(text_c)
    spans_c = tag_tool_call_spans(text_c, toks_c, prose_policy="clippedGap")
    pol_c = _token_policy_map(spans_c, len(toks_c))
    cut = text_c.index("<tool_call>")
    for tok, (pol, cap) in zip(toks_c, pol_c):
        if tok.char_end > cut:
            assert pol == "exact" and cap == 0, (
                f"UNCLOSED ESCAPE: {tok.text!r} tagged {pol} (cap={cap})"
            )
    print(f"  [PASS] 4c Unclosed <tool_call> locked through EOF ({len(spans_c)} spans)")

    # 4d. Multiple `<tool_call>` blocks separated by prose
    text_d = (
        'Step 1: <tool_call>{"tool":"calculator","args":{"expr":"1+1"}}</tool_call> '
        'middle prose '
        '<tool_call>{"tool":"kv_store_get","args":{"key":"x"}}</tool_call> tail.'
    )
    toks_d = det_tok.encode_with_offsets(text_d)
    spans_d = tag_tool_call_spans(text_d, toks_d, prose_policy="clippedGap")
    assert is_valid_partition(spans_d, len(toks_d))
    policies_seq = [sp.policy for sp in spans_d]
    assert policies_seq == ["clippedGap", "exact", "clippedGap", "exact", "clippedGap"], (
        f"Unexpected span sequence: {policies_seq}"
    )
    print(f"  [PASS] 4d Multi-block partition: {policies_seq}")
    print("[PASS] Test 4: BPE-boundary safety verified with zero escape hatch!")


def main() -> int:
    test_1_honest_5turn_session()
    test_2_adversarial_tool_arg_tampering()
    test_3_adversarial_input_receipt_forgery()
    test_4_bpe_split_token_tool_call_boundary()
    print("\n" + "=" * 78)
    print("ALL 4/4 MILESTONE 5.5 E2E HARNESS TESTS PASSED!")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
