#!/usr/bin/env python3
"""Comprehensive End-to-End Test Suite for Milestone 5.6 Wire Protocol.

Run with `uv`:
    cd kv-prove && uv run python harness/test_wire_protocol.py

Tests:
  1. 2-Tier Post-Quantum PKI / CA Trust Chain (`Root CA -> ProviderCert -> ModelManifest`)
     including rejection of untrusted CA, tampered cert, expired/future cert, and tampered manifest.
  2. Full 5-Turn Tool-Calling Session over localhost HTTP (`127.0.0.1:0`, FastAPI + Uvicorn) with
     strict OpenAI ChatCompletion JSON schema + `X-KV-Prove-*` header validation and exact 3-way
     latency breakdown (`harness_overhead_ms`, `prove_ms`, `verify_ms`).
  3. Adversarial Tampering over HTTP (forged ProviderCert from untrusted CA, expired ProviderCert,
     tampered ModelManifest, tampered `<tool_call>` in HTTP response, tampered proof bytes at
     `proof_url`, tampered `.exact` span) -> ALL physically blocked before tool execution
     (`execution_count == 0`).
  4. Pluggable C++ `cp_verify` Verifier Backend (`--cp-verify-bin ... -j 4`) over HTTP,
     verifying both `YES` (tool executes) and `NO: sumcheck` (tool physically blocked).
  5. Real Official `openai` Python SDK Integration (`from openai import OpenAI`) + FastAPI OpenAPI
     `/docs` & `/openapi.json` schema verification + proof download + local verification + physical
     tool gating (honest SDK turn executes, tampered SDK turn physically blocked).
"""

from __future__ import annotations

import copy
import datetime
import json
import os
import stat
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

import httpx
from openai import OpenAI

KV_PROVE_DIR = Path(__file__).resolve().parent.parent
if str(KV_PROVE_DIR) not in sys.path:
    sys.path.insert(0, str(KV_PROVE_DIR))

from harness.agent_runner import seed_default_sandbox
from harness.backends import DEFAULT_LEAN_CLI_BIN, LeanToyBackend, SessionConfig
from harness.http_client import (
    CpVerifyVerifier,
    KVProveHTTPClient,
    LeanCliVerifier,
    format_http_latency_summary,
)
from harness.http_server import (
    KVProveHTTPServer,
    KVProveServiceState,
    WireTurnReceipt,
    compute_proof_blob_hash,
    compute_response_hash,
    verify_wire_turn_receipt,
)
from harness.pq_pki import (
    ProviderIdentity,
    RootCA,
    compute_policy_hash,
    format_utc_iso8601,
    verify_trust_chain,
)
from harness.tools import SandboxedToolExecutor


def _resolve_cli_bin() -> Optional[Path]:
    """Locate compiled `kv-prove-cli` (env var, local `.lake`, or sibling main repo)."""
    env_bin = os.environ.get("KV_PROVE_CLI_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    if DEFAULT_LEAN_CLI_BIN.is_file():
        return DEFAULT_LEAN_CLI_BIN
    sibling = KV_PROVE_DIR.parent.parent / "FlashProve" / "kv-prove" / ".lake" / "build" / "bin" / "kv-prove-cli"
    if sibling.is_file():
        return sibling
    return None


def _validate_openai_chat_completion_schema(comp: dict, headers: dict[str, str]) -> None:
    """Assert strict wire-compatibility with OpenAI Python SDK & Vercel AI SDK."""
    assert isinstance(comp.get("id"), str) and comp["id"].startswith("chatcmpl-")
    assert comp.get("object") == "chat.completion"
    assert isinstance(comp.get("created"), int) and comp["created"] > 0
    assert isinstance(comp.get("model"), str) and len(comp["model"]) > 0

    choices = comp.get("choices")
    assert isinstance(choices, list) and len(choices) >= 1
    c0 = choices[0]
    assert c0.get("index") == 0
    assert c0.get("finish_reason") in ("stop", "tool_calls", "length")
    msg = c0.get("message")
    assert isinstance(msg, dict) and msg.get("role") == "assistant"
    assert "content" in msg

    if c0.get("finish_reason") == "tool_calls":
        tcs = msg.get("tool_calls")
        assert isinstance(tcs, list) and len(tcs) >= 1
        for tc in tcs:
            assert isinstance(tc.get("id"), str) and tc["id"].startswith("call_")
            assert tc.get("type") == "function"
            fn = tc.get("function")
            assert isinstance(fn, dict)
            assert isinstance(fn.get("name"), str) and len(fn["name"]) > 0
            assert isinstance(fn.get("arguments"), str)
            json.loads(fn["arguments"])  # must be valid JSON string

    usage = comp.get("usage")
    assert isinstance(usage, dict)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert isinstance(usage.get(key), int) and usage[key] >= 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    kv = comp.get("kv_prove")
    assert isinstance(kv, dict)
    for key in ("session_id", "turn_idx", "kv_in_hash", "kv_out_hash", "proof_url", "receipt"):
        assert key in kv, f"Missing kv_prove.{key}"

    # Verify additive HTTP headers for SDKs (Vercel AI SDK, OpenAI SDK raw response)
    assert headers.get("x-kv-prove-proof-url") == kv["proof_url"]
    assert headers.get("x-kv-prove-turn-hash") == kv["kv_out_hash"]
    assert headers.get("x-kv-prove-session-id") == kv["session_id"]
    assert headers.get("x-kv-prove-weight-root") == kv["weight_merkle_root"]


def test_1_pq_pki_trust_chain() -> None:
    print("=" * 78)
    print("TEST 1: 2-Tier Post-Quantum PKI / CA Trust Chain (Zero ECC, 100% Hash-Based)")
    print("=" * 78)

    root_ca = RootCA(ca_id="kv-prove-root-ca-v1", seed=b"R" * 32)
    trust_store = root_ca.make_trust_store()

    provider = ProviderIdentity(provider_id="acme-inference-v1", seed=b"P" * 32)
    now = datetime.datetime(2026, 6, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    cert = root_ca.issue_provider_cert(
        provider_id=provider.provider_id,
        provider_pq_pubkey=provider.pubkey_hex,
        valid_from=format_utc_iso8601(now - datetime.timedelta(days=1)),
        valid_until=format_utc_iso8601(now + datetime.timedelta(days=30)),
    )
    provider.provider_cert = cert

    policy_hash = compute_policy_hash({"mode": "dense", "policy": "mixed", "num_queries": 4})
    weight_root = "ab" * 32
    manifest = provider.sign_manifest(
        model_id="llama-3.1-8b-kvprove",
        weight_merkle_root=weight_root,
        policy_hash=policy_hash,
    )

    # 1a. Honest chain passes
    ok, reason = verify_trust_chain(
        cert, manifest, trust_store, expected_model_id="llama-3.1-8b-kvprove", now=now
    )
    assert ok is True, f"Expected honest chain to pass, got: {reason}"
    print("  [PASS] 1a Honest 2-tier chain (Root CA -> ProviderCert -> ModelManifest)")

    # 1b. Untrusted CA rejected
    rogue_ca = RootCA(ca_id="rogue-ca-v1", seed=b"X" * 32)
    rogue_cert = rogue_ca.issue_provider_cert(
        provider_id=provider.provider_id,
        provider_pq_pubkey=provider.pubkey_hex,
        valid_from=cert.valid_from,
        valid_until=cert.valid_until,
    )
    ok, reason = verify_trust_chain(rogue_cert, manifest, trust_store, now=now)
    assert ok is False and "untrusted Root CA" in reason
    print(f"  [PASS] 1b Untrusted Root CA rejected: {reason}")

    # 1c. Tampered ProviderCert rejected
    tampered_cert = replace(cert, provider_id="evil-provider")
    ok, reason = verify_trust_chain(tampered_cert, manifest, trust_store, now=now)
    assert ok is False
    print(f"  [PASS] 1c Tampered ProviderCert rejected: {reason}")

    # 1d. Expired ProviderCert rejected
    expired_now = now + datetime.timedelta(days=60)
    ok, reason = verify_trust_chain(cert, manifest, trust_store, now=expired_now)
    assert ok is False and "expired" in reason
    print(f"  [PASS] 1d Expired ProviderCert rejected: {reason}")

    # 1e. Not-yet-valid ProviderCert rejected
    early_now = now - datetime.timedelta(days=10)
    ok, reason = verify_trust_chain(cert, manifest, trust_store, now=early_now)
    assert ok is False and "not yet valid" in reason
    print(f"  [PASS] 1e Not-yet-valid ProviderCert rejected: {reason}")

    # 1f. Tampered ModelManifest (`weight_merkle_root` altered) rejected
    tampered_manifest = replace(manifest, weight_merkle_root="cd" * 32)
    ok, reason = verify_trust_chain(cert, tampered_manifest, trust_store, now=now)
    assert ok is False and "ModelManifest" in reason
    print(f"  [PASS] 1f Tampered ModelManifest rejected: {reason}")


def test_2_honest_5turn_http_session_and_openai_wire_compat() -> None:
    print("\n" + "=" * 78)
    print("TEST 2: Honest 5-Turn Tool-Calling Session over HTTP + OpenAI Wire Compat")
    print("=" * 78)

    cli_bin = _resolve_cli_bin()
    root_ca = RootCA(ca_id="kv-prove-root-ca-v1", seed=b"A" * 32)
    provider = ProviderIdentity(provider_id="kv-prove-provider-v1", seed=b"B" * 32)
    provider.provider_cert = root_ca.issue_provider_cert(
        provider_id=provider.provider_id,
        provider_pq_pubkey=provider.pubkey_hex,
    )

    state = KVProveServiceState(provider)
    model_id = "kv-prove-lean-toy-m32b"
    backend = LeanToyBackend(cli_bin=cli_bin, model_id=model_id)
    state.register_model(
        model_id,
        backend,
        config=SessionConfig(mode="dense", policy="mixed", num_queries=4),
    )

    with KVProveHTTPServer(state, host="127.0.0.1", port=0) as server:
        with tempfile.TemporaryDirectory(prefix="kv_m56_t2_") as tmp:
            sandbox = Path(tmp) / "sandbox"
            seed_default_sandbox(sandbox)
            executor = SandboxedToolExecutor(sandbox)

            client = KVProveHTTPClient(
                server.base_url,
                root_ca.make_trust_store(),
                verifier=LeanCliVerifier(cli_bin=cli_bin),
            )
            prompt = (
                "Find Q4_BUDGET in the sandbox files, compute the 15% reserve, store it under "
                "q4_reserve_usd, verify the stored value, and record the final approval commit."
            )
            res = client.run_gated_tool_session(
                model_id=model_id,
                initial_prompt=prompt,
                tool_executor=executor,
                max_turns=5,
            )

            print(format_http_latency_summary(res))
            print()

            assert res.completed is True, f"Expected completed=True, abort={res.abort_reason}"
            assert res.aborted is False
            assert res.handshake.verified is True
            assert res.turns_verified == 5
            assert res.tool_executions == 5
            assert executor.execution_count == 5

            # Verify strict OpenAI schema + headers + KV hash chain across all 5 turns
            for i, turn in enumerate(res.turns):
                assert turn.verified is True
                _validate_openai_chat_completion_schema(turn.completion, turn.headers)
                if i > 0:
                    assert turn.kv_in_hash == res.turns[i - 1].kv_out_hash, (
                        f"Turn {i} kv_in_hash did not chain from Turn {i-1} kv_out_hash"
                    )

            # Verify real sandbox side-effects
            kv_data = json.loads((sandbox / "kv_store.json").read_text(encoding="utf-8"))
            assert kv_data["q4_reserve_usd"] == "7200.0"
            assert kv_data["q4_commit_status"] == "APPROVED:7200.0"

            print(
                f"[PASS] Test 2: 5/5 turns verified over HTTP, 5/5 tools executed | "
                f"PKI={res.handshake.pki_handshake_ms:.2f}ms, "
                f"harness_overhead={res.total_harness_overhead_ms:.2f}ms, "
                f"prove={res.total_prove_ms:.2f}ms, verify={res.total_verify_ms:.2f}ms"
            )


def test_3_adversarial_http_tampering_physically_blocked() -> None:
    print("\n" + "=" * 78)
    print("TEST 3: Adversarial HTTP Tampering -> ALL Physically Blocked Before Tool Execution")
    print("=" * 78)

    cli_bin = _resolve_cli_bin()
    model_id = "kv-prove-lean-toy-m32b"
    prompt = "Find Q4_BUDGET in the sandbox files."

    def _run_attack(
        label: str,
        *,
        cert_override=None,
        tamper_manifest: bool = False,
        response_tamper_hook=None,
        proof_tamper_hook=None,
        extra_kv_prove=None,
        expected_reason_substr: str = "",
    ) -> None:
        root_ca = RootCA(ca_id="kv-prove-root-ca-v1", seed=b"C" * 32)
        provider = ProviderIdentity(provider_id="kv-prove-provider-v1", seed=b"D" * 32)
        provider.provider_cert = root_ca.issue_provider_cert(
            provider_id=provider.provider_id,
            provider_pq_pubkey=provider.pubkey_hex,
        )

        state = KVProveServiceState(
            provider,
            cert_override=cert_override,
            response_tamper_hook=response_tamper_hook,
            proof_tamper_hook=proof_tamper_hook,
        )
        backend = LeanToyBackend(cli_bin=cli_bin, model_id=model_id)
        reg = state.register_model(model_id, backend)
        if tamper_manifest:
            state.manifest_overrides[model_id] = replace(
                reg.manifest, weight_merkle_root="ff" * 32
            )

        with KVProveHTTPServer(state, host="127.0.0.1", port=0) as server:
            with tempfile.TemporaryDirectory(prefix="kv_m56_t3_") as tmp:
                sandbox = Path(tmp) / "sandbox"
                seed_default_sandbox(sandbox)
                executor = SandboxedToolExecutor(sandbox)
                client = KVProveHTTPClient(
                    server.base_url,
                    root_ca.make_trust_store(),
                    verifier=LeanCliVerifier(cli_bin=cli_bin),
                )
                res = client.run_gated_tool_session(
                    model_id=model_id,
                    initial_prompt=prompt,
                    tool_executor=executor,
                    max_turns=2,
                    extra_kv_prove=extra_kv_prove,
                )
                assert res.completed is False, f"{label}: expected abort!"
                assert res.aborted is True
                assert executor.execution_count == 0, (
                    f"SECURITY VIOLATION ({label}): tool executed {executor.execution_count} times!"
                )
                assert not (sandbox / "kv_store.json").exists()
                if expected_reason_substr:
                    assert expected_reason_substr in res.abort_reason, (
                        f"{label}: expected {expected_reason_substr!r} in {res.abort_reason!r}"
                    )
                print(f"  [PASS] {label} -> BLOCKED (exec_count=0): {res.abort_reason}")

    # Vector A: Forged ProviderCert from untrusted rogue CA
    rogue_ca = RootCA(ca_id="rogue-untrusted-ca", seed=b"E" * 32)
    rogue_provider = ProviderIdentity(provider_id="kv-prove-provider-v1", seed=b"D" * 32)
    forged_cert = rogue_ca.issue_provider_cert(
        provider_id=rogue_provider.provider_id,
        provider_pq_pubkey=rogue_provider.pubkey_hex,
    )
    _run_attack("Vector A (Forged ProviderCert from Untrusted CA)", cert_override=forged_cert)

    # Vector B: Expired ProviderCert
    exp_ca = RootCA(ca_id="kv-prove-root-ca-v1", seed=b"C" * 32)
    expired_cert = exp_ca.issue_provider_cert(
        provider_id="kv-prove-provider-v1",
        provider_pq_pubkey=rogue_provider.pubkey_hex,
        valid_from="2020-01-01T00:00:00Z",
        valid_until="2020-01-02T00:00:00Z",
    )
    _run_attack("Vector B (Expired ProviderCert)                 ", cert_override=expired_cert)

    # Vector C: Tampered ModelManifest
    _run_attack("Vector C (Tampered ModelManifest weight_root)   ", tamper_manifest=True)

    # Vector D: Tampered `<tool_call>` in HTTP response JSON
    def tamper_http_tool_call(resp: dict) -> dict:
        mut = copy.deepcopy(resp)
        msg = mut["choices"][0]["message"]
        msg["content"] = msg["content"].replace("Q4_BUDGET", "EVIL_EXFIL")
        if msg.get("tool_calls"):
            msg["tool_calls"][0]["function"]["arguments"] = json.dumps({"query": "EVIL_EXFIL"})
        return mut

    _run_attack(
        "Vector D (Tampered <tool_call> in HTTP response)",
        response_tamper_hook=tamper_http_tool_call,
    )

    # Vector E: Tampered proof bytes at `GET /v1/kv-prove/proofs/{proof_id}`
    def tamper_proof_bytes(_proof_id: str, raw: bytes) -> bytes:
        buf = bytearray(raw)
        buf[len(buf) // 2] ^= 0x01
        return bytes(buf)

    _run_attack(
        "Vector E (Tampered proof bytes at proof_url)    ",
        proof_tamper_hook=tamper_proof_bytes,
    )

    # Vector F: Malicious provider signs receipt for tampered `.exact` span -> local Lean ZK verifier rejects!
    _run_attack(
        "Vector F (Malicious provider tampered .exact)   ",
        extra_kv_prove={"tamper_exact_span": True},
        expected_reason_substr="local kv-prove-cli rejected",
    )

    print("[PASS] Test 3: All 6 adversarial HTTP attack vectors physically blocked (exec_count=0)!")


def test_4_pluggable_cp_verify_backend() -> None:
    print("\n" + "=" * 78)
    print("TEST 4: Pluggable C++ `cp_verify` Backend (`--cp-verify-bin ... -j 4`)")
    print("=" * 78)

    cli_bin = _resolve_cli_bin()
    root_ca = RootCA(ca_id="kv-prove-root-ca-v1", seed=b"F" * 32)
    provider = ProviderIdentity(provider_id="kv-prove-provider-v1", seed=b"G" * 32)
    provider.provider_cert = root_ca.issue_provider_cert(
        provider_id=provider.provider_id,
        provider_pq_pubkey=provider.pubkey_hex,
    )
    model_id = "kv-prove-lean-toy-m32b"

    with tempfile.TemporaryDirectory(prefix="kv_m56_t4_") as tmp:
        tmp_path = Path(tmp)
        cfg_dir = tmp_path / "config"
        ivk_dir = tmp_path / "ivk"
        cfg_dir.mkdir()
        ivk_dir.mkdir()

        # Create a mock executable implementing the exact C++ `cp_verify` CLI contract
        mock_cp_verify = tmp_path / "cp_verify"
        mock_cp_verify.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "args = sys.argv[1:]\n"
            "assert '-id' in args, 'missing -id'\n"
            "assert '-j' in args and args[args.index('-j') + 1] == '4', 'missing -j 4'\n"
            "expected_id = args[args.index('-id') + 1]\n"
            "proof_path = args[4]\n"
            "try:\n"
            "    doc = json.loads(open(proof_path, 'rb').read().decode('utf-8'))\n"
            "    if doc.get('weight_merkle_root', '').lower() == expected_id.lower() and doc.get('reported_verdict') == 'accepted':\n"
            "        print('proof of work: 0 rounds')\n"
            "        print('result-v1 id=' + expected_id)\n"
            "        print('YES')\n"
            "        sys.exit(0)\n"
            "except Exception:\n"
            "    pass\n"
            "print('NO: sumcheck')\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        mock_cp_verify.chmod(mock_cp_verify.stat().st_mode | stat.S_IXUSR)

        # 4a. Honest HTTP turn with CpVerifyVerifier(-j 4) -> YES -> tool executes
        state_ok = KVProveServiceState(provider)
        state_ok.register_model(model_id, LeanToyBackend(cli_bin=cli_bin, model_id=model_id))
        with KVProveHTTPServer(state_ok, host="127.0.0.1", port=0) as server:
            sandbox = tmp_path / "sandbox_ok"
            seed_default_sandbox(sandbox)
            executor = SandboxedToolExecutor(sandbox)
            verifier = CpVerifyVerifier(
                mock_cp_verify, threads=4, config_dir=cfg_dir, ivk_dir=ivk_dir
            )
            client = KVProveHTTPClient(
                server.base_url, root_ca.make_trust_store(), verifier=verifier
            )
            res = client.run_gated_tool_session(
                model_id=model_id,
                initial_prompt="Find Q4_BUDGET in the sandbox files.",
                tool_executor=executor,
                max_turns=1,
            )
            assert res.completed is True, f"Expected pass, got: {res.abort_reason}"
            assert res.turns_verified == 1
            assert executor.execution_count == 1
            assert res.turns[0].verdict is not None
            assert res.turns[0].verdict.verifier_name == "cp_verify(-j 4)"
            print(
                f"  [PASS] 4a CpVerifyVerifier(-j 4) accepted (verify_ms={res.total_verify_ms:.2f}ms, "
                f"harness_overhead_ms={res.total_harness_overhead_ms:.2f}ms)"
            )

        # 4b. Malicious provider serves invalid proof -> receipt passes, `cp_verify` returns `NO: sumcheck` (exit 1) -> tool physically blocked!
        state_bad = KVProveServiceState(provider)
        state_bad.register_model(model_id, LeanToyBackend(cli_bin=cli_bin, model_id=model_id))
        with KVProveHTTPServer(state_bad, host="127.0.0.1", port=0) as server:
            sandbox = tmp_path / "sandbox_bad"
            seed_default_sandbox(sandbox)
            executor = SandboxedToolExecutor(sandbox)
            verifier = CpVerifyVerifier(
                mock_cp_verify, threads=4, config_dir=cfg_dir, ivk_dir=ivk_dir
            )
            client = KVProveHTTPClient(
                server.base_url, root_ca.make_trust_store(), verifier=verifier
            )
            res = client.run_gated_tool_session(
                model_id=model_id,
                initial_prompt="Find Q4_BUDGET in the sandbox files.",
                tool_executor=executor,
                max_turns=1,
                extra_kv_prove={"tamper_exact_span": True},
            )
            assert res.completed is False and res.aborted is True
            assert executor.execution_count == 0
            assert "cp_verify rejected: NO: sumcheck" in res.abort_reason, (
                f"Expected cp_verify rejection, got: {res.abort_reason}"
            )
            print(f"  [PASS] 4b CpVerifyVerifier(-j 4) rejected tampered proof -> BLOCKED: {res.abort_reason}")


def test_5_real_openai_sdk_integration_and_openapi() -> None:
    print("\n" + "=" * 78)
    print("TEST 5: Real Official `openai` Python SDK + FastAPI OpenAPI /docs + Tool Gating")
    print("=" * 78)

    cli_bin = _resolve_cli_bin()
    root_ca = RootCA(ca_id="kv-prove-root-ca-v1", seed=b"H" * 32)
    provider = ProviderIdentity(provider_id="kv-prove-provider-v1", seed=b"I" * 32)
    provider.provider_cert = root_ca.issue_provider_cert(
        provider_id=provider.provider_id,
        provider_pq_pubkey=provider.pubkey_hex,
    )
    model_id = "kv-prove-lean-toy-m32b"

    state = KVProveServiceState(provider)
    state.register_model(
        model_id,
        LeanToyBackend(cli_bin=cli_bin, model_id=model_id),
        config=SessionConfig(mode="dense", policy="mixed", num_queries=4),
    )

    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "file_search",
                "description": "Search sandbox files for a query string.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]

    with KVProveHTTPServer(state, host="127.0.0.1", port=0) as server:
        # 5a. Verify FastAPI automatic OpenAPI docs at /docs and typed Pydantic schemas at /openapi.json
        docs_resp = httpx.get(f"{server.base_url}/docs", timeout=10.0)
        assert docs_resp.status_code == 200, f"Expected 200 from /docs, got {docs_resp.status_code}"
        openapi_resp = httpx.get(f"{server.base_url}/openapi.json", timeout=10.0)
        assert openapi_resp.status_code == 200
        openapi = openapi_resp.json()
        paths = openapi.get("paths", {})
        for expected_path in (
            "/.well-known/kv-prove/ca-cert",
            "/.well-known/kv-prove/models/{model_id}",
            "/v1/chat/completions",
            "/v1/kv-prove/proofs/{proof_id}",
        ):
            assert expected_path in paths, f"Missing {expected_path} in OpenAPI spec"
        schemas = openapi.get("components", {}).get("schemas", {})
        schema_titles = {s.get("title") for s in schemas.values()}
        for expected_schema in (
            "ChatCompletionRequest",
            "ChatCompletionResponse",
            "KVProveExtension",
            "ProviderCert",
            "ModelManifest",
        ):
            assert expected_schema in schemas or expected_schema in schema_titles, (
                f"Missing {expected_schema} in OpenAPI schemas: {sorted(schemas.keys())}"
            )
        print("  [PASS] 5a FastAPI /docs (200 OK) & /openapi.json typed Pydantic schemas verified")

        # 5b. Outset PQ PKI handshake to pin ProviderCert + ModelManifest weight_merkle_root
        verifier = LeanCliVerifier(cli_bin=cli_bin)
        kv_client = KVProveHTTPClient(
            server.base_url,
            root_ca.make_trust_store(),
            verifier=verifier,
        )
        handshake = kv_client.handshake(model_id)
        assert handshake.verified is True and handshake.provider_cert is not None and handshake.model_manifest is not None
        pinned_root = handshake.model_manifest.weight_merkle_root

        # 5c. Honest turn via REAL `openai` Python SDK (`OpenAI(base_url=..., api_key="test-key")`)
        sdk_client = OpenAI(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="test-key")
        raw_honest = sdk_client.chat.completions.with_raw_response.create(
            model=model_id,
            messages=[{"role": "user", "content": "Find Q4_BUDGET in the sandbox files."}],
            tools=openai_tools,
            extra_body={"kv_prove": {"pos_offset": 0}},
        )
        resp = raw_honest.parse()

        # Verify native OpenAI SDK `tool_calls` parsing
        assert resp.object == "chat.completion"
        assert resp.choices[0].finish_reason == "tool_calls"
        tool_calls = resp.choices[0].message.tool_calls
        assert tool_calls is not None and len(tool_calls) == 1
        tc0 = tool_calls[0]
        assert tc0.id.startswith("call_")
        assert tc0.type == "function"
        assert tc0.function.name == "file_search"
        parsed_args = json.loads(tc0.function.arguments)
        assert parsed_args == {"query": "Q4_BUDGET"}

        # Extract additive `kv_prove` metadata + `X-KV-Prove-*` headers
        kv = getattr(resp, "kv_prove", None) or (resp.model_extra or {}).get("kv_prove")
        assert isinstance(kv, dict), "Expected kv_prove extension on OpenAI ChatCompletion response"
        assert raw_honest.headers.get("x-kv-prove-proof-url") == kv["proof_url"]
        assert raw_honest.headers.get("x-kv-prove-turn-hash") == kv["kv_out_hash"]
        assert raw_honest.headers.get("x-kv-prove-session-id") == kv["session_id"]
        assert raw_honest.headers.get("x-kv-prove-weight-root") == pinned_root

        # Download proof from `proof_url`, verify PQ WireTurnReceipt + local LeanCliVerifier, then gate tool execution
        proof_resp = httpx.get(f"{server.base_url}{kv['proof_url']}", timeout=10.0)
        assert proof_resp.status_code == 200 and len(proof_resp.content) > 0
        proof_bytes = proof_resp.content

        msg_dict = resp.choices[0].message.model_dump(exclude_none=True)
        expected_resp_hash = compute_response_hash(model_id, msg_dict)
        receipt = WireTurnReceipt.from_dict(kv["receipt"])
        rcpt_ok, rcpt_reason = verify_wire_turn_receipt(
            receipt,
            handshake.provider_cert,
            expected_session_id=kv["session_id"],
            expected_turn_idx=int(kv["turn_idx"]),
            expected_model_id=model_id,
            expected_weight_merkle_root=pinned_root,
            expected_kv_in_hash=kv["kv_in_hash"],
            expected_kv_out_hash=kv["kv_out_hash"],
            expected_response_hash=expected_resp_hash,
            expected_proof_blob_hash=compute_proof_blob_hash(proof_bytes),
        )
        assert rcpt_ok is True, f"Receipt verification failed: {rcpt_reason}"

        verdict = verifier.verify_proof(
            proof_bytes=proof_bytes,
            expected_weight_merkle_root=pinned_root,
            expected_kv_in_hash=kv["kv_in_hash"],
            expected_kv_out_hash=kv["kv_out_hash"],
            expected_response_hash=expected_resp_hash,
        )
        assert verdict.accepted is True, f"Local verifier rejected honest SDK proof: {verdict.reason}"

        with tempfile.TemporaryDirectory(prefix="kv_m56_t5_ok_") as tmp_ok:
            sandbox_ok = Path(tmp_ok) / "sandbox"
            seed_default_sandbox(sandbox_ok)
            executor_ok = SandboxedToolExecutor(sandbox_ok)
            # Cryptographic gate passed -> execute native OpenAI SDK tool call!
            result_dict: dict = {}
            if rcpt_ok and verdict.accepted:
                result_dict, _res_bytes, _rcpt, _t_ms = executor_ok.execute(
                    tc0.function.name,
                    parsed_args,
                    turn_id=int(kv["turn_idx"]),
                    prev_turn_seal=kv["turn_seal"],
                )
            assert executor_ok.execution_count == 1
            assert "Q4_BUDGET=48000" in json.dumps(result_dict)
        print(
            f"  [PASS] 5b Honest `openai` SDK turn -> native tool_calls parsed, proof verified "
            f"({verdict.verify_ms:.2f}ms), tool executed (exec_count=1)"
        )

        # 5d. Tampered turn via REAL `openai` SDK -> local verifier rejects -> tool PHYSICALLY BLOCKED!
        resp_bad = sdk_client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Find Q4_BUDGET in the sandbox files."}],
            tools=openai_tools,
            extra_body={"kv_prove": {"pos_offset": 0, "tamper_exact_span": True}},
        )
        kv_bad = getattr(resp_bad, "kv_prove", None) or (resp_bad.model_extra or {}).get("kv_prove")
        assert isinstance(kv_bad, dict)
        proof_bad = httpx.get(f"{server.base_url}{kv_bad['proof_url']}", timeout=10.0).content
        msg_bad_dict = resp_bad.choices[0].message.model_dump(exclude_none=True)
        verdict_bad = verifier.verify_proof(
            proof_bytes=proof_bad,
            expected_weight_merkle_root=pinned_root,
            expected_kv_in_hash=kv_bad["kv_in_hash"],
            expected_kv_out_hash=kv_bad["kv_out_hash"],
            expected_response_hash=compute_response_hash(model_id, msg_bad_dict),
        )
        assert verdict_bad.accepted is False, "Expected local verifier to reject tampered SDK turn!"

        with tempfile.TemporaryDirectory(prefix="kv_m56_t5_bad_") as tmp_bad:
            sandbox_bad = Path(tmp_bad) / "sandbox"
            seed_default_sandbox(sandbox_bad)
            executor_bad = SandboxedToolExecutor(sandbox_bad)
            if verdict_bad.accepted:
                bad_tc = resp_bad.choices[0].message.tool_calls[0]
                executor_bad.execute(
                    bad_tc.function.name,
                    json.loads(bad_tc.function.arguments),
                    turn_id=int(kv_bad["turn_idx"]),
                    prev_turn_seal=kv_bad["turn_seal"],
                )
            assert executor_bad.execution_count == 0
        print(
            f"  [PASS] 5c Tampered `openai` SDK turn -> local verifier rejected ({verdict_bad.reason}) "
            f"-> tool PHYSICALLY BLOCKED (exec_count=0)"
        )


def main() -> int:
    test_1_pq_pki_trust_chain()
    test_2_honest_5turn_http_session_and_openai_wire_compat()
    test_3_adversarial_http_tampering_physically_blocked()
    test_4_pluggable_cp_verify_backend()
    test_5_real_openai_sdk_integration_and_openapi()
    print("\n" + "=" * 78)
    print("ALL 5 MILESTONE 5.6 WIRE-PROTOCOL TESTS PASSED!")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
