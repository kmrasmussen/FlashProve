#!/usr/bin/env python3
"""OpenAI-Compatible Verifiable Inference HTTP Client + Pluggable Verifiers (Milestone 5.6).

Zero external dependencies (Python 3 stdlib `urllib.request` + `json` + `subprocess`).

Core guarantees:
  1. **2-Tier Post-Quantum PKI Handshake (BEFORE Turn 0)**:
     Fetches `GET /.well-known/kv-prove/ca-cert` and `GET /.well-known/kv-prove/models/{model_id}`
     and verifies `Root CA -> ProviderCert -> ModelManifest` against the client's pinned
     `RootCATrustStore` before trusting any `weight_merkle_root` (`C_M`).
  2. **Pluggable Local Verifier Backend**:
     - `LeanCliVerifier`: runs compiled Lean `kv-prove-cli` locally (default in CPU unit tests).
     - `CpVerifyVerifier`: runs real C++ `cp_verify` binary (`--cp-verify-bin /path/to/cp_verify -j <N>`).
  3. **Physical Tool Gating**:
     Downloads `proof_url`, verifies `WireTurnReceipt` (PQ signature + `response_hash` +
     `proof_blob_hash` + `kv_in_hash` / `kv_out_hash`), runs local verifier against pinned
     `weight_merkle_root`, and **physically blocks tool execution** if any check fails!
  4. **Exact 3-Way Latency Breakdown**:
     Records `harness_overhead_ms`, `prove_ms`, and `verify_ms` per turn and in aggregate.
"""

from __future__ import annotations

import argparse
import datetime
import hmac
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.backends import DEFAULT_LEAN_CLI_BIN, KV_PROVE_PKG_DIR
from harness.http_server import (
    WireTurnReceipt,
    compute_proof_blob_hash,
    compute_response_hash,
    verify_wire_turn_receipt,
)
from harness.pq_pki import (
    ModelManifest,
    ProviderCert,
    RootCATrustStore,
    verify_trust_chain,
)
from harness.tools import SandboxedToolExecutor


# ============================================================================
# Pluggable Local Verifier Backends (`LeanCliVerifier` & `CpVerifyVerifier`)
# ============================================================================


@dataclass(frozen=True)
class VerificationVerdict:
    """Outcome of local client-side ZK proof verification."""

    accepted: bool
    verdict: str  # "accepted" | "within-limits" | "refusedEmpty" | "rejected"
    verify_ms: float
    reason: str
    verifier_name: str
    details: dict[str, Any] = field(default_factory=dict)


class VerifierBackend(ABC):
    """Abstract local proof verifier interface (Lean `kv-prove-cli` or C++ `cp_verify`)."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def verify_proof(
        self,
        *,
        proof_bytes: bytes,
        expected_weight_merkle_root: str,
        expected_kv_in_hash: str,
        expected_kv_out_hash: str,
        expected_response_hash: str,
        context: Optional[dict[str, Any]] = None,
    ) -> VerificationVerdict:
        ...


class LeanCliVerifier(VerifierBackend):
    """Local client verifier invoking compiled Lean `kv-prove-cli`."""

    def __init__(
        self,
        cli_bin: Optional[Path | str] = None,
        pkg_dir: Optional[Path | str] = None,
        timeout_s: int = 60,
    ) -> None:
        self.pkg_dir = Path(pkg_dir) if pkg_dir is not None else KV_PROVE_PKG_DIR
        self.cli_bin = Path(cli_bin) if cli_bin is not None else DEFAULT_LEAN_CLI_BIN
        self.timeout_s = timeout_s

    @property
    def name(self) -> str:
        return "lean-kv-prove-cli"

    def _run_cli(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.cli_bin.is_file() and os.access(self.cli_bin, os.X_OK):
            cmd = [str(self.cli_bin)]
        else:
            cmd = ["lake", "exe", "kv-prove-cli"]
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.pkg_dir),
            timeout=self.timeout_s,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"kv-prove-cli failed (exit {proc.returncode}): {err}")
        return json.loads(proc.stdout.decode("utf-8"))

    def verify_proof(
        self,
        *,
        proof_bytes: bytes,
        expected_weight_merkle_root: str,
        expected_kv_in_hash: str,
        expected_kv_out_hash: str,
        expected_response_hash: str,
        context: Optional[dict[str, Any]] = None,
    ) -> VerificationVerdict:
        t0 = time.perf_counter()
        try:
            proof_obj = json.loads(proof_bytes.decode("utf-8"))
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason=f"proof blob is not valid JSON: {exc}",
                verifier_name=self.name,
            )

        if not isinstance(proof_obj, dict) or proof_obj.get("schema") != "kv-prove-wire-proof-v1":
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason="invalid proof schema",
                verifier_name=self.name,
            )

        # Check all cryptographic commitments inside proof blob against pinned/expected values
        if not hmac.compare_digest(
            str(proof_obj.get("weight_merkle_root", "")).lower(),
            expected_weight_merkle_root.lower(),
        ):
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason="proof weight_merkle_root does not match pinned ModelManifest",
                verifier_name=self.name,
            )

        if not hmac.compare_digest(
            str(proof_obj.get("kv_in_hash", "")).lower(),
            expected_kv_in_hash.lower(),
        ):
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason="proof kv_in_hash mismatch",
                verifier_name=self.name,
            )

        if not hmac.compare_digest(
            str(proof_obj.get("kv_out_hash", "")).lower(),
            expected_kv_out_hash.lower(),
        ):
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason="proof kv_out_hash mismatch",
                verifier_name=self.name,
            )

        if not hmac.compare_digest(
            str(proof_obj.get("response_hash", "")).lower(),
            expected_response_hash.lower(),
        ):
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason="proof response_hash mismatch (tampered HTTP response or <tool_call>)",
                verifier_name=self.name,
            )

        cli_req = proof_obj.get("cli_request")
        if not isinstance(cli_req, dict) or not isinstance(cli_req.get("turns"), list) or not cli_req["turns"]:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason="proof missing valid cli_request turns",
                verifier_name=self.name,
            )

        try:
            resp = self._run_cli(cli_req)
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason=f"local kv-prove-cli error: {exc}",
                verifier_name=self.name,
            )

        verify_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        cli_weight_root = str(resp.get("protocol", {}).get("weightRoot", ""))
        if not hmac.compare_digest(cli_weight_root.lower(), expected_weight_merkle_root.lower()):
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=verify_ms,
                reason="local kv-prove-cli weightRoot mismatch against pinned ModelManifest",
                verifier_name=self.name,
            )

        turn_info = resp["turns"][-1]
        verdict_str = str(turn_info.get("verdict", "rejected"))
        accepted = bool(turn_info.get("verifyAccept", False)) and verdict_str == "accepted"
        verdict_bytes = int(turn_info.get("verdictBytes", 0))
        if not accepted or verdict_bytes <= 0:
            return VerificationVerdict(
                accepted=False,
                verdict=verdict_str,
                verify_ms=verify_ms,
                reason=f"local kv-prove-cli rejected turn (verdict={verdict_str}, bytes={verdict_bytes})",
                verifier_name=self.name,
                details={"lean_verify_ms": float(turn_info.get("verifyMs", 0.0))},
            )

        cli_kv_out = str(turn_info.get("newKVRoot") or resp.get("sessionState", {}).get("transcriptSeal", ""))
        if not hmac.compare_digest(cli_kv_out.lower(), expected_kv_out_hash.lower()):
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=verify_ms,
                reason="local kv-prove-cli recomputed kv_out_hash does not match claimed kv_out_hash",
                verifier_name=self.name,
            )

        return VerificationVerdict(
            accepted=True,
            verdict="accepted",
            verify_ms=verify_ms,
            reason="ok",
            verifier_name=self.name,
            details={
                "lean_verify_ms": float(turn_info.get("verifyMs", 0.0)),
                "verdict_bytes": verdict_bytes,
                "trace_root": str(turn_info.get("traceRoot", "")),
                "new_kv_root": cli_kv_out,
            },
        )


class CpVerifyVerifier(VerifierBackend):
    """Pluggable local verifier invoking the real C++ `cp_verify` binary (`-id <hex> -j <N>`).

    Exact CLI contract (from `verifier/src/cp_verify.cpp`):
      `cp_verify <config_dir> <ivk_dir> <req_file> <y_file> <proof_file> -id <hex> -j <threads> -q [extra...]`

    Exit status & last stdout line:
      - `0` + `YES` -> `accepted=True, verdict="accepted"`
      - `0` + `WITHIN LIMITS: ...` -> `accepted=True, verdict="within-limits"`
      - `1` + `NO: <name>` (or any non-zero exit) -> `accepted=False, verdict="rejected"`
    """

    def __init__(
        self,
        cp_verify_bin: Path | str,
        *,
        threads: int = 1,
        config_dir: Path | str = "config",
        ivk_dir: Path | str = "ivk",
        policy_spec: Optional[str] = None,
        extra_args: Sequence[str] = (),
        timeout_s: int = 300,
    ) -> None:
        if threads < 1 or threads > 256:
            raise ValueError(f"cp_verify -j threads must be in [1, 256], got {threads}")
        self.cp_verify_bin = Path(cp_verify_bin)
        self.threads = int(threads)
        self.config_dir = Path(config_dir)
        self.ivk_dir = Path(ivk_dir)
        self.policy_spec = policy_spec
        self.extra_args = list(extra_args)
        self.timeout_s = timeout_s

    @property
    def name(self) -> str:
        return f"cp_verify(-j {self.threads})"

    def verify_proof(
        self,
        *,
        proof_bytes: bytes,
        expected_weight_merkle_root: str,
        expected_kv_in_hash: str,
        expected_kv_out_hash: str,
        expected_response_hash: str,
        context: Optional[dict[str, Any]] = None,
    ) -> VerificationVerdict:
        t0 = time.perf_counter()
        if not self.cp_verify_bin.is_file():
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return VerificationVerdict(
                accepted=False,
                verdict="rejected",
                verify_ms=ms,
                reason=f"cp_verify binary not found: {self.cp_verify_bin}",
                verifier_name=self.name,
            )

        ctx = context or {}
        raw_proof = proof_bytes
        req_bytes: bytes = b""
        y_bytes: bytes = struct.pack("<I", 0)

        # Support both raw binary proofs (with req/y in context) and JSON-wrapped binary proofs
        if proof_bytes.startswith(b"{"):
            try:
                env = json.loads(proof_bytes.decode("utf-8"))
                if isinstance(env, dict) and "proof_hex" in env:
                    raw_proof = bytes.fromhex(str(env["proof_hex"]))
                    if "request_hex" in env:
                        req_bytes = bytes.fromhex(str(env["request_hex"]))
                    if "y_token_id" in env:
                        y_bytes = struct.pack("<I", int(env["y_token_id"]))
            except Exception:
                pass

        if not req_bytes:
            req_bytes = bytes(ctx.get("request_bytes", struct.pack("<4I", 0, 0, 0, 2)))
        if "y_token_id" in ctx:
            y_bytes = struct.pack("<I", int(ctx["y_token_id"]))

        with tempfile.TemporaryDirectory(prefix="kv_cp_verify_") as tmp:
            tmp_path = Path(tmp)
            req_file = tmp_path / "turn.req"
            y_file = tmp_path / "turn.y"
            proof_file = tmp_path / "turn.proof"
            req_file.write_bytes(req_bytes)
            y_file.write_bytes(y_bytes)
            proof_file.write_bytes(raw_proof)

            cmd = [
                str(self.cp_verify_bin),
                str(self.config_dir),
                str(self.ivk_dir),
                str(req_file),
                str(y_file),
                str(proof_file),
                "-id",
                expected_weight_merkle_root,
                "-j",
                str(self.threads),
                "-q",
            ]
            if self.policy_spec:
                cmd.extend(["-policy", self.policy_spec])
            cmd.extend(self.extra_args)

            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_s,
                check=False,
            )

        verify_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        stdout_lines = [
            ln.strip()
            for ln in proc.stdout.decode("utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
        last_line = stdout_lines[-1] if stdout_lines else ""

        if proc.returncode == 0 and last_line == "YES":
            return VerificationVerdict(
                accepted=True,
                verdict="accepted",
                verify_ms=verify_ms,
                reason="ok",
                verifier_name=self.name,
                details={"stdout_last": last_line, "cmd": cmd},
            )
        if proc.returncode == 0 and last_line.startswith("WITHIN LIMITS:"):
            return VerificationVerdict(
                accepted=True,
                verdict="within-limits",
                verify_ms=verify_ms,
                reason="ok",
                verifier_name=self.name,
                details={"stdout_last": last_line, "cmd": cmd},
            )

        err_tail = proc.stderr.decode("utf-8", errors="replace").strip()
        reason = last_line or err_tail or f"cp_verify exited with code {proc.returncode}"
        return VerificationVerdict(
            accepted=False,
            verdict="rejected",
            verify_ms=verify_ms,
            reason=f"cp_verify rejected: {reason}",
            verifier_name=self.name,
            details={"returncode": proc.returncode, "stdout_last": last_line, "stderr": err_tail},
        )


# ============================================================================
# Client Result & Latency Dataclasses
# ============================================================================


@dataclass
class HandshakeResult:
    verified: bool
    reason: str
    pki_handshake_ms: float
    provider_cert: Optional[ProviderCert] = None
    model_manifest: Optional[ModelManifest] = None
    pinned_weight_merkle_root: str = ""


@dataclass
class TurnLatencyBreakdown:
    turn_idx: int
    harness_overhead_ms: float
    prove_ms: float
    verify_ms: float
    total_ms: float
    http_completion_ms: float
    http_proof_fetch_ms: float
    receipt_verify_ms: float
    tool_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "harness_overhead_ms": self.harness_overhead_ms,
            "prove_ms": self.prove_ms,
            "verify_ms": self.verify_ms,
            "total_ms": self.total_ms,
            "http_completion_ms": self.http_completion_ms,
            "http_proof_fetch_ms": self.http_proof_fetch_ms,
            "receipt_verify_ms": self.receipt_verify_ms,
            "tool_ms": self.tool_ms,
        }


@dataclass
class VerifiedTurnResponse:
    verified: bool
    reason: str
    turn_idx: int
    session_id: str
    kv_in_hash: str
    kv_out_hash: str
    next_pos_offset: int
    turn_seal: str
    proof_url: str
    proof_bytes: int
    completion: dict[str, Any]
    headers: dict[str, str]
    tool_calls: list[dict[str, Any]]
    verdict: Optional[VerificationVerdict]
    latency: TurnLatencyBreakdown


@dataclass
class HTTPSessionResult:
    session_id: str
    model_id: str
    completed: bool
    aborted: bool
    abort_reason: str
    handshake: HandshakeResult
    turns_verified: int
    tool_executions: int
    final_kv_hash: str
    turns: list[VerifiedTurnResponse]
    total_harness_overhead_ms: float
    total_prove_ms: float
    total_verify_ms: float
    total_tool_ms: float


# ============================================================================
# OpenAI-Compatible KV-Prove HTTP Client with Physical Tool Gating
# ============================================================================


class KVProveHTTPClient:
    """Zero-dep HTTP client performing PQ CA chain handshake, local verification, and physical tool gating."""

    def __init__(
        self,
        base_url: str,
        trust_store: RootCATrustStore,
        *,
        verifier: Optional[VerifierBackend] = None,
        timeout_s: float = 60.0,
        api_key: str = "kv-prove-local",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.trust_store = trust_store
        self.verifier: VerifierBackend = verifier if verifier is not None else LeanCliVerifier()
        self.timeout_s = timeout_s
        self.api_key = api_key
        self._pinned_certs: dict[str, ProviderCert] = {}
        self._pinned_manifests: dict[str, ModelManifest] = {}

    def _http_get(self, path: str) -> tuple[int, bytes, dict[str, str]]:
        url = f"{self.base_url}{path}" if path.startswith("/") else path
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, resp.read(), hdrs
        except urllib.error.HTTPError as err:
            hdrs = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
            return err.code, err.read(), hdrs

    def _http_post_json(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[int, bytes, dict[str, str]]:
        url = f"{self.base_url}{path}" if path.startswith("/") else path
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, resp.read(), hdrs
        except urllib.error.HTTPError as err:
            hdrs = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
            return err.code, err.read(), hdrs

    def handshake(
        self,
        model_id: str,
        *,
        expected_policy_hash: Optional[str] = None,
        now: Optional[datetime.datetime] = None,
    ) -> HandshakeResult:
        """Fetch & verify `Root CA -> ProviderCert -> ModelManifest` BEFORE trusting `weight_merkle_root`."""
        t0 = time.perf_counter()
        status_ca, raw_ca, _ = self._http_get("/.well-known/kv-prove/ca-cert")
        if status_ca != 200:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return HandshakeResult(
                verified=False,
                reason=f"GET /.well-known/kv-prove/ca-cert failed with HTTP {status_ca}",
                pki_handshake_ms=ms,
            )

        encoded_model = urllib.parse.quote(model_id, safe="")
        status_m, raw_m, _ = self._http_get(f"/.well-known/kv-prove/models/{encoded_model}")
        if status_m != 200:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return HandshakeResult(
                verified=False,
                reason=f"GET /.well-known/kv-prove/models/{model_id} failed with HTTP {status_m}",
                pki_handshake_ms=ms,
            )

        try:
            ca_doc = json.loads(raw_ca.decode("utf-8"))
            model_doc = json.loads(raw_m.decode("utf-8"))
            ca_cert = ProviderCert.from_dict(ca_doc["provider_cert"])
            model_cert = ProviderCert.from_dict(model_doc["provider_cert"])
            manifest = ModelManifest.from_dict(model_doc["model_manifest"])
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return HandshakeResult(
                verified=False,
                reason=f"malformed PKI handshake payload: {exc}",
                pki_handshake_ms=ms,
            )

        if ca_cert.to_dict() != model_cert.to_dict():
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return HandshakeResult(
                verified=False,
                reason="ProviderCert mismatch between ca-cert and model manifest endpoints",
                pki_handshake_ms=ms,
            )

        ok, reason = verify_trust_chain(
            model_cert,
            manifest,
            self.trust_store,
            expected_model_id=model_id,
            expected_policy_hash=expected_policy_hash,
            now=now,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not ok:
            return HandshakeResult(
                verified=False,
                reason=reason,
                pki_handshake_ms=ms,
                provider_cert=model_cert,
                model_manifest=manifest,
            )

        self._pinned_certs[model_id] = model_cert
        self._pinned_manifests[model_id] = manifest
        return HandshakeResult(
            verified=True,
            reason="ok",
            pki_handshake_ms=ms,
            provider_cert=model_cert,
            model_manifest=manifest,
            pinned_weight_merkle_root=manifest.weight_merkle_root,
        )

    def chat_completion_and_verify(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        session_id: Optional[str] = None,
        prev_kv_hash: Optional[str] = None,
        pos_offset: int = 0,
        expected_turn_idx: int = 0,
        tools: Optional[list[dict[str, Any]]] = None,
        extra_kv_prove: Optional[dict[str, Any]] = None,
    ) -> VerifiedTurnResponse:
        """Send `POST /v1/chat/completions`, download `proof_url`, and verify locally."""
        if model_id not in self._pinned_manifests or model_id not in self._pinned_certs:
            raise RuntimeError(
                f"Model {model_id!r} has not passed PQ CA handshake; call handshake() first!"
            )

        pinned_cert = self._pinned_certs[model_id]
        pinned_manifest = self._pinned_manifests[model_id]
        pinned_root = pinned_manifest.weight_merkle_root

        kv_payload: dict[str, Any] = {"pos_offset": pos_offset}
        if session_id is not None:
            kv_payload["session_id"] = session_id
        if prev_kv_hash is not None:
            kv_payload["prev_kv_hash"] = prev_kv_hash
        if extra_kv_prove:
            kv_payload.update(extra_kv_prove)

        req_body: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "kv_prove": kv_payload,
        }
        if tools is not None:
            req_body["tools"] = tools

        t_turn0 = time.perf_counter()
        t_http0 = time.perf_counter()
        status, raw_resp, resp_headers = self._http_post_json("/v1/chat/completions", req_body)
        http_completion_ms = round((time.perf_counter() - t_http0) * 1000.0, 3)

        def _fail(
            reason: str,
            *,
            completion: Optional[dict[str, Any]] = None,
            kv_in: str = prev_kv_hash or "",
            kv_out: str = "",
            turn_seal: str = "",
            proof_url: str = "",
            proof_bytes_len: int = 0,
            prove_ms_val: float = 0.0,
            verify_ms_val: float = 0.0,
            http_proof_ms_val: float = 0.0,
            rcpt_ms_val: float = 0.0,
            verdict: Optional[VerificationVerdict] = None,
            tool_calls_list: Optional[list[dict[str, Any]]] = None,
        ) -> VerifiedTurnResponse:
            total_ms = round((time.perf_counter() - t_turn0) * 1000.0, 3)
            overhead_ms = round(max(0.0, total_ms - prove_ms_val - verify_ms_val), 3)
            return VerifiedTurnResponse(
                verified=False,
                reason=reason,
                turn_idx=expected_turn_idx,
                session_id=session_id or "",
                kv_in_hash=kv_in,
                kv_out_hash=kv_out,
                next_pos_offset=pos_offset,
                turn_seal=turn_seal,
                proof_url=proof_url,
                proof_bytes=proof_bytes_len,
                completion=completion or {},
                headers=resp_headers,
                tool_calls=tool_calls_list or [],
                verdict=verdict,
                latency=TurnLatencyBreakdown(
                    turn_idx=expected_turn_idx,
                    harness_overhead_ms=overhead_ms,
                    prove_ms=prove_ms_val,
                    verify_ms=verify_ms_val,
                    total_ms=total_ms,
                    http_completion_ms=http_completion_ms,
                    http_proof_fetch_ms=http_proof_ms_val,
                    receipt_verify_ms=rcpt_ms_val,
                ),
            )

        if status != 200:
            return _fail(f"POST /v1/chat/completions returned HTTP {status}")

        try:
            completion = json.loads(raw_resp.decode("utf-8"))
        except Exception as exc:
            return _fail(f"invalid JSON from /v1/chat/completions: {exc}")

        # Extract OpenAI message & kv_prove metadata
        choices = completion.get("choices")
        kv_meta = completion.get("kv_prove")
        if not isinstance(choices, list) or not choices or not isinstance(kv_meta, dict):
            return _fail("missing choices or kv_prove metadata in completion", completion=completion)

        msg = choices[0].get("message", {})
        tool_calls = list(msg.get("tool_calls") or [])
        resp_session_id = str(kv_meta.get("session_id", ""))
        resp_turn_idx = int(kv_meta.get("turn_idx", -1))
        kv_in_hash = str(kv_meta.get("kv_in_hash", ""))
        kv_out_hash = str(kv_meta.get("kv_out_hash", ""))
        next_pos_offset = int(kv_meta.get("next_pos_offset", pos_offset))
        turn_seal = str(kv_meta.get("turn_seal", ""))
        proof_url = str(kv_meta.get("proof_url", ""))
        prove_ms = float(kv_meta.get("prove_ms", 0.0))

        # Check session & KV hash chaining
        if session_id is not None and resp_session_id != session_id:
            return _fail(
                f"session_id mismatch: got {resp_session_id!r}, expected {session_id!r}",
                completion=completion,
                prove_ms_val=prove_ms,
                tool_calls_list=tool_calls,
            )
        if resp_turn_idx != expected_turn_idx:
            return _fail(
                f"turn_idx mismatch: got {resp_turn_idx}, expected {expected_turn_idx}",
                completion=completion,
                prove_ms_val=prove_ms,
                tool_calls_list=tool_calls,
            )
        if prev_kv_hash is not None and not hmac.compare_digest(
            kv_in_hash.lower(), prev_kv_hash.lower()
        ):
            return _fail(
                "kv_in_hash does not chain from previous verified turn's kv_out_hash",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                prove_ms_val=prove_ms,
                tool_calls_list=tool_calls,
            )
        if not hmac.compare_digest(
            str(kv_meta.get("weight_merkle_root", "")).lower(), pinned_root.lower()
        ):
            return _fail(
                "completion weight_merkle_root does not match pinned ModelManifest",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                prove_ms_val=prove_ms,
                tool_calls_list=tool_calls,
            )
        if not proof_url:
            return _fail(
                "completion missing kv_prove.proof_url",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                prove_ms_val=prove_ms,
                tool_calls_list=tool_calls,
            )

        # Download proof blob from proof_url
        t_pf0 = time.perf_counter()
        p_status, proof_bytes, _ = self._http_get(proof_url)
        http_proof_ms = round((time.perf_counter() - t_pf0) * 1000.0, 3)
        if p_status != 200 or not proof_bytes:
            return _fail(
                f"GET {proof_url} failed (HTTP {p_status}, {len(proof_bytes)} bytes)",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                proof_url=proof_url,
                prove_ms_val=prove_ms,
                http_proof_ms_val=http_proof_ms,
                tool_calls_list=tool_calls,
            )

        # Verify PQ WireTurnReceipt binding HTTP response + tool_calls + proof bytes
        t_rcpt0 = time.perf_counter()
        expected_response_hash = compute_response_hash(model_id, msg)
        actual_proof_blob_hash = compute_proof_blob_hash(proof_bytes)
        try:
            receipt = WireTurnReceipt.from_dict(kv_meta["receipt"])
        except Exception as exc:
            rcpt_ms = round((time.perf_counter() - t_rcpt0) * 1000.0, 3)
            return _fail(
                f"malformed WireTurnReceipt: {exc}",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                proof_url=proof_url,
                proof_bytes_len=len(proof_bytes),
                prove_ms_val=prove_ms,
                http_proof_ms_val=http_proof_ms,
                rcpt_ms_val=rcpt_ms,
                tool_calls_list=tool_calls,
            )

        ok_rcpt, reason_rcpt = verify_wire_turn_receipt(
            receipt,
            pinned_cert,
            expected_session_id=resp_session_id,
            expected_turn_idx=expected_turn_idx,
            expected_model_id=model_id,
            expected_weight_merkle_root=pinned_root,
            expected_kv_in_hash=kv_in_hash,
            expected_kv_out_hash=kv_out_hash,
            expected_response_hash=expected_response_hash,
            expected_proof_blob_hash=actual_proof_blob_hash,
        )
        rcpt_ms = round((time.perf_counter() - t_rcpt0) * 1000.0, 3)
        if not ok_rcpt:
            return _fail(
                f"WireTurnReceipt rejected: {reason_rcpt}",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                turn_seal=turn_seal,
                proof_url=proof_url,
                proof_bytes_len=len(proof_bytes),
                prove_ms_val=prove_ms,
                http_proof_ms_val=http_proof_ms,
                rcpt_ms_val=rcpt_ms,
                tool_calls_list=tool_calls,
            )

        # Run pluggable local verifier (`LeanCliVerifier` or `CpVerifyVerifier`)
        verdict = self.verifier.verify_proof(
            proof_bytes=proof_bytes,
            expected_weight_merkle_root=pinned_root,
            expected_kv_in_hash=kv_in_hash,
            expected_kv_out_hash=kv_out_hash,
            expected_response_hash=expected_response_hash,
            context={"completion": completion, "kv_prove": kv_meta},
        )
        if not verdict.accepted:
            return _fail(
                f"local verifier ({self.verifier.name}) rejected: {verdict.reason}",
                completion=completion,
                kv_in=kv_in_hash,
                kv_out=kv_out_hash,
                turn_seal=turn_seal,
                proof_url=proof_url,
                proof_bytes_len=len(proof_bytes),
                prove_ms_val=prove_ms,
                verify_ms_val=verdict.verify_ms,
                http_proof_ms_val=http_proof_ms,
                rcpt_ms_val=rcpt_ms,
                verdict=verdict,
                tool_calls_list=tool_calls,
            )

        total_ms = round((time.perf_counter() - t_turn0) * 1000.0, 3)
        harness_overhead_ms = round(max(0.0, total_ms - prove_ms - verdict.verify_ms), 3)
        return VerifiedTurnResponse(
            verified=True,
            reason="ok",
            turn_idx=resp_turn_idx,
            session_id=resp_session_id,
            kv_in_hash=kv_in_hash,
            kv_out_hash=kv_out_hash,
            next_pos_offset=next_pos_offset,
            turn_seal=turn_seal,
            proof_url=proof_url,
            proof_bytes=int(kv_meta.get("proof_bytes", len(proof_bytes))),
            completion=completion,
            headers=resp_headers,
            tool_calls=tool_calls,
            verdict=verdict,
            latency=TurnLatencyBreakdown(
                turn_idx=resp_turn_idx,
                harness_overhead_ms=harness_overhead_ms,
                prove_ms=prove_ms,
                verify_ms=verdict.verify_ms,
                total_ms=total_ms,
                http_completion_ms=http_completion_ms,
                http_proof_fetch_ms=http_proof_ms,
                receipt_verify_ms=rcpt_ms,
            ),
        )

    def run_gated_tool_session(
        self,
        *,
        model_id: str,
        initial_prompt: str,
        tool_executor: SandboxedToolExecutor,
        max_turns: int = 5,
        expected_policy_hash: Optional[str] = None,
        now: Optional[datetime.datetime] = None,
        extra_kv_prove: Optional[dict[str, Any]] = None,
    ) -> HTTPSessionResult:
        """Run a full multi-turn tool-calling session over HTTP with physical tool gating."""
        hs = self.handshake(model_id, expected_policy_hash=expected_policy_hash, now=now)
        if not hs.verified:
            return HTTPSessionResult(
                session_id="",
                model_id=model_id,
                completed=False,
                aborted=True,
                abort_reason=f"PKI handshake failed: {hs.reason}",
                handshake=hs,
                turns_verified=0,
                tool_executions=tool_executor.execution_count,
                final_kv_hash="",
                turns=[],
                total_harness_overhead_ms=hs.pki_handshake_ms,
                total_prove_ms=0.0,
                total_verify_ms=0.0,
                total_tool_ms=0.0,
            )

        messages: list[dict[str, Any]] = [{"role": "user", "content": initial_prompt}]
        session_id: Optional[str] = None
        prev_kv_hash: Optional[str] = None
        pos_offset = 0
        turns: list[VerifiedTurnResponse] = []
        turns_verified = 0
        aborted = False
        abort_reason = ""

        for turn_idx in range(max_turns):
            vturn = self.chat_completion_and_verify(
                model_id=model_id,
                messages=messages,
                session_id=session_id,
                prev_kv_hash=prev_kv_hash,
                pos_offset=pos_offset,
                expected_turn_idx=turn_idx,
                extra_kv_prove=extra_kv_prove,
            )
            turns.append(vturn)

            # PHYSICAL TOOL GATE: never execute any tool unless local verification passed!
            if not vturn.verified:
                aborted = True
                abort_reason = vturn.reason
                break

            session_id = vturn.session_id
            prev_kv_hash = vturn.kv_out_hash
            pos_offset = vturn.next_pos_offset
            turns_verified += 1

            assistant_msg = vturn.completion["choices"][0]["message"]
            messages.append(assistant_msg)

            if not vturn.tool_calls:
                break

            # Execute verified tool call(s) in sandbox and feed signed result into next turn
            turn_tool_ms = 0.0
            for tc in vturn.tool_calls:
                fn = tc["function"]
                tool_name = str(fn["name"])
                tool_args = json.loads(str(fn["arguments"]))
                result_dict, _res_bytes, _rcpt, t_ms = tool_executor.execute(
                    tool_name,
                    tool_args,
                    turn_id=turn_idx,
                    prev_turn_seal=vturn.turn_seal,
                )
                turn_tool_ms += t_ms
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc["id"]),
                        "name": tool_name,
                        "content": json.dumps(result_dict, sort_keys=True),
                    }
                )
            vturn.latency.tool_ms = round(turn_tool_ms, 3)

        total_overhead = round(
            hs.pki_handshake_ms + sum(t.latency.harness_overhead_ms for t in turns), 3
        )
        total_prove = round(sum(t.latency.prove_ms for t in turns), 3)
        total_verify = round(sum(t.latency.verify_ms for t in turns), 3)
        total_tool = round(sum(t.latency.tool_ms for t in turns), 3)

        return HTTPSessionResult(
            session_id=session_id or "",
            model_id=model_id,
            completed=not aborted,
            aborted=aborted,
            abort_reason=abort_reason,
            handshake=hs,
            turns_verified=turns_verified,
            tool_executions=tool_executor.execution_count,
            final_kv_hash=prev_kv_hash or "",
            turns=turns,
            total_harness_overhead_ms=total_overhead,
            total_prove_ms=total_prove,
            total_verify_ms=total_verify,
            total_tool_ms=total_tool,
        )


def format_http_latency_summary(res: HTTPSessionResult) -> str:
    """Render a crisp 3-way latency breakdown table (`harness_overhead_ms`, `prove_ms`, `verify_ms`)."""
    lines = [
        f"Session {res.session_id or '(aborted)'} | model={res.model_id} | "
        f"verified={res.turns_verified} | tools={res.tool_executions} | "
        f"PKI_handshake={res.handshake.pki_handshake_ms:.2f}ms",
        "Turn | Verified | HarnessOvhd(ms) | Prove(ms) | Verify(ms) | Tool(ms) | Proof(B)",
        "-----+----------+-----------------+-----------+------------+----------+---------",
    ]
    for t in res.turns:
        lines.append(
            f"{t.turn_idx:4d} | {str(t.verified):8s} | {t.latency.harness_overhead_ms:15.2f} | "
            f"{t.latency.prove_ms:9.2f} | {t.latency.verify_ms:10.2f} | "
            f"{t.latency.tool_ms:8.2f} | {t.proof_bytes:8d}"
        )
    lines.append("-----+----------+-----------------+-----------+------------+----------+---------")
    lines.append(
        f"SUM  | {('OK' if res.completed else 'BLOCKED'):8s} | {res.total_harness_overhead_ms:15.2f} | "
        f"{res.total_prove_ms:9.2f} | {res.total_verify_ms:10.2f} | {res.total_tool_ms:8.2f} |"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the KV-Prove OpenAI-compatible HTTP Client with physical tool gating (M5.6)."
    )
    parser.add_argument("--base-url", required=True, help="Server base URL (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--model-id", default="kv-prove-lean-toy-m32b")
    parser.add_argument("--ca-id", default="kv-prove-root-ca-v1")
    parser.add_argument("--ca-pubkey", required=True, help="Pinned Root CA 128-hex PQ public key")
    parser.add_argument("--cp-verify-bin", default=None, help="Optional path to C++ cp_verify binary")
    parser.add_argument("-j", "--threads", type=int, default=1, help="Threads for cp_verify (-j <N>)")
    parser.add_argument("--config-dir", default="config", help="Config dir for cp_verify")
    parser.add_argument("--ivk-dir", default="ivk", help="IVK dir for cp_verify")
    parser.add_argument("--cli-bin", default=None, help="Optional path to Lean kv-prove-cli")
    args = parser.parse_args(argv)

    trust_store = RootCATrustStore({args.ca_id: args.ca_pubkey})
    if args.cp_verify_bin:
        verifier: VerifierBackend = CpVerifyVerifier(
            args.cp_verify_bin,
            threads=args.threads,
            config_dir=args.config_dir,
            ivk_dir=args.ivk_dir,
        )
    else:
        verifier = LeanCliVerifier(cli_bin=args.cli_bin)

    client = KVProveHTTPClient(args.base_url, trust_store, verifier=verifier)
    with tempfile.TemporaryDirectory(prefix="kv_m56_cli_") as tmp:
        from harness.agent_runner import seed_default_sandbox

        sandbox = Path(tmp) / "sandbox"
        seed_default_sandbox(sandbox)
        executor = SandboxedToolExecutor(sandbox)
        res = client.run_gated_tool_session(
            model_id=args.model_id,
            initial_prompt=(
                "Find Q4_BUDGET in the sandbox files, compute the 15% reserve, store it under "
                "q4_reserve_usd, verify the stored value, and record the final approval commit."
            ),
            tool_executor=executor,
            max_turns=5,
        )
        print(format_http_latency_summary(res))
        return 0 if res.completed else 1


__all__ = [
    "VerificationVerdict",
    "VerifierBackend",
    "LeanCliVerifier",
    "CpVerifyVerifier",
    "HandshakeResult",
    "TurnLatencyBreakdown",
    "VerifiedTurnResponse",
    "HTTPSessionResult",
    "KVProveHTTPClient",
    "format_http_latency_summary",
]

if __name__ == "__main__":
    raise SystemExit(main())
