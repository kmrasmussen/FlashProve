"""Pluggable Verifiable Inference + Prover Backends.

Defines the `VerifiableBackend` protocol and three concrete adapters:
1. `LeanToyBackend` (Live Working Today):
   Invokes the compiled Lean `kv-prove-cli` binary (Milestone 3.2b Full 3-Pillar ZK
   prover + verifier) on CPU, returning real proof sizes, real `verifyTurnM32` verdicts,
   real `transcriptSeal` chaining, and real tamper detection (`refusedEmpty`, 0 B).
2. `FlashProveCUDABackend` (Paper #1 — Milestone 6 Adapter):
   Clean subprocess adapter targeting `cp_prove` + `cp_verify` (`sm_89` / `sm_90a`).
3. `VLLMGreenCtxBackend` (Paper #2 — Real `vLLM` + `KV-Prove` Green Contexts):
   Clean adapter targeting `vLLM` + `KV-Prove` via `torch.cuda.ExternalStream` Green
   Contexts (`prover/tests/bench_e2e_stage_aware_l4.py`).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from .crypto_pq_sig import generate_pq_keypair, pq_public_key_from_private
from .tokenizer import PolicySpan
from .tools import ProviderManifest, compute_config_hash, sign_provider_manifest

HARNESS_DIR = Path(__file__).resolve().parent
KV_PROVE_PKG_DIR = HARNESS_DIR.parent
DEFAULT_LEAN_CLI_BIN = KV_PROVE_PKG_DIR / ".lake" / "build" / "bin" / "kv-prove-cli"


@dataclass
class SessionConfig:
    """Backend-agnostic configuration for a verifiable multi-turn session."""

    mode: str = "dense"  # "dense" | "moe"
    policy: str = "mixed"  # "mixed" | "exact"
    num_queries: int = 4
    max_positions: int = 128
    gen_steps: int = 3
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionHandle:
    """Live cryptographic session handle carried across turns."""

    session_id: str
    backend_name: str
    config: SessionConfig
    turns_verified: int = 0
    total_tokens: int = 0
    weight_root: str = ""
    transcript_seal: str = "0" * 64
    provider_manifest: Optional[ProviderManifest] = None
    backend_state: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        """Immutable summary snapshot of verifier-visible `SessionState`."""
        return {
            "session_id": self.session_id,
            "backend_name": self.backend_name,
            "turns_verified": self.turns_verified,
            "total_tokens": self.total_tokens,
            "weight_root": self.weight_root,
            "transcript_seal": self.transcript_seal,
        }


@dataclass
class TurnResult:
    """Result of proving and verifying a single agent turn."""

    turn_idx: int
    output_tokens: list[int]
    proof_bytes: int
    decode_ms: float
    prove_ms: float
    verify_ms: float
    verdict: str  # "accepted" | "refusedEmpty" | "rejected"
    verdict_accepted: bool
    state_unchanged: bool
    turn_seal: str
    trace_root: str = ""
    new_kv_root: str = ""
    post_answer_wait_ms: float = 0.0
    raw_backend_output: dict[str, Any] = field(default_factory=dict)


class VerifiableBackend(ABC):
    """Abstract protocol for pluggable Inference + ZK Prover/Verifier backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def init_session(self, config: SessionConfig) -> SessionHandle:
        ...

    @abstractmethod
    def step_turn(
        self,
        handle: SessionHandle,
        external_tokens: Sequence[int],
        policy_spans: Sequence[PolicySpan],
        *,
        gen_steps: Optional[int] = None,
        tamper_exact_span: bool = False,
        explicit_model_output: Optional[Sequence[int]] = None,
    ) -> TurnResult:
        """Prove and verify Turn `t` BEFORE any tool executes.

        CRITICAL INVARIANT:
            If verification fails (`verdict_accepted == False` or `verdict == "refusedEmpty"`),
            `handle` MUST NOT advance `turns_verified`, `total_tokens`, or `transcript_seal`.
        """
        ...


# ============================================================================
# 1. LeanToyBackend (Live Working Today via `kv-prove-cli`)
# ============================================================================


def _compress_tokens_for_toy_vocab(
    tokens: Sequence[int], vocab_size: int = 16, chunk_len: int = 4
) -> list[int]:
    """Deterministically bind an arbitrary external token list into `chunk_len` toy-vocab IDs.

    Uses BLAKE2b over the full external token sequence so any single-token change in the
    prompt or tool output deterministically changes the toy model's input tokens while
    keeping 5+ turns comfortably within `maxPositions = 128`.
    """
    if not tokens:
        return [0]
    raw = ",".join(str(int(t)) for t in tokens).encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=max(chunk_len, 8), person=b"KVProve/ToyMap").digest()
    return [digest[i] % vocab_size for i in range(chunk_len)]


class LeanToyBackend(VerifiableBackend):
    """Live CPU backend invoking our compiled Lean `kv-prove-cli` binary."""

    TOY_VOCAB = 16

    def __init__(
        self,
        cli_bin: Optional[Path | str] = None,
        pkg_dir: Optional[Path | str] = None,
        timeout_s: int = 60,
        *,
        provider_private_key_hex: Optional[str] = None,
        model_id: str = "kv-prove-lean-toy-m32b",
    ) -> None:
        self.pkg_dir = Path(pkg_dir) if pkg_dir is not None else KV_PROVE_PKG_DIR
        self.cli_bin = Path(cli_bin) if cli_bin is not None else DEFAULT_LEAN_CLI_BIN
        self.timeout_s = timeout_s
        self.model_id = model_id
        if provider_private_key_hex is None:
            kp = generate_pq_keypair()
            self.provider_private_key_hex = kp.private_key_hex
            self.provider_pubkey_hex = kp.public_key_hex
        else:
            self.provider_private_key_hex = provider_private_key_hex
            self.provider_pubkey_hex = pq_public_key_from_private(provider_private_key_hex)
        self._manifest_leaf_idx = 0

    @property
    def name(self) -> str:
        return "lean-toy-m32b"

    def _invoke_cli(self, payload: dict[str, Any]) -> dict[str, Any]:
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

    def init_session(self, config: SessionConfig) -> SessionHandle:
        # Outset handshake: query live Lean model weightRoot (C_M) and config BEFORE Turn 0.
        init_payload = {
            "mode": config.mode,
            "policy": config.policy,
            "numQueries": config.num_queries,
            "maxPositions": config.max_positions,
            "turns": [],
        }
        init_resp = self._invoke_cli(init_payload)
        weight_root = str(init_resp["protocol"]["weightRoot"])
        initial_seal = str(init_resp["sessionState"]["transcriptSeal"])
        config_hash = compute_config_hash(init_resp.get("model", {"mode": config.mode}))

        override = config.extra.get("provider_manifest_override")
        if isinstance(override, ProviderManifest):
            manifest = override
        else:
            leaf_idx = self._manifest_leaf_idx
            self._manifest_leaf_idx += 1
            manifest = sign_provider_manifest(
                self.provider_private_key_hex,
                model_id=self.model_id,
                weight_root=weight_root,
                config_hash=config_hash,
                leaf_idx=leaf_idx,
            )

        return SessionHandle(
            session_id=f"lean-{uuid.uuid4().hex[:12]}",
            backend_name=self.name,
            config=config,
            turns_verified=0,
            total_tokens=0,
            weight_root=weight_root,
            transcript_seal=initial_seal,
            provider_manifest=manifest,
            backend_state={"verified_turns": []},
        )

    def step_turn(
        self,
        handle: SessionHandle,
        external_tokens: Sequence[int],
        policy_spans: Sequence[PolicySpan],
        *,
        gen_steps: Optional[int] = None,
        tamper_exact_span: bool = False,
        explicit_model_output: Optional[Sequence[int]] = None,
    ) -> TurnResult:
        steps = max(2, int(gen_steps if gen_steps is not None else handle.config.gen_steps))
        toy_ext = _compress_tokens_for_toy_vocab(external_tokens, vocab_size=self.TOY_VOCAB)
        verified_turns: list[dict[str, Any]] = list(handle.backend_state["verified_turns"])

        # Choose Lean CLI policy mode from PolicySpan list
        has_clipped = any(sp.policy == "clippedGap" for sp in policy_spans)
        cli_policy = "mixed" if (has_clipped and handle.config.policy == "mixed") else "exact"

        turn_idx = len(verified_turns)
        t_decode0 = time.perf_counter()

        if tamper_exact_span and explicit_model_output is None:
            # First obtain the honest greedy output for this turn, then tamper an `.exact` token
            # (index -1 is always `.exact` in both `"mixed"` and `"exact"` policies).
            probe_payload = {
                "mode": handle.config.mode,
                "policy": cli_policy,
                "numQueries": handle.config.num_queries,
                "maxPositions": handle.config.max_positions,
                "turns": verified_turns + [{"externalInput": toy_ext, "genSteps": steps}],
            }
            probe_resp = self._invoke_cli(probe_payload)
            honest_out = list(probe_resp["turns"][-1]["modelOutput"])
            if not honest_out:
                raise RuntimeError("Lean CLI returned empty modelOutput during tamper probe")
            tampered_out = list(honest_out)
            tampered_out[-1] = (tampered_out[-1] + 1) % self.TOY_VOCAB
            candidate_turn: dict[str, Any] = {
                "externalInput": toy_ext,
                "modelOutput": tampered_out,
            }
        elif explicit_model_output is not None:
            candidate_turn = {
                "externalInput": toy_ext,
                "modelOutput": [int(x) % self.TOY_VOCAB for x in explicit_model_output],
            }
        else:
            candidate_turn = {"externalInput": toy_ext, "genSteps": steps}

        payload = {
            "mode": handle.config.mode,
            "policy": cli_policy,
            "numQueries": handle.config.num_queries,
            "maxPositions": handle.config.max_positions,
            "turns": verified_turns + [candidate_turn],
        }
        resp = self._invoke_cli(payload)
        wall_ms = (time.perf_counter() - t_decode0) * 1000.0

        turn_info = resp["turns"][-1]
        verdict = str(turn_info["verdict"])
        accepted = bool(turn_info["verifyAccept"]) and verdict == "accepted"
        prove_ms = float(turn_info["proveMs"])
        verify_ms = float(turn_info["verifyMs"])
        decode_ms = round(max(0.01, wall_ms - prove_ms - verify_ms), 3)
        proof_bytes = int(turn_info["verdictBytes"])
        out_tokens = [int(t) for t in turn_info["modelOutput"]]
        state_unchanged = bool(turn_info["stateUnchanged"])

        if not handle.weight_root:
            handle.weight_root = str(resp["protocol"]["weightRoot"])

        if accepted:
            # Commit verified turn into handle's SessionState
            committed_turn = {
                "externalInput": toy_ext,
                "modelOutput": out_tokens,
            }
            handle.backend_state["verified_turns"] = verified_turns + [committed_turn]
            sess = resp["sessionState"]
            handle.turns_verified = int(sess["turnsVerified"])
            handle.total_tokens = int(sess["totalTokens"])
            handle.transcript_seal = str(sess["transcriptSeal"])
            turn_seal = handle.transcript_seal
        else:
            # Cryptographic rejection: SessionState MUST remain unchanged!
            turn_seal = handle.transcript_seal

        return TurnResult(
            turn_idx=turn_idx,
            output_tokens=out_tokens,
            proof_bytes=proof_bytes,
            decode_ms=decode_ms,
            prove_ms=prove_ms,
            verify_ms=verify_ms,
            verdict=verdict,
            verdict_accepted=accepted,
            state_unchanged=state_unchanged,
            turn_seal=turn_seal,
            trace_root=str(turn_info.get("traceRoot", "")),
            new_kv_root=str(turn_info.get("newKVRoot", "")),
            post_answer_wait_ms=round(prove_ms + verify_ms, 3),
            raw_backend_output={
                "protocol": resp["protocol"],
                "sessionState": resp["sessionState"],
                "turn": {k: v for k, v in turn_info.items() if k != "newKVBlock"},
            },
        )


# ============================================================================
# 2. FlashProveCUDABackend (Paper #1 — Milestone 6 Adapter)
# ============================================================================


class FlashProveCUDABackend(VerifiableBackend):
    """Subprocess adapter targeting CUDA `cp_prove` + `cp_verify` (`sm_89` / `sm_90a`).

    Milestone 6 integration contract:
      - `cp_prove --weights <dir> --arch <sm_89|sm_90a> --manifest <turn.json> --proof-out <turn.proof>`
      - `cp_verify --weights <dir> --manifest <turn.json> --proof-in <turn.proof>`
    """

    def __init__(
        self,
        *,
        cp_prove_bin: Path | str = "prover/build/cp_prove",
        cp_verify_bin: Path | str = "prover/build/cp_verify",
        weights_dir: Path | str = "weights/llama-3.1-8b-int",
        arch: str = "sm_89",
        work_dir: Optional[Path | str] = None,
    ) -> None:
        if arch not in ("sm_89", "sm_90a"):
            raise ValueError(f"Unsupported CUDA arch {arch!r}; expected 'sm_89' or 'sm_90a'")
        self.cp_prove_bin = Path(cp_prove_bin)
        self.cp_verify_bin = Path(cp_verify_bin)
        self.weights_dir = Path(weights_dir)
        self.arch = arch
        self.work_dir = Path(work_dir) if work_dir is not None else None

    @property
    def name(self) -> str:
        return f"flashprove-cuda-{self.arch}"

    def check_available(self) -> tuple[bool, str]:
        if not self.cp_prove_bin.is_file():
            return False, f"cp_prove binary not found at {self.cp_prove_bin}"
        if not self.cp_verify_bin.is_file():
            return False, f"cp_verify binary not found at {self.cp_verify_bin}"
        return True, "ok"

    def init_session(self, config: SessionConfig) -> SessionHandle:
        session_dir = (
            self.work_dir
            if self.work_dir is not None
            else Path(tempfile.mkdtemp(prefix="kv_prove_cuda_"))
        )
        session_dir.mkdir(parents=True, exist_ok=True)
        return SessionHandle(
            session_id=f"cuda-{uuid.uuid4().hex[:12]}",
            backend_name=self.name,
            config=config,
            backend_state={"session_dir": str(session_dir), "kv_roots": []},
        )

    def step_turn(
        self,
        handle: SessionHandle,
        external_tokens: Sequence[int],
        policy_spans: Sequence[PolicySpan],
        *,
        gen_steps: Optional[int] = None,
        tamper_exact_span: bool = False,
        explicit_model_output: Optional[Sequence[int]] = None,
    ) -> TurnResult:
        ok, reason = self.check_available()
        if not ok:
            raise FileNotFoundError(
                f"FlashProveCUDABackend unavailable ({reason}). "
                "Build Milestone 6 CUDA binaries `cp_prove` and `cp_verify` first."
            )

        session_dir = Path(handle.backend_state["session_dir"])
        turn_idx = handle.turns_verified
        manifest_path = session_dir / f"turn_{turn_idx}_manifest.json"
        proof_path = session_dir / f"turn_{turn_idx}.proof"

        manifest = {
            "session_id": handle.session_id,
            "turn_idx": turn_idx,
            "prev_seal": handle.transcript_seal,
            "external_tokens": [int(t) for t in external_tokens],
            "policy_spans": [sp.to_dict() for sp in policy_spans],
            "gen_steps": gen_steps if gen_steps is not None else handle.config.gen_steps,
            "tamper_exact_span": tamper_exact_span,
            "explicit_model_output": (
                [int(t) for t in explicit_model_output]
                if explicit_model_output is not None
                else None
            ),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        t_prove0 = time.perf_counter()
        prove_proc = subprocess.run(
            [
                str(self.cp_prove_bin),
                "--weights",
                str(self.weights_dir),
                "--arch",
                self.arch,
                "--manifest",
                str(manifest_path),
                "--proof-out",
                str(proof_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        prove_ms = round((time.perf_counter() - t_prove0) * 1000.0, 3)
        prove_out = json.loads(prove_proc.stdout.decode("utf-8") or "{}")

        if prove_proc.returncode != 0 or not proof_path.is_file():
            return TurnResult(
                turn_idx=turn_idx,
                output_tokens=list(prove_out.get("output_tokens", [])),
                proof_bytes=0,
                decode_ms=float(prove_out.get("decode_ms", 0.0)),
                prove_ms=prove_ms,
                verify_ms=0.0,
                verdict="refusedEmpty",
                verdict_accepted=False,
                state_unchanged=True,
                turn_seal=handle.transcript_seal,
                raw_backend_output=prove_out,
            )

        t_ver0 = time.perf_counter()
        ver_proc = subprocess.run(
            [
                str(self.cp_verify_bin),
                "--weights",
                str(self.weights_dir),
                "--manifest",
                str(manifest_path),
                "--proof-in",
                str(proof_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        verify_ms = round((time.perf_counter() - t_ver0) * 1000.0, 3)
        ver_out = json.loads(ver_proc.stdout.decode("utf-8") or "{}")
        accepted = ver_proc.returncode == 0 and bool(ver_out.get("accept", False))
        proof_bytes = proof_path.stat().st_size

        out_tokens = [int(t) for t in prove_out.get("output_tokens", [])]
        if accepted:
            handle.turns_verified += 1
            handle.total_tokens += len(external_tokens) + len(out_tokens)
            handle.transcript_seal = str(ver_out.get("transcript_seal", handle.transcript_seal))

        return TurnResult(
            turn_idx=turn_idx,
            output_tokens=out_tokens,
            proof_bytes=proof_bytes,
            decode_ms=float(prove_out.get("decode_ms", 0.0)),
            prove_ms=prove_ms,
            verify_ms=verify_ms,
            verdict="accepted" if accepted else "rejected",
            verdict_accepted=accepted,
            state_unchanged=not accepted,
            turn_seal=handle.transcript_seal,
            trace_root=str(ver_out.get("trace_root", "")),
            new_kv_root=str(ver_out.get("new_kv_root", "")),
            post_answer_wait_ms=round(prove_ms + verify_ms, 3),
            raw_backend_output={"prove": prove_out, "verify": ver_out},
        )


# ============================================================================
# 3. VLLMGreenCtxBackend (Paper #2 — Real `vLLM` + `KV-Prove` Green Contexts)
# ============================================================================


class VLLMGreenCtxBackend(VerifiableBackend):
    """Adapter targeting `vLLM` + `KV-Prove` via `torch.cuda.ExternalStream` Green Contexts.

    Mirrors `prover/tests/bench_e2e_stage_aware_l4.py`:
      - Partitions GPU SMs into a Decode Green Context (`decode_sm_count`) and a
        Prover Green Context (`prove_sm_count`) via `cuGreenCtxCreate`.
      - Wraps each Green Context stream with `torch.cuda.ExternalStream` so `vLLM`
        token decode overlaps asynchronously with `KV-Prove` proving.
      - Reports `post_answer_wait_ms = max(0.0, prove_tail_ms) + verify_ms`.
    """

    def __init__(
        self,
        *,
        model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
        decode_sm_count: int = 40,
        prove_sm_count: int = 18,
        bench_script: Path | str = "prover/tests/bench_e2e_stage_aware_l4.py",
    ) -> None:
        self.model_name = model_name
        self.decode_sm_count = decode_sm_count
        self.prove_sm_count = prove_sm_count
        self.bench_script = Path(bench_script)

    @property
    def name(self) -> str:
        return f"vllm-greenctx-{self.decode_sm_count}d-{self.prove_sm_count}p"

    def check_available(self) -> tuple[bool, str]:
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                return False, "CUDA GPU not available"
        except ImportError:
            return False, "PyTorch not installed"
        try:
            import vllm  # type: ignore  # noqa: F401
        except ImportError:
            return False, "vLLM not installed"
        return True, "ok"

    def init_session(self, config: SessionConfig) -> SessionHandle:
        return SessionHandle(
            session_id=f"vllm-gc-{uuid.uuid4().hex[:12]}",
            backend_name=self.name,
            config=config,
            backend_state={
                "model_name": self.model_name,
                "decode_sm_count": self.decode_sm_count,
                "prove_sm_count": self.prove_sm_count,
                "bench_script": str(self.bench_script),
            },
        )

    def step_turn(
        self,
        handle: SessionHandle,
        external_tokens: Sequence[int],
        policy_spans: Sequence[PolicySpan],
        *,
        gen_steps: Optional[int] = None,
        tamper_exact_span: bool = False,
        explicit_model_output: Optional[Sequence[int]] = None,
    ) -> TurnResult:
        ok, reason = self.check_available()
        if not ok:
            raise RuntimeError(
                f"VLLMGreenCtxBackend unavailable ({reason}). "
                f"Run on a CUDA GPU with vLLM + Green Contexts ({self.bench_script})."
            )
        raise NotImplementedError(
            "Wire live vLLM ExternalStream Green Context runtime via "
            f"{self.bench_script} on target GPU node."
        )
