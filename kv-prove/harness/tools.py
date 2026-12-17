"""Real Sandboxed Tool Executor + Post-Quantum Signed ProviderManifest & InputReceipt Chain.

100% pure post-quantum hash-based cryptography (zero ECC/discrete-log assumptions):
1. `ProviderManifest`, `sign_provider_manifest`, `verify_provider_manifest`:
   Post-quantum `pq_hash_sig` (Merkle-WOTS+ / BLAKE2b-256, FIPS 205 SLH-DSA drop-in)
   Provider Model Commitment Handshake binding
   `(model_id, weight_root, config_hash, provider_pubkey_hex, issued_at)` to the
   provider's pinned public key BEFORE Turn 0 inference begins.
2. `SandboxedToolExecutor`: deterministic tools operating strictly inside an isolated
   sandbox directory:
   - `calculator(expr)`: safe AST arithmetic evaluator (no `eval()`).
   - `kv_store_get(key)` / `kv_store_put(key, val)`: JSON KV store inside sandbox.
   - `file_search(query)`: deterministic UTF-8 text search strictly inside sandbox.
   Tracks `execution_count` and `execution_log` so the Pre-Action Cryptographic Gate
   can be audited for physical tool blocking.
3. `InputReceipt`, `sign_input_receipt`, `verify_input_receipt`:
   Matches `KVProve/Protocol.lean` and `KVProve/Crypto.lean` using 32-byte BLAKE2b
   digests and supports BOTH post-quantum authentication modes:
   - `auth_mode="pq_hash_sig"` (**asymmetric PQ public-key**, third-party auditable
     offline using only `signer_pubkey_hex`)
   - `auth_mode="blake2b_mac"` (**symmetric PQ keyed BLAKE2b MAC**, for local client-run
     tool runtimes)
   binding `(turn_id, prev_turn_seal, tool_name, args_hash, result_hash, signer_id)`
   plus explicit **args-to-previous-turn-output binding** so a malicious server cannot
   substitute tool arguments or forge tool results.
"""

from __future__ import annotations

import ast
import datetime
import hashlib
import hmac
import json
import operator
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .crypto_pq_sig import (
    PQ_SIG_SCHEME_NAME,
    generate_pq_keypair,
    pq_public_key_from_private,
    pq_sign_hex,
    pq_verify_hex,
)


# Domain separation tags matching KVProve/Crypto.lean conventions
DOMAIN_ARGS = b"KVProve/Args"
DOMAIN_RESULT = b"KVProve/Result"
DOMAIN_MAC = b"KVProve/MAC"
DOMAIN_CONFIG = b"KVProve/ModelConfig"
DOMAIN_PROVIDER_MANIFEST = b"KVProve/ProviderManifest/PQ/v1"
DOMAIN_RECEIPT_PQ_SIG = b"KVProve/InputReceipt/PQHashSig/v1"


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding for hashing & signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def blake2b_digest(domain: bytes, data: bytes) -> bytes:
    """32-byte domain-separated BLAKE2b digest."""
    h = hashlib.blake2b(digest_size=32)
    h.update(struct.pack("<Q", len(domain)))
    h.update(domain)
    h.update(data)
    return h.digest()


def blake2b_keyed_mac(key: bytes, domain: bytes, message: bytes) -> bytes:
    """32-byte keyed BLAKE2b MAC (RFC 7693 keyed mode, key <= 64 bytes)."""
    norm_key = key if len(key) <= 64 else hashlib.blake2b(key, digest_size=32).digest()
    h = hashlib.blake2b(key=norm_key, digest_size=32)
    h.update(struct.pack("<Q", len(domain)))
    h.update(domain)
    h.update(message)
    return h.digest()


def hash_tool_args(tool_name: str, tool_args: dict[str, Any]) -> str:
    """32-byte hex digest of canonical `(tool_name, tool_args)`."""
    payload = canonical_json_bytes({"tool": tool_name, "args": tool_args})
    return blake2b_digest(DOMAIN_ARGS, payload).hex()


def hash_result_bytes(result_bytes: bytes) -> str:
    """32-byte hex digest of raw tool output bytes."""
    return blake2b_digest(DOMAIN_RESULT, result_bytes).hex()


def compute_config_hash(config_obj: Any) -> str:
    """32-byte BLAKE2b hex digest of canonical model/session configuration JSON."""
    return blake2b_digest(DOMAIN_CONFIG, canonical_json_bytes(config_obj)).hex()


# ============================================================================
# Provider Model Commitment Handshake (`ProviderManifest` — Post-Quantum)
# ============================================================================


@dataclass(frozen=True)
class ProviderManifest:
    """Post-quantum `pq_hash_sig`-signed Provider Model Commitment Handshake (verified BEFORE Turn 0).

    Binds the model's cryptographic weight root `C_M` (`weight_root`) and model
    configuration digest (`config_hash`) to the provider's pinned post-quantum public key.
    """

    model_id: str
    weight_root: str
    config_hash: str
    provider_pubkey_hex: str
    issued_at: str
    signature_hex: str
    sig_scheme: str = PQ_SIG_SCHEME_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "weight_root": self.weight_root,
            "config_hash": self.config_hash,
            "provider_pubkey_hex": self.provider_pubkey_hex,
            "issued_at": self.issued_at,
            "signature_hex": self.signature_hex,
            "sig_scheme": self.sig_scheme,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProviderManifest":
        return cls(
            model_id=str(d["model_id"]),
            weight_root=str(d["weight_root"]),
            config_hash=str(d["config_hash"]),
            provider_pubkey_hex=str(d["provider_pubkey_hex"]),
            issued_at=str(d["issued_at"]),
            signature_hex=str(d["signature_hex"]),
            sig_scheme=str(d.get("sig_scheme", PQ_SIG_SCHEME_NAME)),
        )


def _provider_manifest_signing_message(
    model_id: str,
    weight_root: str,
    config_hash: str,
    provider_pubkey_hex: str,
    issued_at: str,
    sig_scheme: str = PQ_SIG_SCHEME_NAME,
) -> bytes:
    payload = canonical_json_bytes(
        {
            "model_id": model_id,
            "weight_root": weight_root,
            "config_hash": config_hash,
            "provider_pubkey_hex": provider_pubkey_hex.lower(),
            "issued_at": issued_at,
            "sig_scheme": sig_scheme,
        }
    )
    return struct.pack("<Q", len(DOMAIN_PROVIDER_MANIFEST)) + DOMAIN_PROVIDER_MANIFEST + payload


def sign_provider_manifest(
    private_key_hex: str,
    *,
    model_id: str,
    weight_root: str,
    config_hash: str,
    issued_at: Optional[str] = None,
    leaf_idx: int = 0,
) -> ProviderManifest:
    """Sign a `ProviderManifest` using the provider's post-quantum `pq_hash_sig` private key."""
    pubkey_hex = pq_public_key_from_private(private_key_hex)
    ts = (
        issued_at
        if issued_at is not None
        else datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    msg = _provider_manifest_signing_message(
        model_id=model_id,
        weight_root=weight_root,
        config_hash=config_hash,
        provider_pubkey_hex=pubkey_hex,
        issued_at=ts,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )
    sig_hex = pq_sign_hex(private_key_hex, msg, leaf_idx=leaf_idx)
    return ProviderManifest(
        model_id=model_id,
        weight_root=weight_root,
        config_hash=config_hash,
        provider_pubkey_hex=pubkey_hex,
        issued_at=ts,
        signature_hex=sig_hex,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )


def verify_provider_manifest(
    manifest: ProviderManifest,
    expected_weight_root: str,
    expected_pubkey_hex: str,
    *,
    expected_model_id: Optional[str] = None,
    expected_config_hash: Optional[str] = None,
) -> tuple[bool, str]:
    """Verify a `ProviderManifest` against `expected_weight_root` (`C_M`) and trusted pubkey.

    Returns `(True, "ok")` if every cryptographic check passes, else `(False, reason)`.
    """
    if manifest.sig_scheme != PQ_SIG_SCHEME_NAME:
        return (
            False,
            f"unsupported manifest sig_scheme {manifest.sig_scheme!r}; expected {PQ_SIG_SCHEME_NAME!r}",
        )
    if not expected_weight_root:
        return (False, "expected_weight_root is empty; cannot verify model commitment C_M")
    if not expected_pubkey_hex:
        return (False, "expected_pubkey_hex is empty; cannot verify provider identity")

    norm_expected_pk = expected_pubkey_hex.lower()
    norm_manifest_pk = manifest.provider_pubkey_hex.lower()
    if not hmac.compare_digest(norm_manifest_pk, norm_expected_pk):
        return (
            False,
            "provider_pubkey_hex mismatch: manifest key does not match trusted provider pubkey",
        )

    if not hmac.compare_digest(manifest.weight_root, expected_weight_root):
        return (
            False,
            f"weight_root mismatch: manifest C_M={manifest.weight_root[:16]}... "
            f"!= session C_M={expected_weight_root[:16]}...",
        )

    if expected_model_id is not None and manifest.model_id != expected_model_id:
        return (
            False,
            f"model_id mismatch: got {manifest.model_id!r}, expected {expected_model_id!r}",
        )

    if expected_config_hash is not None and not hmac.compare_digest(
        manifest.config_hash, expected_config_hash
    ):
        return (False, "config_hash mismatch: model configuration digest does not match")

    msg = _provider_manifest_signing_message(
        model_id=manifest.model_id,
        weight_root=manifest.weight_root,
        config_hash=manifest.config_hash,
        provider_pubkey_hex=norm_manifest_pk,
        issued_at=manifest.issued_at,
        sig_scheme=manifest.sig_scheme,
    )
    if not pq_verify_hex(norm_expected_pk, msg, manifest.signature_hex):
        return (
            False,
            "pq_hash_sig provider manifest signature verification failed: forged manifest",
        )

    return (True, "ok")


# ============================================================================
# Cryptographic Tool InputReceipt (`pq_hash_sig` PQ Public-Key or `blake2b_mac`)
# ============================================================================


@dataclass(frozen=True)
class InputReceipt:
    """Cryptographic receipt authenticating a tool execution result fed into Turn `t+1`.

    Binds:
      - `turn_id`: the verified turn `t` that emitted the `<tool_call>`
      - `prev_turn_seal`: Turn `t`'s 32-byte verified `transcriptSeal`
      - `tool_name`: invoked tool name
      - `args_hash`: `BLAKE2b("KVProve/Args", canonical(tool_name, tool_args))`
      - `result_hash`: `BLAKE2b("KVProve/Result", result_bytes)`
      - `signer_id`: tool runtime identity
      - `mac`: keyed BLAKE2b MAC (when `auth_mode == "blake2b_mac"`)
      - `auth_mode`: `"pq_hash_sig"` (third-party auditable PQ public-key) or `"blake2b_mac"` (symmetric)
      - `signature_hex`: Merkle-WOTS+ BLAKE2b signature hex (when `auth_mode == "pq_hash_sig"`)
      - `signer_pubkey_hex`: 64-byte `pq_hash_sig` public key hex (when `auth_mode == "pq_hash_sig"`)
    """

    turn_id: int
    prev_turn_seal: str
    tool_name: str
    args_hash: str
    result_hash: str
    signer_id: str
    mac: str
    auth_mode: str = "blake2b_mac"
    signature_hex: str = ""
    signer_pubkey_hex: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "prev_turn_seal": self.prev_turn_seal,
            "tool_name": self.tool_name,
            "args_hash": self.args_hash,
            "result_hash": self.result_hash,
            "signer_id": self.signer_id,
            "mac": self.mac,
            "auth_mode": self.auth_mode,
            "signature_hex": self.signature_hex,
            "signer_pubkey_hex": self.signer_pubkey_hex,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InputReceipt":
        return cls(
            turn_id=int(d["turn_id"]),
            prev_turn_seal=str(d["prev_turn_seal"]),
            tool_name=str(d["tool_name"]),
            args_hash=str(d["args_hash"]),
            result_hash=str(d["result_hash"]),
            signer_id=str(d["signer_id"]),
            mac=str(d.get("mac", "")),
            auth_mode=str(d.get("auth_mode", "blake2b_mac")),
            signature_hex=str(d.get("signature_hex", "")),
            signer_pubkey_hex=str(d.get("signer_pubkey_hex", "")),
        )


def _receipt_mac_message(
    turn_id: int,
    prev_turn_seal: str,
    tool_name: str,
    args_hash: str,
    result_hash: str,
    signer_id: str,
) -> bytes:
    seal_b = prev_turn_seal.encode("utf-8")
    tool_b = tool_name.encode("utf-8")
    args_b = bytes.fromhex(args_hash)
    res_b = bytes.fromhex(result_hash)
    signer_b = signer_id.encode("utf-8")
    return (
        struct.pack("<Q", turn_id)
        + struct.pack("<Q", len(seal_b))
        + seal_b
        + struct.pack("<Q", len(tool_b))
        + tool_b
        + args_b
        + res_b
        + struct.pack("<Q", len(signer_b))
        + signer_b
    )


def _receipt_pq_sig_message(
    turn_id: int,
    prev_turn_seal: str,
    tool_name: str,
    args_hash: str,
    result_hash: str,
    signer_id: str,
    signer_pubkey_hex: str,
) -> bytes:
    body = _receipt_mac_message(
        turn_id, prev_turn_seal, tool_name, args_hash, result_hash, signer_id
    )
    pk_b = bytes.fromhex(signer_pubkey_hex)
    return (
        struct.pack("<Q", len(DOMAIN_RECEIPT_PQ_SIG))
        + DOMAIN_RECEIPT_PQ_SIG
        + body
        + struct.pack("<Q", len(pk_b))
        + pk_b
    )


def sign_input_receipt(
    mac_key: Optional[bytes] = None,
    *,
    turn_id: int,
    prev_turn_seal: str,
    tool_name: str,
    tool_args: dict[str, Any],
    result_bytes: bytes,
    signer_id: str = "kv-prove-sandbox-v1",
    auth_mode: str = "blake2b_mac",
    pq_private_key_hex: Optional[str] = None,
    leaf_idx: Optional[int] = None,
) -> InputReceipt:
    """Sign a cryptographic `InputReceipt` with `pq_hash_sig` or keyed BLAKE2b MAC."""
    a_hash = hash_tool_args(tool_name, tool_args)
    r_hash = hash_result_bytes(result_bytes)

    if auth_mode == "blake2b_mac":
        if mac_key is None:
            raise ValueError("mac_key is required for auth_mode='blake2b_mac'")
        msg = _receipt_mac_message(turn_id, prev_turn_seal, tool_name, a_hash, r_hash, signer_id)
        mac_hex = blake2b_keyed_mac(mac_key, DOMAIN_MAC, msg).hex()
        return InputReceipt(
            turn_id=turn_id,
            prev_turn_seal=prev_turn_seal,
            tool_name=tool_name,
            args_hash=a_hash,
            result_hash=r_hash,
            signer_id=signer_id,
            mac=mac_hex,
            auth_mode="blake2b_mac",
            signature_hex="",
            signer_pubkey_hex="",
        )

    if auth_mode == PQ_SIG_SCHEME_NAME:
        if not pq_private_key_hex:
            raise ValueError("pq_private_key_hex is required for auth_mode='pq_hash_sig'")
        pubkey_hex = pq_public_key_from_private(pq_private_key_hex)
        msg = _receipt_pq_sig_message(
            turn_id, prev_turn_seal, tool_name, a_hash, r_hash, signer_id, pubkey_hex
        )
        idx = turn_id if leaf_idx is None else leaf_idx
        sig_hex = pq_sign_hex(pq_private_key_hex, msg, leaf_idx=idx)
        return InputReceipt(
            turn_id=turn_id,
            prev_turn_seal=prev_turn_seal,
            tool_name=tool_name,
            args_hash=a_hash,
            result_hash=r_hash,
            signer_id=signer_id,
            mac="",
            auth_mode=PQ_SIG_SCHEME_NAME,
            signature_hex=sig_hex,
            signer_pubkey_hex=pubkey_hex,
        )

    raise ValueError(f"Unsupported receipt auth_mode: {auth_mode!r}")


def verify_input_receipt_pq_signature(
    receipt: InputReceipt,
    *,
    expected_pubkey_hex: Optional[str] = None,
) -> tuple[bool, str]:
    """Verify the post-quantum `pq_hash_sig` public-key signature on an `InputReceipt`."""
    if receipt.auth_mode != PQ_SIG_SCHEME_NAME:
        return (False, f"expected auth_mode={PQ_SIG_SCHEME_NAME!r}, got {receipt.auth_mode!r}")
    if not receipt.signer_pubkey_hex:
        return (False, "receipt missing signer_pubkey_hex")
    norm_receipt_pk = receipt.signer_pubkey_hex.lower()
    if expected_pubkey_hex is not None:
        norm_expected_pk = expected_pubkey_hex.lower()
        if not hmac.compare_digest(norm_receipt_pk, norm_expected_pk):
            return (
                False,
                "signer_pubkey_hex mismatch: receipt key does not match trusted tool pubkey",
            )
        verify_pk = norm_expected_pk
    else:
        verify_pk = norm_receipt_pk

    try:
        msg = _receipt_pq_sig_message(
            receipt.turn_id,
            receipt.prev_turn_seal,
            receipt.tool_name,
            receipt.args_hash,
            receipt.result_hash,
            receipt.signer_id,
            norm_receipt_pk,
        )
    except ValueError as exc:
        return (False, f"malformed hex digest in pq_hash_sig receipt: {exc}")

    if not pq_verify_hex(verify_pk, msg, receipt.signature_hex):
        return (False, "pq_hash_sig signature verification failed: forged or corrupted receipt")

    return (True, "ok")


def verify_input_receipt(
    mac_key: Optional[bytes],
    receipt: InputReceipt,
    *,
    expected_turn_id: int,
    expected_prev_turn_seal: str,
    expected_tool_name: str,
    expected_tool_args: dict[str, Any],
    result_bytes: bytes,
    expected_pubkey_hex: Optional[str] = None,
) -> tuple[bool, str]:
    """Verify receipt authenticity (`pq_hash_sig` or `blake2b_mac`) & args-to-turn binding.

    Returns `(True, "ok")` if every cryptographic check passes, else `(False, reason)`.
    """
    if receipt.turn_id != expected_turn_id:
        return (
            False,
            f"turn_id mismatch: got {receipt.turn_id}, expected {expected_turn_id}",
        )

    if not hmac.compare_digest(receipt.prev_turn_seal, expected_prev_turn_seal):
        return (False, "prev_turn_seal mismatch: receipt not bound to verified Turn t seal")

    if receipt.tool_name != expected_tool_name:
        return (
            False,
            f"tool_name mismatch: got {receipt.tool_name!r}, expected {expected_tool_name!r}",
        )

    expected_args_hash = hash_tool_args(expected_tool_name, expected_tool_args)
    if not hmac.compare_digest(receipt.args_hash, expected_args_hash):
        return (
            False,
            "args_hash mismatch: tool arguments do not match verified Turn t <tool_call>",
        )

    expected_result_hash = hash_result_bytes(result_bytes)
    if not hmac.compare_digest(receipt.result_hash, expected_result_hash):
        return (False, "result_hash mismatch: tool output bytes were tampered")

    if receipt.auth_mode == "blake2b_mac":
        if mac_key is None:
            return (False, "mac_key is required to verify auth_mode='blake2b_mac' receipt")
        try:
            msg = _receipt_mac_message(
                receipt.turn_id,
                receipt.prev_turn_seal,
                receipt.tool_name,
                receipt.args_hash,
                receipt.result_hash,
                receipt.signer_id,
            )
        except ValueError as exc:
            return (False, f"malformed hex digest in receipt: {exc}")

        expected_mac = blake2b_keyed_mac(mac_key, DOMAIN_MAC, msg).hex()
        if not hmac.compare_digest(receipt.mac, expected_mac):
            return (False, "BLAKE2b MAC verification failed: forged or corrupted receipt")
        return (True, "ok")

    if receipt.auth_mode == PQ_SIG_SCHEME_NAME:
        return verify_input_receipt_pq_signature(
            receipt, expected_pubkey_hex=expected_pubkey_hex
        )

    return (False, f"unsupported receipt auth_mode: {receipt.auth_mode!r}")


# ============================================================================
# Safe Deterministic AST Calculator (zero eval())
# ============================================================================

_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large in safe calculator")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
        and not node.keywords
    ):
        args = [_eval_ast_node(a) for a in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported expression construct: {type(node).__name__}")


def safe_calculate(expr: str) -> float | int:
    """Safely evaluate an arithmetic expression without `eval()`."""
    tree = ast.parse(expr.strip(), mode="eval")
    return _eval_ast_node(tree)


# ============================================================================
# Sandboxed Tool Executor
# ============================================================================


class SandboxedToolExecutor:
    """Deterministic tool executor confined strictly to `sandbox_dir`."""

    def __init__(
        self,
        sandbox_dir: Path | str,
        *,
        mac_key: bytes = b"kv-prove-m55-tool-mac-key-32byte",
        signer_id: str = "kv-prove-sandbox-v1",
        auth_mode: str = "blake2b_mac",
        pq_private_key_hex: Optional[str] = None,
    ) -> None:
        if auth_mode not in ("blake2b_mac", PQ_SIG_SCHEME_NAME):
            raise ValueError(
                f"Unsupported auth_mode {auth_mode!r}; expected 'blake2b_mac' or {PQ_SIG_SCHEME_NAME!r}"
            )
        self.sandbox_dir = Path(sandbox_dir).resolve()
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.kv_path = self.sandbox_dir / "kv_store.json"
        self.mac_key = mac_key
        self.signer_id = signer_id
        self.auth_mode = auth_mode
        self._pq_leaf_idx: int = 0
        if auth_mode == PQ_SIG_SCHEME_NAME:
            if pq_private_key_hex is None:
                kp = generate_pq_keypair()
                self.pq_private_key_hex: Optional[str] = kp.private_key_hex
                self.pq_pubkey_hex: str = kp.public_key_hex
            else:
                self.pq_private_key_hex = pq_private_key_hex
                self.pq_pubkey_hex = pq_public_key_from_private(pq_private_key_hex)
        else:
            self.pq_private_key_hex = pq_private_key_hex
            self.pq_pubkey_hex = (
                pq_public_key_from_private(pq_private_key_hex)
                if pq_private_key_hex is not None
                else ""
            )
        self.execution_count: int = 0
        self.execution_log: list[dict[str, Any]] = []

    def _assert_in_sandbox(self, path: Path) -> Path:
        resolved = path.resolve()
        try:
            resolved.relative_to(self.sandbox_dir)
        except ValueError as exc:
            raise PermissionError(
                f"Sandbox escape blocked: {resolved} is outside {self.sandbox_dir}"
            ) from exc
        return resolved

    def _load_kv(self) -> dict[str, str]:
        if not self.kv_path.is_file():
            return {}
        data = json.loads(self.kv_path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}

    def _save_kv(self, store: dict[str, str]) -> None:
        self.kv_path.write_text(
            json.dumps(store, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

    def calculator(self, expr: str) -> dict[str, Any]:
        value = safe_calculate(expr)
        return {"ok": True, "expr": expr, "result": value}

    def kv_store_get(self, key: str) -> dict[str, Any]:
        store = self._load_kv()
        found = key in store
        return {"ok": True, "key": key, "found": found, "val": store.get(key)}

    def kv_store_put(self, key: str, val: str) -> dict[str, Any]:
        store = self._load_kv()
        store[str(key)] = str(val)
        self._save_kv(store)
        return {"ok": True, "key": str(key), "val": str(val), "stored": True}

    def file_search(self, query: str) -> dict[str, Any]:
        matches: list[dict[str, Any]] = []
        for path in sorted(self.sandbox_dir.rglob("*")):
            if not path.is_file():
                continue
            # Never follow symlinks outside sandbox
            self._assert_in_sandbox(path)
            if path.name == "kv_store.json":
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = str(path.relative_to(self.sandbox_dir))
            for line_no, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    matches.append({"file": rel, "line": line_no, "text": line.strip()})
        return {"ok": True, "query": query, "matches": matches}

    def execute(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        *,
        turn_id: int,
        prev_turn_seal: str,
    ) -> tuple[dict[str, Any], bytes, InputReceipt, float]:
        """Execute a tool inside the sandbox and return `(result_dict, result_bytes, receipt, tool_ms)`."""
        t0 = time.perf_counter()
        if tool_name == "calculator":
            result = self.calculator(str(tool_args["expr"]))
        elif tool_name == "kv_store_get":
            result = self.kv_store_get(str(tool_args["key"]))
        elif tool_name == "kv_store_put":
            result = self.kv_store_put(str(tool_args["key"]), str(tool_args["val"]))
        elif tool_name == "file_search":
            result = self.file_search(str(tool_args["query"]))
        else:
            raise ValueError(f"Unknown sandboxed tool: {tool_name!r}")

        tool_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        result_bytes = canonical_json_bytes(result)
        leaf_idx = self._pq_leaf_idx
        if self.auth_mode == PQ_SIG_SCHEME_NAME:
            self._pq_leaf_idx += 1
        receipt = sign_input_receipt(
            self.mac_key,
            turn_id=turn_id,
            prev_turn_seal=prev_turn_seal,
            tool_name=tool_name,
            tool_args=tool_args,
            result_bytes=result_bytes,
            signer_id=self.signer_id,
            auth_mode=self.auth_mode,
            pq_private_key_hex=self.pq_private_key_hex,
            leaf_idx=leaf_idx,
        )

        self.execution_count += 1
        self.execution_log.append(
            {
                "turn_id": turn_id,
                "tool": tool_name,
                "args": tool_args,
                "result": result,
                "tool_ms": tool_ms,
                "receipt": receipt.to_dict(),
            }
        )
        return result, result_bytes, receipt, tool_ms
