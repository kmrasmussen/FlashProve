"""Real Sandboxed Tool Executor + Signed BLAKE2b `InputReceipt` Chain.

Implements:
1. `SandboxedToolExecutor`: deterministic tools operating strictly inside an isolated
   sandbox directory:
   - `calculator(expr)`: safe AST arithmetic evaluator (no `eval()`).
   - `kv_store_get(key)` / `kv_store_put(key, val)`: JSON KV store inside sandbox.
   - `file_search(query)`: deterministic UTF-8 text search strictly inside sandbox.
   Tracks `execution_count` and `execution_log` so the Pre-Action Cryptographic Gate
   can be audited for physical tool blocking.
2. `InputReceipt`, `sign_input_receipt`, `verify_input_receipt`:
   Matches `KVProve/Protocol.lean` and `KVProve/Crypto.lean` using 32-byte BLAKE2b
   digests and keyed BLAKE2b MACs binding:
   `(turn_id, prev_turn_seal, tool_name, args_hash, result_hash, signer_id, mac)`
   plus explicit **args-to-previous-turn-output binding** so a malicious server cannot
   substitute tool arguments or forge tool results.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import operator
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


# Domain separation tags matching KVProve/Crypto.lean conventions
DOMAIN_ARGS = b"KVProve/Args"
DOMAIN_RESULT = b"KVProve/Result"
DOMAIN_MAC = b"KVProve/MAC"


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
      - `mac`: keyed BLAKE2b MAC over all fields above
    """

    turn_id: int
    prev_turn_seal: str
    tool_name: str
    args_hash: str
    result_hash: str
    signer_id: str
    mac: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "prev_turn_seal": self.prev_turn_seal,
            "tool_name": self.tool_name,
            "args_hash": self.args_hash,
            "result_hash": self.result_hash,
            "signer_id": self.signer_id,
            "mac": self.mac,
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
            mac=str(d["mac"]),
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


def sign_input_receipt(
    mac_key: bytes,
    *,
    turn_id: int,
    prev_turn_seal: str,
    tool_name: str,
    tool_args: dict[str, Any],
    result_bytes: bytes,
    signer_id: str = "kv-prove-sandbox-v1",
) -> InputReceipt:
    """Sign a cryptographic `InputReceipt` with keyed BLAKE2b."""
    a_hash = hash_tool_args(tool_name, tool_args)
    r_hash = hash_result_bytes(result_bytes)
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
    )


def verify_input_receipt(
    mac_key: bytes,
    receipt: InputReceipt,
    *,
    expected_turn_id: int,
    expected_prev_turn_seal: str,
    expected_tool_name: str,
    expected_tool_args: dict[str, Any],
    result_bytes: bytes,
) -> tuple[bool, str]:
    """Verify both receipt authenticity (BLAKE2b MAC) and args-to-previous-turn binding.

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
    ) -> None:
        self.sandbox_dir = Path(sandbox_dir).resolve()
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.kv_path = self.sandbox_dir / "kv_store.json"
        self.mac_key = mac_key
        self.signer_id = signer_id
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
        receipt = sign_input_receipt(
            self.mac_key,
            turn_id=turn_id,
            prev_turn_seal=prev_turn_seal,
            tool_name=tool_name,
            tool_args=tool_args,
            result_bytes=result_bytes,
            signer_id=self.signer_id,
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
