"""Post-Quantum Hash-Based Public-Key Signatures (`pq_hash_sig`, Merkle-WOTS+ / BLAKE2b-256).

FlashProve / KV-Prove is an end-to-end **post-quantum hash-based** proof system
(BLAKE2b + Reed-Solomon + Sumcheck, zero discrete-log / ECC assumptions). This module
provides a 100% post-quantum, zero-external-dependency hash-based public-key signature
scheme matching FlashProve's single hash-only cryptographic assumption:

- **Algorithm**: XMSS-style **Merkle-WOTS+ over BLAKE2b-256** (RFC 8391 design)
  - Hash output `n = 32` bytes (256-bit BLAKE2b -> 128-bit post-quantum security)
  - Winternitz parameter `w = 16` (`l1 = 64` message nibbles + `l2 = 3` checksum nibbles = 67 chains)
  - Randomized per-message hashing (`msg_rand`) for second-preimage resistance
  - Default Merkle tree height `H = 5` (`2^5 = 32` distinct one-time leaf keys under a
    single static 64-byte public key `pub_root || pub_seed`)
- **Production drop-in**: **NIST FIPS 205 (SLH-DSA / SPHINCS+)** plugs into the exact
  same `SignatureScheme` interface for stateless unlimited-signature deployments.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

PQ_SIG_SCHEME_NAME: str = "pq_hash_sig"

# ============================================================================
# Merkle-WOTS+ (BLAKE2b-256, w = 16) Constants & Primitives
# ============================================================================

_WOTS_W = 16
_WOTS_L1 = 64  # 32-byte digest -> 64 base-16 nibbles
_WOTS_L2 = 3  # max checksum = 64 * 15 = 960 < 16^3 = 4096
_WOTS_LEN = _WOTS_L1 + _WOTS_L2  # 67 chains
_DEFAULT_MERKLE_HEIGHT = 5  # 2^5 = 32 one-time signatures per keypair

_DOM_WOTS_SK = b"KVProve/WOTS+/SK/v1"
_DOM_WOTS_CHAIN = b"KVProve/WOTS+/Chain/v1"
_DOM_WOTS_LEAF = b"KVProve/WOTS+/Leaf/v1"
_DOM_WOTS_NODE = b"KVProve/WOTS+/Node/v1"
_DOM_WOTS_MSG = b"KVProve/WOTS+/Msg/v1"
_DOM_WOTS_RAND = b"KVProve/WOTS+/Rand/v1"


def _b2b(domain: bytes, data: bytes, *, key: bytes = b"") -> bytes:
    h = hashlib.blake2b(key=key, digest_size=32) if key else hashlib.blake2b(digest_size=32)
    h.update(struct.pack("<H", len(domain)))
    h.update(domain)
    h.update(data)
    return h.digest()


def _wots_chain(
    val: bytes,
    start: int,
    steps: int,
    *,
    pub_seed: bytes,
    leaf_idx: int,
    chain_idx: int,
) -> bytes:
    out = val
    prefix = pub_seed + struct.pack("<IH", leaf_idx, chain_idx)
    for j in range(start, start + steps):
        out = _b2b(_DOM_WOTS_CHAIN, prefix + struct.pack("<B", j) + out)
    return out


def _wots_sk_elem(sk_seed: bytes, leaf_idx: int, chain_idx: int) -> bytes:
    return _b2b(_DOM_WOTS_SK, struct.pack("<IH", leaf_idx, chain_idx), key=sk_seed)


def _wots_leaf_hash(sk_seed: bytes, pub_seed: bytes, leaf_idx: int) -> bytes:
    pks = bytearray()
    for c in range(_WOTS_LEN):
        sk_c = _wots_sk_elem(sk_seed, leaf_idx, c)
        pk_c = _wots_chain(
            sk_c, 0, _WOTS_W - 1, pub_seed=pub_seed, leaf_idx=leaf_idx, chain_idx=c
        )
        pks.extend(pk_c)
    return _b2b(_DOM_WOTS_LEAF, pub_seed + struct.pack("<I", leaf_idx) + bytes(pks))


def _msg_to_base16_with_checksum(digest: bytes) -> list[int]:
    """Convert 32-byte digest into 64 base-16 nibbles + 3 checksum nibbles."""
    nibbles: list[int] = []
    for byte in digest:
        nibbles.append((byte >> 4) & 0xF)
        nibbles.append(byte & 0xF)
    csum = sum((_WOTS_W - 1) - x for x in nibbles)
    nibbles.append((csum >> 8) & 0xF)
    nibbles.append((csum >> 4) & 0xF)
    nibbles.append(csum & 0xF)
    return nibbles


def _merkle_node_hash(pub_seed: bytes, level: int, pos: int, left: bytes, right: bytes) -> bytes:
    return _b2b(_DOM_WOTS_NODE, pub_seed + struct.pack("<BI", level, pos) + left + right)


def _build_merkle_tree(
    sk_seed: bytes, pub_seed: bytes, height: int
) -> list[list[bytes]]:
    """Build full Merkle tree over `2**height` WOTS+ leaves. Returns levels[0..height]."""
    num_leaves = 1 << height
    level0 = [_wots_leaf_hash(sk_seed, pub_seed, i) for i in range(num_leaves)]
    levels: list[list[bytes]] = [level0]
    cur = level0
    for lvl in range(height):
        nxt: list[bytes] = []
        for pos in range(0, len(cur), 2):
            nxt.append(_merkle_node_hash(pub_seed, lvl + 1, pos >> 1, cur[pos], cur[pos + 1]))
        levels.append(nxt)
        cur = nxt
    return levels


def _decode_pq_private_key(private_key_hex: str) -> tuple[bytes, bytes, int]:
    raw = bytes.fromhex(private_key_hex)
    if len(raw) != 65:
        raise ValueError(f"pq_hash_sig private key must be 65 bytes (130 hex), got {len(raw)}")
    sk_seed = raw[:32]
    pub_seed = raw[32:64]
    height = raw[64]
    if height < 1 or height > 10:
        raise ValueError(f"pq_hash_sig Merkle height must be in [1, 10], got {height}")
    return sk_seed, pub_seed, height


def _decode_pq_public_key(public_key_hex: str) -> Optional[tuple[bytes, bytes]]:
    try:
        raw = bytes.fromhex(public_key_hex)
    except ValueError:
        return None
    if len(raw) != 64:
        return None
    return raw[:32], raw[32:64]  # (pub_root, pub_seed)


# ============================================================================
# Pluggable Post-Quantum `SignatureScheme` Interface (FIPS 205 SLH-DSA ready)
# ============================================================================


@dataclass(frozen=True)
class PQKeypair:
    """Post-quantum hash-based keypair (`pq_hash_sig`, hex-encoded)."""

    scheme: str
    private_key_hex: str
    public_key_hex: str


class SignatureScheme(ABC):
    """Abstract post-quantum public-key signature interface (SLH-DSA / Merkle-WOTS+)."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def generate_keypair(self, seed: Optional[bytes] = None) -> PQKeypair:
        ...

    @abstractmethod
    def public_key_from_private(self, private_key_hex: str) -> str:
        ...

    @abstractmethod
    def sign(self, private_key_hex: str, message: bytes, *, leaf_idx: int = 0) -> str:
        ...

    @abstractmethod
    def verify(self, public_key_hex: str, message: bytes, signature_hex: str) -> bool:
        ...


class PQHashSignatureScheme(SignatureScheme):
    """Post-Quantum Merkle-WOTS+ (BLAKE2b-256, w=16) hash-based signature scheme.

    Zero external dependencies; 128-bit post-quantum security under the exact same
    BLAKE2b hash-only assumption as FlashProve / KV-Prove.
    Production drop-in: NIST FIPS 205 (SLH-DSA / SPHINCS+).
    """

    def __init__(self, height: int = _DEFAULT_MERKLE_HEIGHT) -> None:
        if height < 1 or height > 10:
            raise ValueError(f"Merkle height must be in [1, 10], got {height}")
        self.height = height
        self._tree_cache: dict[str, list[list[bytes]]] = {}

    @property
    def name(self) -> str:
        return PQ_SIG_SCHEME_NAME

    def _get_tree(self, private_key_hex: str) -> list[list[bytes]]:
        norm = private_key_hex.lower()
        tree = self._tree_cache.get(norm)
        if tree is None:
            sk_seed, pub_seed, height = _decode_pq_private_key(norm)
            tree = _build_merkle_tree(sk_seed, pub_seed, height)
            self._tree_cache[norm] = tree
        return tree

    def generate_keypair(self, seed: Optional[bytes] = None) -> PQKeypair:
        if seed is None:
            sk_seed = os.urandom(32)
            pub_seed = os.urandom(32)
        else:
            raw = bytes(seed)
            if len(raw) == 64:
                sk_seed, pub_seed = raw[:32], raw[32:]
            elif len(raw) == 32:
                sk_seed = _b2b(b"KVProve/WOTS+/DeriveSK", raw)
                pub_seed = _b2b(b"KVProve/WOTS+/DerivePub", raw)
            else:
                raise ValueError(f"Seed must be 32 or 64 bytes, got {len(raw)}")

        priv_hex = (sk_seed + pub_seed + bytes([self.height])).hex()
        tree = _build_merkle_tree(sk_seed, pub_seed, self.height)
        self._tree_cache[priv_hex] = tree
        pub_hex = (tree[-1][0] + pub_seed).hex()
        return PQKeypair(
            scheme=self.name,
            private_key_hex=priv_hex,
            public_key_hex=pub_hex,
        )

    def public_key_from_private(self, private_key_hex: str) -> str:
        _, pub_seed, _ = _decode_pq_private_key(private_key_hex)
        tree = self._get_tree(private_key_hex)
        return (tree[-1][0] + pub_seed).hex()

    def sign(self, private_key_hex: str, message: bytes, *, leaf_idx: int = 0) -> str:
        sk_seed, pub_seed, height = _decode_pq_private_key(private_key_hex)
        max_leaves = 1 << height
        if leaf_idx < 0 or leaf_idx >= max_leaves:
            raise ValueError(
                f"pq_hash_sig leaf_idx={leaf_idx} out of range [0, {max_leaves - 1}]"
            )

        tree = self._get_tree(private_key_hex)
        msg_rand = _b2b(_DOM_WOTS_RAND, struct.pack("<I", leaf_idx) + message, key=sk_seed)
        msg_digest = _b2b(
            _DOM_WOTS_MSG, pub_seed + struct.pack("<I", leaf_idx) + msg_rand + message
        )
        digits = _msg_to_base16_with_checksum(msg_digest)

        sig = bytearray()
        sig.append(height)
        sig.extend(struct.pack("<I", leaf_idx))
        sig.extend(msg_rand)

        for c, d_val in enumerate(digits):
            sk_c = _wots_sk_elem(sk_seed, leaf_idx, c)
            sig_c = _wots_chain(
                sk_c, 0, d_val, pub_seed=pub_seed, leaf_idx=leaf_idx, chain_idx=c
            )
            sig.extend(sig_c)

        idx = leaf_idx
        for lvl in range(height):
            sib = idx ^ 1
            sig.extend(tree[lvl][sib])
            idx >>= 1

        return bytes(sig).hex()

    def verify(self, public_key_hex: str, message: bytes, signature_hex: str) -> bool:
        decoded_pk = _decode_pq_public_key(public_key_hex)
        if decoded_pk is None:
            return False
        pub_root, pub_seed = decoded_pk

        try:
            sig = bytes.fromhex(signature_hex)
        except ValueError:
            return False

        header_len = 1 + 4 + 32
        if len(sig) < header_len + _WOTS_LEN * 32:
            return False

        height = sig[0]
        if height < 1 or height > 10:
            return False
        expected_len = header_len + (_WOTS_LEN + height) * 32
        if len(sig) != expected_len:
            return False

        leaf_idx = struct.unpack("<I", sig[1:5])[0]
        if leaf_idx >= (1 << height):
            return False
        msg_rand = sig[5:37]

        msg_digest = _b2b(
            _DOM_WOTS_MSG, pub_seed + struct.pack("<I", leaf_idx) + msg_rand + message
        )
        digits = _msg_to_base16_with_checksum(msg_digest)

        offset = header_len
        pks = bytearray()
        for c, d_val in enumerate(digits):
            sig_c = sig[offset : offset + 32]
            offset += 32
            pk_c = _wots_chain(
                sig_c,
                d_val,
                (_WOTS_W - 1) - d_val,
                pub_seed=pub_seed,
                leaf_idx=leaf_idx,
                chain_idx=c,
            )
            pks.extend(pk_c)

        node = _b2b(_DOM_WOTS_LEAF, pub_seed + struct.pack("<I", leaf_idx) + bytes(pks))

        idx = leaf_idx
        for lvl in range(height):
            sib_hash = sig[offset : offset + 32]
            offset += 32
            if (idx & 1) == 0:
                left, right = node, sib_hash
            else:
                left, right = sib_hash, node
            node = _merkle_node_hash(pub_seed, lvl + 1, idx >> 1, left, right)
            idx >>= 1

        return hmac.compare_digest(node, pub_root)


# Default singleton instance
DEFAULT_PQ_SCHEME = PQHashSignatureScheme()


def generate_pq_keypair(seed: Optional[bytes] = None) -> PQKeypair:
    """Generate a post-quantum `pq_hash_sig` keypair."""
    return DEFAULT_PQ_SCHEME.generate_keypair(seed=seed)


def pq_public_key_from_private(private_key_hex: str) -> str:
    """Derive the 64-byte hex public key (`pub_root || pub_seed`) from a `pq_hash_sig` private key."""
    return DEFAULT_PQ_SCHEME.public_key_from_private(private_key_hex)


def pq_sign_hex(private_key_hex: str, message: bytes, *, leaf_idx: int = 0) -> str:
    """Sign `message` at Merkle leaf `leaf_idx` with `pq_hash_sig`."""
    return DEFAULT_PQ_SCHEME.sign(private_key_hex, message, leaf_idx=leaf_idx)


def pq_verify_hex(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verify a `pq_hash_sig` signature against `public_key_hex`."""
    return DEFAULT_PQ_SCHEME.verify(public_key_hex, message, signature_hex)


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
]
