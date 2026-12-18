"""2-Tier Post-Quantum Hash-Based PKI / CA Trust Chain (Milestone 5.6).

Zero ECC, zero RSA, zero external dependencies — 100% hash-based post-quantum
cryptography built on `crypto_pq_sig.py` (Merkle-WOTS+ over BLAKE2b-256,
128-bit PQ security, NIST FIPS 205 SLH-DSA drop-in interface):

  Tier 0 (Pinned in Client Trust Store):
    Root CA (`RootCATrustStore`) — analogous to browser/OS root CAs.
    Clients pin `(ca_id -> ca_pq_pubkey)` out-of-band.

  Tier 1 (Signed by Root CA):
    `ProviderCert(provider_id, provider_pq_pubkey, valid_from, valid_until, ca_id, ca_signature)`
    Certifies a model provider's post-quantum public key for a bounded validity window.

  Tier 2 (Signed by Provider):
    `ModelManifest(model_id, weight_merkle_root, policy_hash, provider_id, provider_signature)`
    Binds a specific model identifier, its cryptographic weight Merkle root `C_M`,
    and its verification policy hash to the certified provider.

Clients MUST run `verify_trust_chain(provider_cert, model_manifest, trust_store)`
BEFORE trusting any `weight_merkle_root` (`C_M`) or executing any tool call!
"""

from __future__ import annotations

import datetime
import hmac
import struct
from dataclasses import dataclass
from typing import Any, Optional

from .crypto_pq_sig import (
    PQ_SIG_SCHEME_NAME,
    PQHashSignatureScheme,
    PQKeypair,
    pq_public_key_from_private,
    pq_sign_hex,
    pq_verify_hex,
)
from .tools import blake2b_digest, canonical_json_bytes

DOMAIN_PROVIDER_CERT = b"KVProve/PKI/ProviderCert/PQ/v1"
DOMAIN_MODEL_MANIFEST = b"KVProve/PKI/ModelManifest/PQ/v1"
DOMAIN_POLICY_HASH = b"KVProve/PKI/PolicyHash/v1"


def format_utc_iso8601(dt: datetime.datetime) -> str:
    """Format a timezone-aware datetime as canonical UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    else:
        dt = dt.astimezone(datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_iso8601(ts: str) -> datetime.datetime:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware UTC datetime."""
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must include UTC timezone: {ts!r}")
    return dt.astimezone(datetime.timezone.utc)


def compute_policy_hash(policy_obj: Any) -> str:
    """32-byte BLAKE2b hex digest of canonical model verification policy JSON."""
    return blake2b_digest(DOMAIN_POLICY_HASH, canonical_json_bytes(policy_obj)).hex()


# ============================================================================
# Tier 0: Client-Pinned Root CA Trust Store
# ============================================================================


class RootCATrustStore:
    """Pinned client-side Root CA trust store (`ca_id -> ca_pq_pubkey_hex`)."""

    def __init__(self, pinned_cas: Optional[dict[str, str]] = None) -> None:
        self._cas: dict[str, str] = {}
        if pinned_cas:
            for ca_id, pubkey_hex in pinned_cas.items():
                self.add_root_ca(ca_id, pubkey_hex)

    def add_root_ca(self, ca_id: str, ca_pq_pubkey: str) -> None:
        if not ca_id:
            raise ValueError("ca_id must be non-empty")
        norm = ca_pq_pubkey.strip().lower()
        if len(norm) != 128:
            raise ValueError(
                f"Root CA pq_hash_sig public key must be 64 bytes (128 hex), got {len(norm)} hex"
            )
        bytes.fromhex(norm)  # validate hex
        self._cas[ca_id] = norm

    def get_ca_pubkey(self, ca_id: str) -> Optional[str]:
        return self._cas.get(ca_id)

    def has_ca(self, ca_id: str) -> bool:
        return ca_id in self._cas

    def list_ca_ids(self) -> list[str]:
        return sorted(self._cas.keys())


# ============================================================================
# Tier 1: Root-CA-Signed Provider Certificate
# ============================================================================


@dataclass(frozen=True)
class ProviderCert:
    """Post-quantum Root-CA-signed certificate binding `provider_id` to `provider_pq_pubkey`."""

    provider_id: str
    provider_pq_pubkey: str
    valid_from: str
    valid_until: str
    ca_signature: str
    ca_id: str = "kv-prove-root-ca-v1"
    sig_scheme: str = PQ_SIG_SCHEME_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "ca_id": self.ca_id,
            "provider_id": self.provider_id,
            "provider_pq_pubkey": self.provider_pq_pubkey,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "ca_signature": self.ca_signature,
            "sig_scheme": self.sig_scheme,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProviderCert":
        return cls(
            ca_id=str(d.get("ca_id", "kv-prove-root-ca-v1")),
            provider_id=str(d["provider_id"]),
            provider_pq_pubkey=str(d["provider_pq_pubkey"]),
            valid_from=str(d["valid_from"]),
            valid_until=str(d["valid_until"]),
            ca_signature=str(d["ca_signature"]),
            sig_scheme=str(d.get("sig_scheme", PQ_SIG_SCHEME_NAME)),
        )


def _provider_cert_signing_message(
    *,
    ca_id: str,
    provider_id: str,
    provider_pq_pubkey: str,
    valid_from: str,
    valid_until: str,
    sig_scheme: str = PQ_SIG_SCHEME_NAME,
) -> bytes:
    payload = canonical_json_bytes(
        {
            "ca_id": ca_id,
            "provider_id": provider_id,
            "provider_pq_pubkey": provider_pq_pubkey.lower(),
            "valid_from": valid_from,
            "valid_until": valid_until,
            "sig_scheme": sig_scheme,
        }
    )
    return struct.pack("<Q", len(DOMAIN_PROVIDER_CERT)) + DOMAIN_PROVIDER_CERT + payload


def sign_provider_cert(
    ca_private_key_hex: str,
    *,
    provider_id: str,
    provider_pq_pubkey: str,
    valid_from: str,
    valid_until: str,
    ca_id: str = "kv-prove-root-ca-v1",
    leaf_idx: int = 0,
) -> ProviderCert:
    """Sign a `ProviderCert` with the Root CA's post-quantum private key."""
    # Validate timestamps early
    t_from = parse_utc_iso8601(valid_from)
    t_until = parse_utc_iso8601(valid_until)
    if t_until <= t_from:
        raise ValueError(f"valid_until ({valid_until}) must be after valid_from ({valid_from})")

    norm_pk = provider_pq_pubkey.strip().lower()
    msg = _provider_cert_signing_message(
        ca_id=ca_id,
        provider_id=provider_id,
        provider_pq_pubkey=norm_pk,
        valid_from=valid_from,
        valid_until=valid_until,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )
    sig_hex = pq_sign_hex(ca_private_key_hex, msg, leaf_idx=leaf_idx)
    return ProviderCert(
        ca_id=ca_id,
        provider_id=provider_id,
        provider_pq_pubkey=norm_pk,
        valid_from=valid_from,
        valid_until=valid_until,
        ca_signature=sig_hex,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )


def verify_provider_cert(
    cert: ProviderCert,
    trust_store: RootCATrustStore,
    *,
    now: Optional[datetime.datetime] = None,
) -> tuple[bool, str]:
    """Verify a `ProviderCert` against the client's pinned `RootCATrustStore` and wall clock."""
    if cert.sig_scheme != PQ_SIG_SCHEME_NAME:
        return (
            False,
            f"unsupported ProviderCert sig_scheme {cert.sig_scheme!r}; expected {PQ_SIG_SCHEME_NAME!r}",
        )
    if not cert.provider_id:
        return (False, "ProviderCert missing provider_id")

    ca_pubkey = trust_store.get_ca_pubkey(cert.ca_id)
    if ca_pubkey is None:
        return (False, f"untrusted Root CA: ca_id={cert.ca_id!r} not in client trust store")

    try:
        t_from = parse_utc_iso8601(cert.valid_from)
        t_until = parse_utc_iso8601(cert.valid_until)
    except ValueError as exc:
        return (False, f"invalid ProviderCert validity timestamp: {exc}")

    if t_until <= t_from:
        return (False, "invalid ProviderCert validity window: valid_until <= valid_from")

    check_time = (
        datetime.datetime.now(datetime.timezone.utc)
        if now is None
        else (
            now.replace(tzinfo=datetime.timezone.utc)
            if now.tzinfo is None
            else now.astimezone(datetime.timezone.utc)
        )
    )
    if check_time < t_from:
        return (
            False,
            f"ProviderCert not yet valid: now={format_utc_iso8601(check_time)} < valid_from={cert.valid_from}",
        )
    if check_time > t_until:
        return (
            False,
            f"ProviderCert expired: now={format_utc_iso8601(check_time)} > valid_until={cert.valid_until}",
        )

    msg = _provider_cert_signing_message(
        ca_id=cert.ca_id,
        provider_id=cert.provider_id,
        provider_pq_pubkey=cert.provider_pq_pubkey,
        valid_from=cert.valid_from,
        valid_until=cert.valid_until,
        sig_scheme=cert.sig_scheme,
    )
    if not pq_verify_hex(ca_pubkey, msg, cert.ca_signature):
        return (False, "ProviderCert CA pq_hash_sig verification failed: tampered or forged cert")

    return (True, "ok")


# ============================================================================
# Tier 2: Provider-Signed Model Manifest
# ============================================================================


@dataclass(frozen=True)
class ModelManifest:
    """Post-quantum provider-signed manifest binding `model_id` to `weight_merkle_root` (`C_M`)."""

    model_id: str
    weight_merkle_root: str
    policy_hash: str
    provider_id: str
    provider_signature: str
    issued_at: str = ""
    sig_scheme: str = PQ_SIG_SCHEME_NAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "weight_merkle_root": self.weight_merkle_root,
            "policy_hash": self.policy_hash,
            "provider_id": self.provider_id,
            "provider_signature": self.provider_signature,
            "issued_at": self.issued_at,
            "sig_scheme": self.sig_scheme,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelManifest":
        return cls(
            model_id=str(d["model_id"]),
            weight_merkle_root=str(d["weight_merkle_root"]),
            policy_hash=str(d["policy_hash"]),
            provider_id=str(d["provider_id"]),
            provider_signature=str(d["provider_signature"]),
            issued_at=str(d.get("issued_at", "")),
            sig_scheme=str(d.get("sig_scheme", PQ_SIG_SCHEME_NAME)),
        )


def _model_manifest_signing_message(
    *,
    model_id: str,
    weight_merkle_root: str,
    policy_hash: str,
    provider_id: str,
    issued_at: str,
    sig_scheme: str = PQ_SIG_SCHEME_NAME,
) -> bytes:
    payload = canonical_json_bytes(
        {
            "model_id": model_id,
            "weight_merkle_root": weight_merkle_root.lower(),
            "policy_hash": policy_hash.lower(),
            "provider_id": provider_id,
            "issued_at": issued_at,
            "sig_scheme": sig_scheme,
        }
    )
    return struct.pack("<Q", len(DOMAIN_MODEL_MANIFEST)) + DOMAIN_MODEL_MANIFEST + payload


def sign_model_manifest(
    provider_private_key_hex: str,
    *,
    model_id: str,
    weight_merkle_root: str,
    policy_hash: str,
    provider_id: str,
    issued_at: Optional[str] = None,
    leaf_idx: int = 0,
) -> ModelManifest:
    """Sign a `ModelManifest` using the certified provider's post-quantum private key."""
    ts = (
        issued_at
        if issued_at is not None
        else format_utc_iso8601(datetime.datetime.now(datetime.timezone.utc))
    )
    norm_root = weight_merkle_root.strip().lower()
    norm_policy = policy_hash.strip().lower()
    msg = _model_manifest_signing_message(
        model_id=model_id,
        weight_merkle_root=norm_root,
        policy_hash=norm_policy,
        provider_id=provider_id,
        issued_at=ts,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )
    sig_hex = pq_sign_hex(provider_private_key_hex, msg, leaf_idx=leaf_idx)
    return ModelManifest(
        model_id=model_id,
        weight_merkle_root=norm_root,
        policy_hash=norm_policy,
        provider_id=provider_id,
        provider_signature=sig_hex,
        issued_at=ts,
        sig_scheme=PQ_SIG_SCHEME_NAME,
    )


def verify_model_manifest(
    manifest: ModelManifest,
    provider_cert: ProviderCert,
    *,
    expected_model_id: Optional[str] = None,
    expected_policy_hash: Optional[str] = None,
) -> tuple[bool, str]:
    """Verify a `ModelManifest` against an already-verified `ProviderCert`."""
    if manifest.sig_scheme != PQ_SIG_SCHEME_NAME:
        return (
            False,
            f"unsupported ModelManifest sig_scheme {manifest.sig_scheme!r}; expected {PQ_SIG_SCHEME_NAME!r}",
        )
    if not manifest.weight_merkle_root:
        return (False, "ModelManifest missing weight_merkle_root")
    if manifest.provider_id != provider_cert.provider_id:
        return (
            False,
            f"ModelManifest provider_id mismatch: manifest={manifest.provider_id!r} "
            f"!= cert={provider_cert.provider_id!r}",
        )
    if expected_model_id is not None and manifest.model_id != expected_model_id:
        return (
            False,
            f"ModelManifest model_id mismatch: got {manifest.model_id!r}, expected {expected_model_id!r}",
        )
    if expected_policy_hash is not None and not hmac.compare_digest(
        manifest.policy_hash.lower(), expected_policy_hash.lower()
    ):
        return (
            False,
            "ModelManifest policy_hash mismatch: model policy does not match client expectation",
        )

    msg = _model_manifest_signing_message(
        model_id=manifest.model_id,
        weight_merkle_root=manifest.weight_merkle_root,
        policy_hash=manifest.policy_hash,
        provider_id=manifest.provider_id,
        issued_at=manifest.issued_at,
        sig_scheme=manifest.sig_scheme,
    )
    if not pq_verify_hex(provider_cert.provider_pq_pubkey, msg, manifest.provider_signature):
        return (
            False,
            "ModelManifest provider pq_hash_sig verification failed: tampered or forged manifest",
        )

    return (True, "ok")


def verify_trust_chain(
    provider_cert: ProviderCert,
    model_manifest: ModelManifest,
    trust_store: RootCATrustStore,
    *,
    expected_model_id: Optional[str] = None,
    expected_policy_hash: Optional[str] = None,
    now: Optional[datetime.datetime] = None,
) -> tuple[bool, str]:
    """Verify the full 2-tier post-quantum chain: `Root CA -> ProviderCert -> ModelManifest`.

    Returns `(True, "ok")` if and only if:
      1. `provider_cert` is signed by a Root CA pinned in `trust_store` and within validity window.
      2. `model_manifest` is signed by `provider_cert.provider_pq_pubkey` and matches `provider_id`,
         optional `expected_model_id`, and optional `expected_policy_hash`.
    """
    ok_cert, reason_cert = verify_provider_cert(provider_cert, trust_store, now=now)
    if not ok_cert:
        return (False, f"ProviderCert rejected: {reason_cert}")

    ok_manifest, reason_manifest = verify_model_manifest(
        model_manifest,
        provider_cert,
        expected_model_id=expected_model_id,
        expected_policy_hash=expected_policy_hash,
    )
    if not ok_manifest:
        return (False, f"ModelManifest rejected: {reason_manifest}")

    return (True, "ok")


# ============================================================================
# Convenience CA & Provider Key Managers (Safe WOTS+ Leaf Tracking)
# ============================================================================


class RootCA:
    """Post-quantum Root Certificate Authority (tracks WOTS+ leaf indices cleanly)."""

    def __init__(
        self,
        ca_id: str = "kv-prove-root-ca-v1",
        *,
        seed: Optional[bytes] = None,
        merkle_height: int = 5,
    ) -> None:
        self.ca_id = ca_id
        self._scheme = PQHashSignatureScheme(height=merkle_height)
        self.keypair: PQKeypair = self._scheme.generate_keypair(seed=seed)
        self._next_leaf: int = 0

    @property
    def pubkey_hex(self) -> str:
        return self.keypair.public_key_hex

    def make_trust_store(self) -> RootCATrustStore:
        return RootCATrustStore({self.ca_id: self.pubkey_hex})

    def issue_provider_cert(
        self,
        *,
        provider_id: str,
        provider_pq_pubkey: str,
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None,
        validity_days: int = 365,
    ) -> ProviderCert:
        now = datetime.datetime.now(datetime.timezone.utc)
        t_from = (
            valid_from
            if valid_from is not None
            else format_utc_iso8601(now - datetime.timedelta(minutes=5))
        )
        t_until = (
            valid_until
            if valid_until is not None
            else format_utc_iso8601(now + datetime.timedelta(days=validity_days))
        )
        leaf = self._next_leaf
        self._next_leaf += 1
        return sign_provider_cert(
            self.keypair.private_key_hex,
            ca_id=self.ca_id,
            provider_id=provider_id,
            provider_pq_pubkey=provider_pq_pubkey,
            valid_from=t_from,
            valid_until=t_until,
            leaf_idx=leaf,
        )


class ProviderIdentity:
    """Certified Model Provider holding its PQ keypair, `ProviderCert`, and WOTS+ leaf counter."""

    def __init__(
        self,
        provider_id: str,
        *,
        private_key_hex: Optional[str] = None,
        seed: Optional[bytes] = None,
        merkle_height: int = 7,
        provider_cert: Optional[ProviderCert] = None,
    ) -> None:
        self.provider_id = provider_id
        self._scheme = PQHashSignatureScheme(height=merkle_height)
        if private_key_hex is None:
            kp = self._scheme.generate_keypair(seed=seed)
            self.private_key_hex = kp.private_key_hex
            self.pubkey_hex = kp.public_key_hex
        else:
            self.private_key_hex = private_key_hex
            self.pubkey_hex = pq_public_key_from_private(private_key_hex)
        self.provider_cert: Optional[ProviderCert] = provider_cert
        self._next_leaf: int = 0

    def next_leaf_idx(self) -> int:
        idx = self._next_leaf
        self._next_leaf += 1
        return idx

    def sign_manifest(
        self,
        *,
        model_id: str,
        weight_merkle_root: str,
        policy_hash: str,
        issued_at: Optional[str] = None,
    ) -> ModelManifest:
        return sign_model_manifest(
            self.private_key_hex,
            model_id=model_id,
            weight_merkle_root=weight_merkle_root,
            policy_hash=policy_hash,
            provider_id=self.provider_id,
            issued_at=issued_at,
            leaf_idx=self.next_leaf_idx(),
        )


__all__ = [
    "DOMAIN_PROVIDER_CERT",
    "DOMAIN_MODEL_MANIFEST",
    "DOMAIN_POLICY_HASH",
    "format_utc_iso8601",
    "parse_utc_iso8601",
    "compute_policy_hash",
    "RootCATrustStore",
    "ProviderCert",
    "ModelManifest",
    "sign_provider_cert",
    "verify_provider_cert",
    "sign_model_manifest",
    "verify_model_manifest",
    "verify_trust_chain",
    "RootCA",
    "ProviderIdentity",
]
