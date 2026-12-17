# End-to-End Agentic Verifiable Inference Benchmark Harness (Milestone 5.5)

Self-contained, zero-external-dependency Python harness exercising the **entire multi-turn verifiable agent loop** from raw English prompts to cryptographically gated sandboxed tool execution — reusable across:

- **CPU Reference / Live Today (`LeanToyBackend`)**: invokes the compiled Lean `kv-prove-cli` (Milestone 3.2b Full 3-Pillar ZK prover & verifier).
- **Paper #1 — Milestone 6 (`FlashProveCUDABackend`)**: subprocess adapter for CUDA `cp_prove` + `cp_verify` (`sm_89` / `sm_90a`).
- **Paper #2 (`VLLMGreenCtxBackend`)**: adapter for `vLLM` + `KV-Prove` via `torch.cuda.ExternalStream` Green Contexts (`prover/tests/bench_e2e_stage_aware_l4.py`).

## Quick Start (1-Command Verification)

```bash
cd kv-prove && lake build kv-prove-cli && python3 harness/test_e2e_harness.py
```

Run the standalone 5-turn demo with telemetry table and `session_bundle.json`:

```bash
cd kv-prove && python3 harness/agent_runner.py --mode dense --bundle-out /tmp/session_bundle.json
```

## Architecture

```
Outset Handshake (BEFORE Turn 0):
  Verify `pq_hash_sig` `ProviderManifest` against `handle.weight_root` (C_M) & trusted provider pubkey!
        │
        ▼
Raw Prompt / Verified Tool Output
        │
        ▼ (Turn t > 0: verify InputReceipt [`pq_hash_sig` or `blake2b_mac`] + args-to-prev-turn binding)
  tokenizer.py   ── BPE-boundary-safe `<tool_call>` -> PolicySpan (.exact cap=0 vs .clippedGap)
        │
        ▼
   backends.py   ── Pre-Action Cryptographic Gate (Prove & Verify Turn t BEFORE tool execution!)
        │
        ├── REJECT / refusedEmpty (0 B) ──► PHYSICALLY BLOCK tool, SessionState unchanged!
        │
        ▼ ACCEPT (proof_bytes > 0, transcriptSeal advances)
    tools.py     ── Execute sandboxed tool (`file_search`, `calculator`, `kv_store_*`)
        │            + Sign `InputReceipt` (`pq_hash_sig` PQ public-key or `blake2b_mac`) -> Turn t+1
        ▼
 agent_runner.py ── Emit `session_bundle.json` + per-turn telemetry table
        │            + Offline `audit_session_bundle()` using ONLY public keys!
```

## Modules

| File | Purpose |
|---|---|
| `crypto_pq_sig.py` | 100% post-quantum hash-based public-key signature scheme (`pq_hash_sig`: Merkle-WOTS+ over BLAKE2b-256, zero external deps, 128-bit PQ security, NIST FIPS 205 SLH-DSA drop-in interface). |
| `tokenizer.py` | Deterministic & simulated BPE tokenizers (plus optional HuggingFace Llama-3.1 loader) and BPE-boundary-safe `tag_tool_call_spans()` emitting `PolicySpan` partitions matching `KVProve/Policy.lean`. |
| `tools.py` | Post-quantum `ProviderManifest` signing & verification + isolated sandboxed tools (`calculator`, `kv_store_get`, `kv_store_put`, `file_search`) + `InputReceipt` (`pq_hash_sig` & `blake2b_mac`) with args-to-previous-turn-output binding. |
| `backends.py` | `VerifiableBackend` protocol + live `LeanToyBackend` (with outset `C_M` + signed `ProviderManifest`), Milestone 6 `FlashProveCUDABackend`, and Project 2 `VLLMGreenCtxBackend`. |
| `agent_runner.py` | Outset `ProviderManifest` handshake, pre-action cryptographically gated 5-turn agent loop, physical tool-blocking enforcement, `session_bundle.json` writer, offline third-party `audit_session_bundle()`, and telemetry formatter. |
| `test_e2e_harness.py` | 6-test automated suite: (1) honest 5-turn session, (2) adversarial `<tool_call>` tampering with physical tool blocking (`execution_count == 0`), (3) 3-vector `InputReceipt` forgery rejection, (4) BPE split-token & straddling delimiter boundary safety, (5) post-quantum `ProviderManifest` outset handshake & forgery rejection, (6) post-quantum `pq_hash_sig` public-key `InputReceipt` + offline third-party `session_bundle.json` audit. |
