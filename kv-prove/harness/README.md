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
| `pq_pki.py` | **M5.6** 2-tier 100% hash-based post-quantum PKI (`RootCATrustStore` -> `ProviderCert` -> `ModelManifest`) over Merkle-WOTS+ / BLAKE2b-256 (zero ECC). |
| `http_server.py` | **M5.6** FastAPI + Pydantic v2 + Uvicorn OpenAI-compatible HTTP server (`/.well-known/kv-prove/ca-cert`, `/.well-known/kv-prove/models/{model_id}`, `POST /v1/chat/completions`, `GET /v1/kv-prove/proofs/{proof_id}`, plus automatic OpenAPI docs at `/docs`). |
| `http_client.py` | **M5.6** HTTP client with PQ CA chain handshake, pluggable local verifiers (`LeanCliVerifier` + C++ `CpVerifyVerifier` `-j <N>`), physical tool gating, and 3-way latency breakdown (`harness_overhead_ms`, `prove_ms`, `verify_ms`). |
| `test_wire_protocol.py` | **M5.6** End-to-end HTTP wire-protocol test suite: PQ CA chain, 5-turn HTTP tool-calling session, adversarial tampering (forged CA/cert/manifest/`<tool_call>`/proof bytes -> all physically blocked), `cp_verify -j <N>` verifier integration, and live official `openai` Python SDK + FastAPI `/docs` verification. |

## Milestone 5.6: OpenAI-Compatible Wire Protocol & Drop-In SDK Usage

Managed with [`uv`](https://docs.astral.sh/uv/) via `kv-prove/pyproject.toml` (`fastapi`, `uvicorn`, `pydantic`, `openai`, `httpx`).

Run the M5.6 end-to-end HTTP wire-protocol test suite (including the live official `openai` Python SDK test & OpenAPI `/docs` check) and the M5.5 regression suite:

```bash
cd kv-prove && uv run python harness/test_wire_protocol.py
cd kv-prove && uv run python harness/test_e2e_harness.py
```

Start the FastAPI + Uvicorn server locally (interactive OpenAPI Swagger UI at `http://127.0.0.1:8080/docs`):

```bash
cd kv-prove && uv run python harness/http_server.py --host 127.0.0.1 --port 8080
```

### Drop-in Usage with Official `openai` Python SDK

`POST /v1/chat/completions` returns every standard OpenAI `ChatCompletion` field (`id`, `object`, `created`, `model`, `choices[0].message.tool_calls`, `usage`), with `kv_prove` as an additive top-level JSON field and `X-KV-Prove-Proof-URL` / `X-KV-Prove-Turn-Hash` response headers:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="kv-prove-local")
resp = client.chat.completions.create(
    model="kv-prove-lean-toy-m32b",
    messages=[{"role": "user", "content": "Find Q4_BUDGET and compute the 15% reserve."}],
    extra_body={"kv_prove": {"pos_offset": 0}},
)
kv = resp.model_extra["kv_prove"]  # { session_id, turn_idx, kv_in_hash, kv_out_hash, proof_url, receipt }
print(resp.choices[0].message.tool_calls, kv["proof_url"])
```

### Drop-in Usage with Vercel AI SDK (`@ai-sdk/openai`)

```ts
import { createOpenAI } from "@ai-sdk/openai";
import { generateText } from "ai";

const kvProve = createOpenAI({
  baseURL: "http://127.0.0.1:8080/v1",
  apiKey: "kv-prove-local",
});

const result = await generateText({
  model: kvProve.chat("kv-prove-lean-toy-m32b"),
  prompt: "Find Q4_BUDGET and compute the 15% reserve.",
});
// Read proof pointer from standard HTTP response headers:
const proofUrl = result.response.headers?.["x-kv-prove-proof-url"];
const turnHash = result.response.headers?.["x-kv-prove-turn-hash"];
```
