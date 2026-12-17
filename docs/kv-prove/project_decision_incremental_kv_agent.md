# Project Specification: Incremental Multi-Turn Verifiable LLM Inference on FlashProve

## 1. Problem & Threat Model

**Threat model:** An untrusted model provider, datacenter operator, and hardware (no TEEs). We prove cryptographic integrity and weight hiding in Lean 4 on FlashProve's foundation.

**Gap:**
- **FlashProve (Anthropic):** Proves a single static prefill window `[r, e)` on `IntegerModel.Model` (hash-based PCS + multilinear sumcheck + lookups + `smallness` range checks, formally verified Lean verifier). Notably, FlashProve already includes Mathlib-free Lean definitions for exact witness table layouts, round sizes, and proof sizes (`OnBytes/Model/LayerLayout`, `AttentionPlan`, `RoundSizes`, `OnBytes/Params/ProofLayout`), though it has no formal prover-work model and no cross-turn state.
- **zkAgent (SJTU, CCS 2026):** Proves an entire multi-turn transcript post-hoc ("one-shot") after execution finishes.

**Core problem:** In any sequential session that grows the context window (chat, interactive workflows, or tool-calling agents), waiting until the session ends is either impossible or too late before an irreversible action. Naively re-proving from token $0$ on every turn costs $O(N^2)$ full-layer work (and $O(N^3)$ attention work) across $N$ turns.

---

## 1.5 Living Benchmark Scoreboard (Updated With Every New Result)

> [!IMPORTANT]
> **Update Rule:** This table is the single source of truth for end-to-end protocol performance across all hardware/serving regimes. Update it whenever a new Lean Layer 2 optimization lands or when Milestone 6 produces real H100 silicon measurements.
>
> **Apples-to-Apples Discipline:** Every row below compares **One-Shot Post-Hoc**, **Naive Repeated FlashProve**, and **Strict Every-Turn Incremental (`everyTurn`, $m = N$)** on the **exact same hardware and batch size $B$**, with **zero policy relaxation** (full 3-pillar ZK-RS cryptographic finality before every single turn). Optional relaxed-finality modes (like M4.5-1 Barrier Batching) are kept strictly separate below.

### Primary Apples-to-Apples Comparison ($N = 10$ turns, $c = 128$ tokens/turn, $T = 1{,}280$, $q = 128$, `lake exe kv-cost-report` §10)

> [!NOTE]
> **Transparent General vs. Incremental Attribution (Milestone 4.8):** M4.8 combines two orthogonal flags: **Flag 1 (`crossLayerBatchKVOpen`, M4.8a)** is **100% incremental-specific** (batches all `2L` per-layer KV PCS openings into 1 RLC opening, cutting KV opening bytes **`28.7×–66.3×`** and KV NVLink barriers **`480 → 10`**), while **Flag 2 (`nativeFSingleLimbAndGlobalLogUp`, M4.8)** is a **general ZK-IOP upgrade** (`-48%` trace elements) that also accelerates One-Shot FlashProve. Both **`One-Shot (FP)`** (unmodified FlashProve) and **`One-Shot (+F2)`** (One-Shot with Flag 2 applied) are reported side-by-side below!

| # | Serving Regime (Model / Hardware / Batch) | Real-World Role | One-Shot (FP) | One-Shot (+F2) | M4.7b (s) | **M4.8 (s)** *(Strict Every-Turn)* | Naive (s) | **M4.8 / One(FP)** | **M4.8 / One(+F2)** | **Speedup vs. Naive** | Proof (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Llama-3.1 8B**, `1×H100` (VRAM), `B = 1` | Production small-model serving | 4.98 s | 3.48 s | 5.07 s | **3.60 s** | 26.78 s | **0.72×** | **1.03×** | **7.44×** | `9.19 → 6.77` |
| **2** | **Llama-3.1 70B**, `1×H100` (VRAM), `B = 1` | Production mid-size serving | 24.73 s | 17.39 s | 26.90 s | **19.70 s** | 133.74 s | **0.80×** | **1.13×** | **6.79×** | `20.66 → 14.56` |
| **3** | Maverick 400B, `1×H100` (PCIe), `B = 1` | *Pathological single-GPU PCIe baseline* | 61.33 s | 58.32 s | 525.94 s | 522.97 s | 568.59 s | 8.53× *(fail)* | 8.97× | 1.09× | `13.02 → 9.37` |
| **4** | Maverick 400B, `8×H100` (VRAM), `B = 1` | *Unbatched single-user diagnostic* | 1.66 s | 1.28 s | 5.53 s | 5.16 s | 11.00 s | 3.11× | 4.02× | 2.13× | `13.02 → 9.37` |
| **5** | **★ Maverick 400B, `8×H100` (VRAM), `B = 24`** | **Primary production frontier serving** *(multi-tenant continuous batching)* | **1.23 s** | **0.85 s** | 1.25 s | **0.88 s** *(< 1 s!)* | **6.72 s** | **0.71×** | **1.03×** | **7.66×** | **`13.02 → 9.37`** |

*(Long-horizon $N \to \infty$: Milestone 4.7a Explicit LSM Re-Blinding holds KV mask overhead at a strict **`0.2%` constant** vs. static `99.8%` blowup at $N = 512$, cutting mask symbols **51.1×** from `33.49M → 655K` and permanently removing the Turn-1 $N_{\max}$ hard cap. End-to-End Agentic Harness live in **PR #32** [`M5.5`]; Real-Silicon NVIDIA L4 `CUDA ↔ Lean 4` **52/52 bit-for-bit parity** live in **PR #34** [`M6-Diff`].)*

**Why Row 5 (plus Rows 1–2) is the real-world production scheme:** Real inference providers do not serve a 400B frontier model to 1 user at a time over PCIe (Row 3) or on an idle 8-GPU node (Row 4). Production providers serve **concurrent batches of active users/agents (`B = 24+`) on VRAM-resident multi-GPU nodes (`8× H100`, Row 5)**—and smaller 8B/70B models directly in H100 VRAM (Rows 1–2). In all three real-world production regimes (Rows 1, 2, and 5), **Milestone 4.8 strict every-turn Incremental breaks the sub-second barrier on 400B (`0.88 s`)**, runs **`0.71×–0.80×`** of unmodified post-hoc FlashProve (`1.03×–1.13×` of Flag-2 One-Shot!), and beats Naive Repeated FlashProve by **`6.79×–7.66×`** at $N = 10$.

### Separate Optional / Workload-Specific Extensions *(Not Mixed Into Primary Numbers)*

| Extension | Regime / Assumption | Effect (Layer 2 Roofline) | Why Kept Separate |
|---|---|---|---|
| **M4.5-4 Shared KV Prefix ($C_{\text{KV}}^{(0)}$)** | Shared 2K system prompt across $S = 100$ sessions | **2.58×** (8B), **2.49×** (70B), **2.42×** (400B `8×H100 B=24`) vs. uncached | Workload-dependent (requires shared prefix across sessions); preserves full 3-pillar ZK + every-turn finality. |
| **M4.5-1 Event-Driven Barrier Batching (`BarrierBatch`)** | Relaxed finality: $m < N$ irreversible turns ($m = 1$ shown) | `400B 1×H100 B=1`: `526.63 → 60.91 s` (`8.65×`); `400B 8×H100 B=1`: `5.74 → 1.72 s` (`3.34×`); `8B`: `5.45 → 4.77 s` | Relaxes per-turn finality to per-irreversible-barrier finality ($m < N$); useful for single-tenant or bursty workloads, not apples-to-apples with strict every-turn `m = N`. |

---

## 2. Protocol Requirements & Design

### Overall Requirements & Trade-Offs
- **Goal:** Verify a growing multi-turn sequence of chunks $U^{(1)} Y^{(1)}, \dots, U^{(N)} Y^{(N)}$ **live, one turn at a time**, with the same soundness and weight-hiding guarantees as FlashProve.
- **Target gain:** Strictly beat **naive repeated FlashProve** (re-proving from token $0$ on every turn) by cutting full-layer work from $O(N^2 c) \to O(N c)$ and causal attention from $O(N^3 c^2) \to O(N^2 c^2)$.
- **Explicit trade-off vs. post-hoc one-shot proving (`zkAgent`):** We do not expect to beat post-hoc one-shot proving on total end-to-end throughput (live per-turn verification pays per-turn weight openings unless batched across concurrent sessions, plus per-turn KV-block commitments). We pay that overhead to gain **live per-turn verifiability**.

### Clean Two-Layer Separation (Mirroring FlashProve's `SoundOfVerifyPolicy` vs. `SoundOfVerifyAt`)
We keep **what counts as a valid output (the Specification / Relation $R$)** strictly separate from **Cryptographic Binding & Soundness**:

1. **Specification Layer (Relation $R$, zero cryptography):**
   - Defined directly over FlashProve's `IntegerModel.Model` and Milestone 1's `Turn` (`externalInput` unchecked, `modelOutput` checked).
   - Supports a generic per-span acceptance policy `SpanPolicy` (`exact` greedy match `cap = 0`, or FlashProve's clipped-gap `WITHIN LIMITS` `cap > 0`).
   - Instantiating `SpanPolicy` to `exact` everywhere recovers `sessionMatchesExact` (Milestone 1). Instantiating it to **span-adaptive policies** (`cap > 0` on prose, `cap = 0` on critical action spans such as `<tool_call>...</tool_call>`) closes the `WITHIN LIMITS` argument-forgery trap while allowing honest BF16 serving on prose.
2. **Cryptographic Binding & Soundness Layer (for any generic `SpanPolicy`):**
   - Guarantees that if the live verifier accepts Turn $t$'s proof against weight commitment $C_M$ and past KV commitments $C_{\text{KV}}^{(1)}, \dots, C_{\text{KV}}^{(t-1)}$, then with overwhelming probability the turn genuinely satisfies the active `SpanPolicy` relation for the **exact same** extracted weights $M$ and past KV blocks $(K_{\le t-1}, V_{\le t-1})$ — preventing weight swapping or past-KV tampering between turns.
   - Just like FlashProve's `SoundOfVerifyAt.lean` wraps `SoundOfVerifyPolicy.lean` via `Policy.meetsPolicy_exact_iff`, instantiating our cryptographic soundness theorem to `exact` or `span-adaptive` is a thin top-level corollary.

### Core Protocol Mechanics (incorporating Milestone 1 findings)
Built on FlashProve's hash-based PCS + multilinear sumcheck + `IntegerModel.Model`:

1. **Per-turn chunking:** Turn $t$ appends an unchecked input chunk $U^{(t)}$ (`externalInput.size ≥ 1`, ensuring `modelOutput[0]`'s predictor lies inside the current chunk; empty-input continuations can be supported by caching the prior turn's last `choice`) followed by a checked model output chunk $Y^{(t)}$.
2. **Blinded, append-only KV-cache commitments:**
   - Verified in Milestone 1 across both dense GQA (`experts = 0`) and MoE (`experts > 0`), and both `rotary = true` and `rotary = false` layers: the **only** state crossing turns is clamped 12-bit $(K, V)$ of width `keyValueHeads * headDim` per layer (~2% of trace size under GQA). No FFN, MoE, or other `Projections` fields cross turn boundaries.
   - **Online commitment & caching lifecycle:** During Turn $t$ itself, the prover Reed–Solomon encodes and Merkle-hashes the newly produced $(K^{(t)}, V^{(t)})$ as a randomly masked, salted block $C_{\text{KV}}^{(t)}$ (matching FlashProve's segment-trace masking for weight hiding) and sends its 32-byte root inside Turn $t$'s proof. The live verifier stores only the 32-byte root in `SessionState`, while the prover keeps the already-encoded RS table and Merkle tree warm in memory across turns — so Turn $t+1$ performs **zero re-encoding and zero Merkle-tree rebuilding** for past KV blocks (only folding them at the fresh Turn-$(t+1)$ challenge point and reading pre-built Merkle paths).
   - At Turn $t$, the prover runs RMSNorm, $W_q/W_k/W_v/W_o$ (at true absolute RoPE positions `pastLen + u`), and FFN/MoE only on $U^{(t)} \mathbin{\|} Y^{(t)}$, reduces cross-turn attention $Q^{(t)} K_{\le t-1}^T$ and $E^{(t)} V_{\le t-1}$ via multilinear sumcheck against the committed KV blocks, and skips re-range-checking past KV entries.
   - **Inductive range-condition & vocab validity (Milestone 1 finding):** Because `allConditionsHold` and `isPrompt` are conjunctions over positions, a live verifier that rejects any turn failing range checks or vocabulary bounds automatically maintains `pastOk = true` and prefix token validity inductively without proving `pastOk` inside the SNARK.
3. **Turn chaining without recursion:** Live per-turn verification chains turns by passing only the 32-byte KV-cache commitment root $C_{\text{KV}}^{(t)}$ and Fiat–Shamir seal from Turn $t$ to Turn $t+1$.
4. **Query-budget accounting:** Explicitly tracks both the Leaf-Table query budget (688,127 batches per leaf table in FlashProve) and per-turn KV-block blinding budgets.

### Optional Extensions (External Inputs & High-Stakes Actions)
1. **Authenticated input receipts (`InputReceipt`):** Pluggable interface binding external input chunks $U^{(t)}$ to a signed receipt $\sigma = \text{Sign}_{\text{sk}_{\text{tool}}}(\text{turn\_id},\; \text{args\_hash},\; \text{result\_bytes})$, checked directly outside the SNARK (swappable for zkTLS/SP1 later; omitted for plain user chat).
2. **Pre-action gating:** Live verification of Turn $t$'s proof (under `cap = 0` on the action span) gates execution before any irreversible external side effect occurs.

---

## 3. Architecture (100% Lean 4, Zero Paper-Only Proofs)

All five components live in **Lean 4** inside a dedicated package in `kmrasmussen/FlashProve` (folder name TBD): a fast **Mathlib-free local core** (~2s laptop builds) plus a **formal soundness layer** on `kasper-thinkpad-2` importing FlashProve's cached `.olean` theorems.

| Component | Layer | Role | Formal Guarantees |
|---|---|---|---|
| **1. Reference Model** | Mathlib-free Lean 4 | Imports `IntegerModel.Model`; adds `KVCache`, `runChunk`, `runTurns` | `runChunk` and `runTurns` equal `IntegerModel.Model.model` on the flattened prefix bit-for-bit (including RoPE positions and all 8 range conditions). |
| **2. Executable Verifier** | Mathlib-free Lean 4 | Live per-turn verifier: KV-block append check, cross-turn attention sumcheck, span-adaptive policy, optional `InputReceipt` check | Proved equivalent to the formal IOP/ROM verifier spec. |
| **3. Toy Prover** | Mathlib-free Lean 4 (CPU binary) | Runs on a tiny synthetic GQA config; generates real proofs and emits exact witness, hash, and field-op counts | Completeness & adversarial test suite (honest runs accept; swapped KV blocks, bad receipts, forged critical tokens reject). |
| **4. Protocol-Linked Cost Model** | Mathlib-free Lean 4 | Analytical formulas over `IntegerTransformer.Settings` and protocol structs, anchored to FlashProve's existing Mathlib-free layout/proof-size modules (`OnBytes/Model/LayerLayout`, `AttentionPlan`, `RoundSizes`, `OnBytes/Params/ProofLayout`) and calibrated to `docs/figures.tsv` & SASH `constants.json` | Machine-checked proof-size, trace-count, and crossover theorems (extending FlashProve's existing formal proof/table-size model with a formal prover-work model). Models 8B / 70B (VRAM-resident) vs. 400B (232 GB CPU→GPU PCIe streaming), `batch = 1` vs. concurrent `batch = 24` vs. temporal batching $k$, comparing naive repeated FlashProve vs. incremental KV-cache (with post-hoc one-shot as a reference floor). |
| **5. Formal Soundness Layer** | Lean 4 + FlashProve cache (`kasper-thinkpad-2`) | Machine-checked multi-turn soundness & blinding-budget proofs | Reuses FlashProve's proved theorems: `Cb.BCHKS46At`, `Cb.Bridge.foldErr_ix`, `Iop.BatchInteractiveOracleProof.SndBL`, `VerifiableInference.Desc.Plain.fold_chain`, `TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at`. |

---

## 4. Non-Goals
- No paper-only proofs; no re-proving Reed–Solomon list decoding or BCS/ROM compilation from scratch.
- No Rust or Python stack (100% Lean 4).
- No H100 CUDA prover in core milestones (CPU synthetic prototype + calibrated Lean cost model; optional small-GPU validation later).
- No recursive SNARKs / IVC, no pairings / KZG trusted setups, no custom zkTLS or SP1 implementation.

---

## 5. Technical Considerations, Asymptotics & Open Protocol Questions

This section captures our current technical understanding of where the protocol gains come from, which techniques look promising, what bottlenecks will govern performance, and what prior beliefs we want to test.

### 5.1 Asymptotics & Where the Gains Come From
Consider $N$ turns, each adding $c$ new tokens (total context length $T = N c$):

| Cost Component | Naive Per-Turn Re-Proving | Incremental Committed KV-Cache | Gain |
|---|---|---|---|
| **Full-layer activations** (RMSNorm, $W_q/W_k/W_v/W_o$, FFN/MoE) | $\sum_{t=1}^N t c = O(N^2 c)$ | $\sum_{t=1}^N c = O(N c)$ | **$O(N)$** |
| **Causal attention** ($Q K^T$, softmax, $E V$) | $\sum_{t=1}^N (t c)^2 = O(N^3 c^2)$ | $\sum_{t=1}^N c \cdot (t c) = O(N^2 c^2)$ | **$O(N)$** |
| **KV-cache commitment overhead** | $0$ | $N$ append-only blocks ($O(N c \cdot d_{\text{kv}})$) | Extra cost |
| **Weight-table openings** | $N$ openings | $N$ openings | Fixed per-turn term |

**Why the constant factor strongly favors caching under GQA:**
- In `IntegerModel.Model`, only clamped 12-bit $(K, V)$ crosses turn boundaries. Under GQA, this is only **~2%** of the per-token activation trace (e.g., ~65.5K vs. ~2.9M+ field elements/token on Llama-3.1 8B; ~98K elements/token across all 48 layers on 400B Maverick).
- Past KV entries are already clamped and range-checked when committed in earlier turns, so Turn $t$ never re-runs range checks on past KV blocks.

### 5.2 Candidate Protocol Techniques to Explore
1. **Immutable append-only KV blocks vs. growing-matrix re-commitment:**
   Committing each turn's new $(K^{(t)}, V^{(t)})$ as its own fixed Reed–Solomon + Merkle block $C_{\text{KV}}^{(t)}$ avoids re-encoding past keys/values every turn.
2. **Folding / batching past KV-block openings in cross-turn attention:**
   In Turn $t$, sumcheck reduces $Q^{(t)} K_{\le t-1}^T$ and $E^{(t)} V_{\le t-1}$ to multilinear evaluation claims on blocks $C_{\text{KV}}^{(1)}, \dots, C_{\text{KV}}^{(t-1)}$. A key protocol design question is whether we can fold those past-block claims into **one** batched proximity test (or hierarchical tree of KV blocks) so opening overhead grows as $O(1)$ or $O(\log t)$ rather than $O(t)$ in the number of turns.
3. **Small-chunk padding & blinding efficiency:**
   When a turn adds only a short chunk (e.g., 16–64 tokens), a naive Reed–Solomon row per turn could be under-filled or dominated by random masking/blinding padding needed for weight hiding. We need to analyze minimum block sizes, row packing across layers, and blinding overhead per turn.
4. **Weight-opening amortization across regimes (including candidate *temporal batching*):**
   On 400B Maverick (232 GB weights streamed CPU→GPU over PCIe on a single 80 GB H100), opening the weight table adds a ~45–50 s fixed floor per batch (`batch = 1`: 58.8 s vs. `batch = 24`: 223 s = 9.2 s/request). On 8B–70B models (weights fit in GPU VRAM), that PCIe floor disappears.
   - *Candidate technique (temporal weight-opening batching — open for evaluation):* If turns $1 \dots k-1$ are non-destructive (e.g., prose, reasoning, or read-only steps) and Turn $k$ triggers an irreversible action, the prover can run only the First Chain on turns $1 \dots k-1$ (committing `newKVBlock` and emitting weight claims $g^{(t)} \cdot M \cdot e^{(t)} = v^{(t)}$) and **batch all $k$ turns' weight claims into one Shared Chain weight-table opening** right before the irreversible gate on Turn $k$ — applying FlashProve's batching trick across turns of a single session.
   - Mapping the exact boundary between **trace-bound** vs. **weight-opening-bound** regimes (across model size, concurrent `batch`, temporal batch size $k$, turn count $N$, and chunk size $c$) is central to knowing when incremental proving wins in wall-clock time.
5. **Span-adaptive acceptance policies (`WITHIN LIMITS` vs. `cap = 0`):**
   FlashProve's integer model disagrees with BF16 vLLM on ~6.8% of top tokens. Allowing `cap >= 1` lets honest BF16 serving pass on prose, but allows forging critical tokens in structured outputs/tool calls. Testing whether **span-adaptive policies** (`cap > 0` on prose, `cap = 0` on critical spans — or selective integer-model execution on just those ~15 tokens) preserve high honest acceptance while blocking forgery is an open empirical & protocol question.
6. **Multi-turn weight-hiding & query budgets:**
   Opening the Leaf Table once per turn spends $N\times$ more of its query budget (still small relative to FlashProve's 688,127 batches/leaf table), and each intermediate KV commitment must be masked/salted so multi-turn transcripts do not leak weights beyond single-turn bounds.

### 5.3 Current Prior Beliefs & Hypotheses to Test
- **Prior belief 1 (High confidence):** In trace/encoding/sumcheck work, incremental KV-cache beats naive per-turn re-proving by **Turn 2–3** across all GQA models, because KV state is ~2% of the trace.
- **Prior belief 2 (Medium confidence — cost model will settle):** On 8B–70B VRAM-resident models, incremental KV-cache wins on **wall-clock latency** even at `batch = 1`. On 400B models on a single 80 GB H100, `batch = 1` wall-clock latency is dominated by the ~50 s PCIe weight-opening floor unless turns are batched across concurrent sessions (`batch = 8..24`).
- **Open question 1 (Block folding):** Can past KV-block openings in Turn $t$ be folded cleanly into a single proximity test without blowing up verifier time or blinding budgets?
- **Open question 2 (Short-chunk overhead):** Below what chunk size $c$ (e.g., 1 token vs. 32 tokens vs. 128 tokens) does per-turn Reed–Solomon padding and KV blinding start eroding the $O(N)$ savings?
- **Open question 3 (Reusing FlashProve's soundness theorems):** How cleanly does FlashProve's `cmsRA_binding_at` + `fold_chain` generalize from a fixed 2-table chain (`Anchor → Leaf`) to a dynamic $t$-block KV chain (`Anchor → Leaf + KV_1..KV_t`)?

---

## 6. Milestones

1. **Milestone 1 — Incremental Reference Model & Equivalence (§7) — DONE (`kv-prove-m1` @ `1b5571cc`, PR #9):** Imported `lean/IntegerModel/Model.lean` directly (zero Mathlib) and proved bit-for-bit single-turn, multi-turn, and `Turn`-level equivalence against `IntegerTransformer.model`.
2. **Milestone 2 — Protocol Design, Proof-Size & Cost Analysis (§8) — DONE (`kv-prove-m2` @ `7ff06588`, PR #11):** Formalized Turn-$t$ KV-commitment, sumcheck, blinding, temporal batching, and span-adaptive policy structs; calibrated the Lean cost model to `docs/figures.tsv` across 8B / 70B / 400B, `batch = 1` vs. `batch = 24`, and temporal batching $k$.
3. **Milestone 2.5 — Interactive Local Web UI over the Lean Binary — DONE (`kv-prove-ui`, PR #10):** Lightweight light-theme local web interface backed directly by the compiled `kv-prove-cli` Lean binary — turn-by-turn synthetic chat, live 12-bit clamped KV-block inspector, incremental vs. full-prefix equivalence checks, tamper simulation (forged token / corrupted KV entry), and forward-pass work-saved chart.
4. **Milestone 3a — Cryptographic Core, Sumcheck & Folded KV-Cache Seam (§9A) — DONE (`kv-prove-m3a` @ `4286fb2a`, PR #12):** Real Goldilocks `F`/`E`, BLAKE2b Merkle trees, Fiat–Shamir `Transcript`, linear-time Multilinear Sumcheck + `sumcheck_complete`, blinded `perTurn` KV-block commitments, **folded** past-KV openings, cross-turn attention proving/verifying, and the `8× H100` multi-GPU row in `CostModel.lean`.
5. **Milestone 3b — Full-Model Zero-Trust Prover & Live Verifier on Tiny Synthetic Models (§9B) — DONE (`kv-prove-m3b` @ `a9475eb8`, PR #13):** Offline weight commitment $C_M$, full-model MatMul Sumchecks, LogUp non-linear & range checks (`logup_complete`), end-to-end zero-trust `proveTurn` / `verifyTurn` (Bob sees zero weights, zero raw KV cache, zero hidden activations), span-adaptive policy + signed `InputReceipt`, cost-counter agreement, and 7/7 adversarial rejections.
6. **Milestone 3.05 — Baseline Prover↔`CostModel` Lock-In & Modular Hooks (§9C-0) — DONE (`kv-prove-m3-05` @ `0bdf8804`, PR #14):** Locked Milestone 3b's exact live `measureTurnProof` counters (`activePastKVBlocks`, `kvRowsCommitted`, `sumcheckRounds`, `merkleHashes`, `logupEntries`, `proofBytes`) to `CostModel.lean` with exact byte/hash equality (`EXACT_LOCK=PASS` across Turns 1–3), exposed the honest $O(t)$ uncompacted past-KV Merkle-path term, and added modular `ProverConfig` hooks.
7. **Milestone 3.06 — Extrinsic Code↔`CostModel` Theorems (§9C-0b) — DONE (`kv-prove-m3-06` @ `0655341c`):** Proved 33 machine-checked **extrinsic Lean theorems** in `KVProve/CostProofs.lean` directly on the executable Milestone 3b prover functions (zero edits to prover, zero mismatches, zero `sorry`, standard axioms only).
8. **Milestone 3.07 — Roofline & Multi-GPU Cluster Hardware Model (§9C-0c) — DONE (`kv-prove-m3-07` @ `099334c5`, PR #15):** Upgraded Layer 2 of `CostModel.lean` to an explicit **Roofline + Multi-GPU Cluster Model** (`max(compute, HBM3/PCIe/NVLink bandwidth)` + `numGPUs` + Sumcheck sync barriers), calibrated to `docs/figures.tsv` (`58.79 s` vs. `58.80 s` at `B=1`), with 7 proved Layer 2 theorems (`[propext, Quot.sound]` only).
9. **Milestone 3.1a — Spec & Formal Cost Proofs for Compact KV, `F`-Native Leaves & Batched Openings (§9C-a) — DONE (`kv-prove-m3-1a` @ `04142236`, PR #16):** Frozen wire-format contracts (`KVProve/M31Spec.lean`, +621 lines) + honest LSM merge-overhead accounting + 9 proved before-vs-after improvement theorems (`[propext, Quot.sound]` only; Tiny GQA Turn 9 `-64.0%`, production Turn 65 `kvOpenBytes` `52.3×` smaller).
10. **Milestone 3.1b — Implementation, Extrinsic Cost Proofs & Verification of Milestone 3.1a (§9C-b) — IN PROGRESS (`kv-prove-m3-1b`):** Implement the frozen Milestone 3.1a spec in `KVCommit.lean`, `Crypto.lean`, `WeightCommit.lean`, and `LayerProof.lean`, prove **extrinsic theorems** that the implemented prover code obeys Milestone 3.1a's strictly lower `CostModel` bounds, and verify 8/8 adversarial rejections.
11. **Milestone 3.2a — Spec & Formal Succinctness/ZK-Parity Theorems (§9D) — INITIAL SPEC DONE (PR #17), ZK-PARITY REVISION NEXT:** Initial `KVProve/M32Spec.lean` proved 3,405×–6,315× activation reduction; our **Security-Parity Audit** (`flashprove_security_parity_audit.md`) caught 5 missing FlashProve ZK/soundness requirements (ZK Reed–Solomon encoding with column-axis mask symbols, masked Sumchecks, committed/masked LogUp, hidden MoE router/experts, and enforced `withinBudget` + `refusedHandsOutNoProof`). Milestone 3.2a-rev locks all 5 into `M32Spec.lean` before 3.2b implements them.
12. **Milestone 3.2b — Implementation of Full 3-Pillar Succinct & Zero-Knowledge Prover/Verifier (§9D) — DONE (`kv-prove-m3-2b` @ `f96c391d`, PR #20):** Implemented ZK-RS encoding (`ZKRS.lean`), Trace PCS (`TraceCommit.lean`, `0` bytes clear activations), masked Sumcheck, committed LogUp, hidden MoE (`SuccinctLayer.lean`), enforced refusal/budget discipline, mod-`pGold` logit hardening across M3b/3.1b/3.2b, 14 completeness/extrinsic theorems (0 `sorry`), and 11/11 adversarial rejections.
13. **Milestone 3.3 — Formal Ablation Table & Live Succinct/ZK Web UI (§9E) — DONE (`kv-prove-m3-3` @ `23b9109c`, PR #22):** Added additive `ProverConfig.m32FullZK` + Section 9 Formal Ablation Table in `CostReport.lean` (8B `4.92×`, 70B `4.67×`, 400B `k=10` `9.33×`, `8×H100 B=24` `4.61×`, Turn 65 KVOpen `151.7×` smaller, `0.00 MB` clear activations) and upgraded `kv-prove/ui/` to live `proveTurnM32`/`verifyTurnM32` with 5 interactive live attacks.
14. **Milestone 4a — 3-Pillar Formal Statements & Spec Audit (`kasper-thinkpad-2`, §10A) — SOUNDNESS DONE, ADDING PILLAR 3 (ZK/HIDING):** `Bridges.lean`, `KVFoldSound.lean`, and `MultiTurnSound.lean` compile in `2.98 s` (0 Mathlib rebuilds); next add `Soundness/ZeroKnowledge.lean` statements directly reusing FlashProve's cached `Code/Facts.lean`, `Blocks/SumCheckBlock.lean`, `Blocks/LookupSim.lean`, `Ior/Masked.lean`, and `ZeroKnowledgeBeforeHashing.lean`, plus `singleTurnStepSound_of_primitives`.
15. **Milestone 4b — 3-Pillar Proof Implementation (`kasper-thinkpad-2`, §10B) — DONE (30 / 30 + `intToE_injective_of_abs_lt`, 0 `sorry`):** Discharged every single `sorry` across `Bridges.lean` (11/11), `KVFoldSound.lean` (7/7), `MultiTurnSound.lean` (8/8 + `intToE_injective_of_abs_lt`), and `ZeroKnowledge.lean` (4/4) in `13.33 s` (`4,201` jobs, 0 Mathlib rebuilds), all depending strictly on `[propext, Classical.choice, Quot.sound]`.
16. **Milestone 4c — End-to-End Byte-Level Wire-Format & `Rom.OComp` Compiled Verifier Soundness & ZK (`kasper-thinkpad-2`, §10C) — DONE (PR #21, 268 total theorems in `kv-prove-soundness/`, 0 `sorry`):** Completed both 4c-1 (`OnBytesKV.lean`, 82 theorems) and 4c-2 (`OnBytesTurn.lean`, 112 theorems, 3,872 lines) in `14.20 s` (`1.07 s` cached replay, 0 Mathlib rebuilds, strictly `[propext, Classical.choice, Quot.sound]`), proving canonical little-endian roundtrips, `refusedTurnBytes_empty`, `verifyTurnM32BytesROM_eq_structured`, `multiTurnSoundBytes_exact`, and `multiTurnSoundBytes_spanAdaptive`.
17. **Milestone 4.4 — Formal Asymptotic Optimality, Lower-Bound Gaps & Constant-vs-Asymptotic Classification (§10C-3) — DONE (`kv-prove-m4-4` @ `a881755c`, PR #23):** Proved 25 theorems in `KVProve/Asymptotics.lean` (`3.2 s` build, 0 `sorry`, standard axioms only) covering all 4 TCS buckets + 5 direct executable prover ↔ asymptotic composition theorems.
18. **Milestone 4.5 — Verified Optimization Sprint (§10D) — DONE (PR #24, #25, #26, #27, 0 `sorry`):** Delivered all 4 top-ranked optimizations from `m45_online_optimality_and_ideation.md` under the Full Golden Chain Rule: M4.5-1 Barrier Batching (`BarrierBatch.lean`, **8.58×/3.22×** on 400B), M4.5-2 LSM Re-Blinding (`LSMReblind.lean`, unbounded-$N$ $O(1)$ mask ratio), M4.5-3 Cross-Layer Batched Masked Sumchecks (`CrossLayerBatch.lean`, **48×** NVLink barrier drop, `-9.1%` on `8×H100 B=24`), and M4.5-4 Shared KV Prefix $C_{\text{KV}}^{(0)}$ (`SharedPrefix.lean`, **2.42×–2.58×** at $S=100$).
19. **Milestone 5 — Technical Report & Claim Card — DRAFT COMPLETE (`milestone5_technical_report_and_claim_card.md`, synced to `kv-prove-docs`):** Complete 9-section publication-grade technical report & `Inference Proofs`-style Claim Card grounded strictly in our verified Lean 4 theorems (268 in `kv-prove-soundness/` + ~100 in `kv-prove/`, 0 `sorry`), live `kv-cost-report` Section 9 Formal Ablation Table, Milestone 4.4/4.5 asymptotics, Phase 6a CUDA design, and Milestone 7 cited agent economics.
20. **Milestone 6 — Real H100 CUDA Incremental Prover Prototype & Empirical Roofline Validation (§11, \$100 GPU Budget):** Extend FlashProve's open-source CUDA prover (`prover/prover/cp_prove.cu`, reusing 100% of its existing Goldilocks/RS/BLAKE2b/Sumcheck kernels via host/orchestration plumbing) to run real head-to-head **Naive Repeated FlashProve vs. Incremental KV-Cache** benchmarks on Llama-3.1 8B & 70B on rented H100s, empirically validating our Layer 2 Roofline `CostModel.lean` on real silicon.
21. **Milestone 7 — End-to-End Agent Latency, Tool-Call Overlap & Falling-Token-Cost Economics (§12):** Combine Milestone 6's empirical H100 timings, public agent tool-call latency distributions (coding/compiling/testing/web-agent benchmarks), and open token-cost / capability-per-FLOP deflation curves (e.g., Epoch AI) to quantify real end-to-end agent latency overhead (including read-only tool-call pipelining vs. irreversible-action gating), \$/M-token proving multipliers, and the feasibility horizon for real-time verifiable frontier-quality agents.

---

## 7. Milestone 1 — Incremental Reference Model & Equivalence Specification

### 7.1 Purpose
Before introducing any cryptography (commitments, sumcheck, or blinding), Milestone 1 defines **what** incremental multi-turn inference computes on top of FlashProve's `IntegerModel.Model`, defines **what** a multi-turn claim asserts (unchecked external input chunks followed by checked model output chunks), and **proves** that chunk-by-chunk execution with an append-only KV cache produces the exact same outputs and range-condition verdicts as running `IntegerTransformer.model` from token `0`. This locks down the exact minimal cross-turn state that Milestones 2–4 will commit to and verify.

### 7.2 Cross-Turn Dataflow Boundary in `lean/IntegerModel/Model.lean`
FlashProve's `lean/IntegerModel/Model.lean` (725 lines, namespace `IntegerTransformer`) has zero imports and is parameterized by `(Settings, Tables, Weights)` for both dense GQA (`experts = 0`) and MoE (`experts > 0`). Its exact cross-turn boundary is:
- `projections` (`Model.lean:342`) depends only on the current position's normed row `a` and its **absolute position `t`** (for `tables.cosine.entry t` / `tables.sine.entry t` when `p.rotary = true`).
- `attendHead` (`Model.lean:382`) at position `i` reads `(projected.entry i).query` and, for `j ≤ i`, reads **only** `(projected.entry j).key` and `(projected.entry j).value` (both clamped to `[-2047, 2047]`). No other fields of past `Projections` (`wideQuery`, `wideKey`, `wideValue`, etc.) are read.
- `feedForward` (`Model.lean:514`), `rmsNorm` (`Model.lean:303`), and the output head (`Model.lean:580–582`) are strictly position-independent.
- `allConditionsHold` (`Model.lean:625`) is a conjunction over positions `t < prompt.size` of per-position checks (`attentionOk`, `feedForwardOk`, `normOk`). Carrying a single `pastOk : Bool` flag in `KVCache` tracks range validity across turns without re-checking past positions.

### 7.3 Package & Module Specification (`kv-prove/`, Zero Mathlib)
Standalone Mathlib-free Lake package inside `kmrasmussen/FlashProve` importing `IntegerModel.Model` directly from `../lean` (`[[lean_lib]] name = "IntegerModelCore"; srcDir = "../lean"; roots = ["IntegerModel.Model"]`):

- **`KVProve/KVCache.lean`:** Defines `LayerKV` (`keys`, `values : Matrix`, width `s.keyValueWidth`), `KVCache` (`len : Nat`, `layers : Array LayerKV`, `pastOk : Bool`), `empty`, `append`, and the trace invariant `KVCache.matchesTrace (s : Settings) (tr : Trace) (kv : KVCache) : Prop`.
- **`KVProve/Incremental.lean`:** Mirrors `Model.lean` on a new chunk `xNew` starting at offset `pastLen = kv.len`: `attendHeadKV`, `attentionChunk` (passing absolute RoPE position `pastLen + u` and emitting `newBlock : LayerKV`), `layerChunk`, `firstLayersChunk` (dense and MoE), `chunkConditionsHold`, `runChunk` (returning `nextToken?`, `nextKV`, `newKVBlock`, `allChoices`), and `runTurns`.
- **`KVProve/Turn.lean`:** Defines `Turn` (`externalInput : Array Nat` unchecked, `modelOutput : Array Nat` checked), `turnMatchesExact`, `sessionMatchesExact`, and their equivalence proofs against full-prefix checking (`turnMatchesExact_eq_full`, `sessionMatchesExact_eq_full`).
- **`KVProve/Equivalence.lean`:** Bottom-up equivalence proofs against `IntegerTransformer.model` (`attendHeadKV_eq` → `attentionChunk_eq` → `layerChunk_eq` / `firstLayersChunk_eq` → `chunkConditionsHold_eq` → `runChunk_eq_model` → `runTurns_eq_model`).
- **`KVProve/Main.lean`:** Executable regression tests on synthetic `wellFormed` dense GQA (`experts = 0`) and MoE (`experts = 2`) models, honest/forged `sessionMatchesExact` cases, and a range-overflow test.

### 7.4 Implementation Reference & Findings Feeding into Milestone 2
Implemented in `kv-prove/` (branch `kv-prove-m1`, PR #9). Four concrete findings carry forward into Milestone 2:
1. **Past vocabulary validity:** Not stored in `KVCache`; enforced inductively by the live verifier rejecting any out-of-range token on Turn $t$ (which gives unconditional `sessionMatchesExact_eq_full`).
2. **Range-condition latching (`pastOk`):** Once any turn fails a range condition, `pastOk` latches `false`; a live verifier rejecting failed turns maintains `pastOk = true` inductively without extra in-SNARK state.
3. **`externalInput.size ≥ 1`:** Keeps `modelOutput[0]`'s predictor inside the current chunk's `allChoices`. Empty-input continuations can be supported later by caching the prior turn's last `choice : Nat`.
4. **Uniform KV boundary:** Dense (`experts = 0`), MoE (`experts > 0`), `rotary = true`, and `rotary = false` layers all share the exact same clamped 12-bit `(key, value)` cache boundary of width `keyValueHeads * headDim`.

---

## 8. Milestone 2 — Protocol Design, Proof-Size & Cost Analysis

### 8.1 Purpose & Core Research Questions
Before implementing the executable toy prover and live verifier (Milestone 3), Milestone 2 settles **how** the incremental protocol is structured and **quantifies its exact proof size, prover work, verifier work, and practical regimes** — anchored directly to FlashProve's own formal Mathlib-free layout and proof-size definitions (`OnBytes/Model/LayerLayout.lean`, `AttentionPlan.lean`, `RoundSizes.lean`, `OnBytes/Params/ProofLayout.lean`) and empirical H100 baselines (`docs/figures.tsv`).

Specifically, Milestone 2 answers four concrete questions:
1. **Protocol design space:** What are the exact trade-offs between (a) per-turn vs. fixed-size paged KV blocks, (b) unbatched $O(t)$ vs. folded $O(1)$ past-KV openings, and (c) per-turn weight openings vs. candidate **temporal weight-opening batching** across $k$ non-destructive turns?
2. **Proof-size bounds:** How big is a Turn-$t$ proof (in MB, relative to FlashProve's 18.78 MB), and how does it scale with turn index $t$ ($O(1)$ vs. $O(\log t)$ vs. $O(t)$)?
3. **Prover-work & crossover bounds:** For what `(model size, turn count N, chunk size c, concurrent batch, temporal batch k)` does incremental KV-cache beat naive repeated FlashProve in trace work and in projected H100 wall-clock time?
4. **Restrictions & regimes:** What concrete constraints do short chunks (RS padding/blinding), 400B PCIe weight streaming, and Leaf-Table query budgets impose?

### 8.2 Lean Specification & Cost-Model Modules (`kv-prove/`, Zero Mathlib)
1. **`KVProve/Policy.lean` (Specification Layer):**
   - `SpanPolicy` (`exact` | `clippedGap C theta cap`), `PolicySpan` partitioning `Turn.modelOutput`, `turnMatchesPolicy`, `sessionMatchesPolicy`.
   - Theorem `turnMatchesPolicy_exact_iff`: all-`exact` spans reduce identically to Milestone 1's `turnMatchesExact`.
2. **`KVProve/Protocol.lean` (Protocol Structs & Modes):**
   - `KVLayout` (`perTurn` | `paged pageSize`), `KVOpeningMode` (`perBlock` | `folded`), `WeightOpenMode` (`everyTurn` | `temporalBatch k`).
   - `BlindingBudget`, `KVBlockCommitment`, abstract `InputReceipt`, `SessionState`, and `TurnProofShape`.
3. **`KVProve/CostModel.lean` (Anchored to FlashProve `OnBytes` Layouts + `docs/figures.tsv`):**
   - Formalizes exact element counts, RS encoding work, BLAKE2b Merkle hashes, sumcheck field ops, proof bytes, and Leaf-Table budget consumption directly over `IntegerTransformer.Settings` and `TurnSchedule`, cross-checked against FlashProve's `OnBytes/Model/LayerLayout.lean` / `RoundSizes.lean` / `ProofLayout.lean`.
   - Adds H100 calibration constants from `docs/figures.tsv` (`batch = 1`: 58.8 s, `batch = 8`: 13.4 s/req, `batch = 24`: 9.2 s/req, proof: 18.78 MB, commit: 38m 44s, 688,127 batches/leaf) to compare **naive repeated FlashProve**, **incremental KV-cache** (across layout/opening/temporal-batch modes), and **post-hoc one-shot** (reference floor).
   - **Machine-checked theorems (zero `sorry`):**
     - `incremental_trace_le_naive`: incremental full-layer trace work $\le$ naive repeated FlashProve for all $N \ge 1$ (strictly smaller for $N \ge 2$).
     - `folded_proofSize_const_in_t`: under folded past-KV openings, per-turn proof size is bounded independently of turn index $t$ (or $O(\log t)$ under tree openings).
     - `kv_fraction_bound`: exact KV-to-trace ratio bound in terms of GQA ratio `keyValueHeads / queryHeads`.
4. **`KVProve/CostReport.lean` (`lake exe kv-cost-report`):**
   - Prints comparison tables for **Tiny GQA**, **Llama-3.1 8B** (VRAM-resident), **Llama-3.1 70B** (VRAM-resident), and **Llama-4 Maverick 400B** (232 GB CPU→GPU PCIe-streamed) across $N \in \{1, 2, 5, 10, 20\}$, $c \in \{16, 64, 128, 256\}$, `batch ∈ {1, 8, 24}`, and temporal batch $k \in \{1, 5, 10\}$.

### 8.3 Acceptance Criteria for Milestone 2
- `lake build` compiles in **< 5 s** (zero Mathlib, zero `sorry`, standard axioms only).
- `turnMatchesPolicy_exact_iff`, `incremental_trace_le_naive`, `folded_proofSize_const_in_t`, and `kv_fraction_bound` machine-checked.
- Calibration sanity check: Maverick 400B ($N = 1, c = 1024$) reproduces FlashProve's `docs/figures.tsv` baselines (`batch = 1` ~58.8 s, `batch = 24` ~9.2 s/req, proof ~18.8 MB).
- `lake exe kv-cost-report` outputs clear tables settling Prior Beliefs 1–2 and Open Questions 1–2 from Section 5.3.

### 8.4 Findings & Design Decisions Settled by Milestone 2 (Branch `kv-prove-m2`, PR #11)
Implemented in `kv-prove/` (7 theorems checked under `[propext, Quot.sound]` only, calibrated to `docs/figures.tsv` within 0.0–0.8%). Five concrete findings now govern Milestone 3:
1. **VRAM-resident vs. PCIe-streamed hardware regimes:**
   - **Llama-3.1 8B (5 GB VRAM) & 70B (38 GB VRAM):** Wall-clock crossover is **`N = 2`** even at `batch = 1` (`c = 128`), achieving **4.49× / 4.30×** at `N = 10` and **8.25× / 7.89×** at `N = 20` (within ~15% of post-hoc one-shot on 8B).
   - **Maverick 400B on 1× H100 (232 GB CPU→GPU PCIe):** At `batch = 1, k = 1`, **98.2%** of time is the 51.75 s PCIe weight-streaming floor (only **1.07×** at `N = 10`). Breaking this floor requires either **concurrent multi-agent batching** (`batch = 24` → **2.24×** at `N = 10`, **3.80×** at `N = 20`), **temporal weight-opening batching** (`batch = 1, N = 10`: `k = 5` → **5.01×**, `k = 10` → **9.25×**, within 0.3% of one-shot), or **multi-GPU VRAM-resident serving** (e.g., 8× H100, matching production vLLM — to be added as an explicit row in `CostModel.lean`).
2. **Decision — `folded` past-KV openings are mandatory:** `perBlock` proof size grows linearly in $t$ and exceeds naive FlashProve by `N = 20`. `folded` keeps per-turn proof size strictly constant in $t$ (**≤ 11.73 MB** on 8B, **≤ 16.85 MB** on 400B) and reduces total $N$-turn proof bytes from $O(N^2)$ to $O(N)$.
3. **Decision — `perTurn` KV blocks as default (keeping `paged` in the model):** Even at `c = 16` with 64 random blinding rows, `perTurn` commits `80` rows vs. `128`/`192` for `paged 64`/`128`, and committed KV is still only **6.1%** of total trace (1.8% at `c = 128`). Because vLLM's PagedAttention is a GPU memory layout that produces the exact same mathematical $(K, V)$ values, `perTurn` is 100% compatible with vLLM-served tokens.
4. **Honest limit on `SpanPolicy` (`cap = 0`) for long code tool calls:** While `cap = 0` works cleanly on short high-confidence tool arguments, long code-generation tool calls served in BF16 will still exhibit float-vs-integer disagreements (~6.8%). Achieving zero false rejects *and* zero forgery room on long critical spans requires switching the server to the exact integer model during those spans; otherwise BF16 carries an inherent completeness-vs-forgery trade-off that must be stated transparently in our Claim Card.
5. **Leaf-Table query budget:** A 10-turn session uses <0.002% of one Leaf Table (`688,127` batches/leaf).

---

## 9. Milestone 3 — Full-Model Zero-Trust Prover & Live Verifier (Split into 3a & 3b)

**Why we build our own CPU prover for tiny models:** FlashProve's executable Transformer prover (`cp_prove`) is H100 CUDA-only (`sm_90a`), and `lean/OnBytes/Prover/` only implements the generic Merkle/Fiat–Shamir compiler wrapper over an abstract IOP strategy (not a Transformer prover). Because our tiny synthetic GQA model (`L = 2, d = 8, hidden = 16, V = 16`) has `8 × 8` and `8 × 16` matrices, proving **every single layer** end-to-end in pure Mathlib-free Lean 4 on CPU runs in under a second — giving us a **100% zero-trust end-to-end system** where the live verifier sees zero weights, zero raw KV cache, and zero hidden activations.

### Assurance Discipline: Protocol Contract (Both Sides) First → Executable Implementation Second
- **Soundness** rests solely on the **Verifier** (security never trusts the prover).
- **Completeness** and **Weight Hiding** also require an explicit **Prover contract** (the prover must emit proofs accepted by the verifier and must apply fresh blinding rows + column salts to every KV block without coin reuse).
Accordingly, both Milestone 3a and 3b define the exact **Round 1 Protocol Contract (Proof types + Verifier checks + Prover blinding/completeness contract)** first, followed by **Round 2 Executable Prover + Completeness Proofs + Adversarial Tests**.

### 9A. Milestone 3a — Cryptographic Core, Sumcheck & Folded KV-Cache Seam

#### Purpose & Direct FlashProve Imports
Build and verify the core cryptographic building blocks in Mathlib-free Lean 4 by importing FlashProve's own zero-Mathlib crypto modules directly from `../lean` in `kv-prove/lakefile.toml`:
```toml
[[lean_lib]]
name = "FlashProveCrypto"
srcDir = "../lean"
roots = ["OnBytes.Field.Ext", "Fmt.Blake2bFast"]
```
This gives direct access to FlashProve's Goldilocks base field `OnBytes.F` ($p = 2^{64} - 2^{32} + 1$), cubic extension `OnBytes.E = F[X]/(X^3 - 2)` (`addE`, `subE`, `mulE`, `invE`, `foldPairE`), and native BLAKE2b (`Fmt.blake2bF`) with zero duplication.

#### Exact Module & Contract Breakdown (`kv-prove/`, Zero Mathlib)
1. **`KVProve/Crypto.lean`:**
   - Field embeddings: `intToF (x : Int) : OnBytes.F` (signed residue mod $p$), `intToE (x : Int) : OnBytes.E`, `eToBytes : E → ByteArray` (24B LE), `bytesToE : ByteArray → E`, and `evalMLE (table : Array E) (r : Array E) : E` (multilinear extension via `foldPairE`).
   - Domain-separated BLAKE2b `Transcript`: `init (label : String)`, `absorbBytes`, `absorbE`, `challengeE`, `challengeNat`, and 32-byte `seal` chaining Turn $t-1 \to t$.
   - Column-oriented BLAKE2b `MerkleTree`: `MerklePath` (`index : Nat`, `siblings : Array ByteArray`), `verifyPath` (Round 1 verifier spec), `build` / `root` / `openCol` (Round 2), plus **machine-checked theorem `merkle_verifyPath_complete`**.
   - Concrete `InputReceipt` MAC behind the pluggable `verifyReceipt` interface (`signReceiptMAC` / `verifyReceiptMAC` via `Fmt.blake2bF`).
2. **`KVProve/Sumcheck.lean`:**
   - *Round 1 (Verifier):* `RoundPoly` (`c0 c1 c2 : E`, `eval`), `SumcheckProof` (`rounds : Array RoundPoly`), and `verifySumcheck (tr : Transcript) (numVars : Nat) (claimedSum : E) (proof : SumcheckProof) : Option (Array E × E × Transcript)`.
   - *Round 2 (Prover & Proof):* Linear-time bookkeeping `proveSumcheck (tr : Transcript) (a b : Array E) : SumcheckProof × Array E × E × Transcript` for $\sum_{x \in \{0,1\}^v} A(x) B(x)$ over `E` + **machine-checked theorem `sumcheck_complete`** proving honest `proveSumcheck` always passes `verifySumcheck` with `finalVal = mulE (evalMLE a r) (evalMLE b r)` (zero `sorry`, standard axioms only).
3. **`KVProve/KVCommit.lean`:**
   - *Round 1 (Verifier + Prover Blinding Contract):* `FoldedColOpening`, `FoldedKVOpeningProof`, and `verifyFoldedKVOpening` (deriving random folding challenge $\alpha \in E$ and query column indices from `Transcript`, checking `evalMLE combinedRow r == ∑ α^b · claimedEvals[b]`, and verifying each queried column's Merkle paths against `SessionState.kvBlocks[b].root` and linear fold agreement).
   - *Round 2 (Prover):* `commitKVBlock` (`perTurn`, appending fresh BLAKE2b-derived blinding rows and column salts from a per-turn seed, returning 32-byte `KVBlockCommitment` for Bob + warm `ProverKVBlock` kept in Alice's `ProverState` for zero re-encoding / Merkle rebuilding on Turn $t+1$) and `proveFoldedKVOpening` ($\text{Combined} = \sum_{b=0}^{t-2} \alpha^b \text{Block}_b$).
4. **`KVProve/AttnProof.lean` + `KVProve/CostModel.lean` (`8× H100` multi-GPU row):**
   - `verifyAttnTurn` (Round 1) & `proveAttnTurn` (Round 2): proves and verifies cross-turn attention score dot products $s_{ij} = q_i \cdot k_j$ and value mixes $\text{acc}_i = \sum_j e_{ij} v_j$ against `Sumcheck.lean` + `KVCommit.lean` on real `runChunk` traces.
   - Adds `maverick400B_8xH100` (232 GB VRAM-resident across 8× H100s, zero PCIe weight streaming) to `CostModel.lean` & `CostReport.lean`.
5. **`KVProve/M3aTest.lean` (`lake exe kv-m3a-test`):**
   - Honest 3-turn Dense GQA cross-turn attention + folded KV opening accepts (`PASS`).
   - All 4 adversarial attacks reject (`accept = false`): (a) tampered past KV entry, (b) swapped KV block root, (c) corrupted Sumcheck round polynomial, (d) invalid `InputReceipt` MAC.

#### Acceptance Criteria for Milestone 3a
- `lake build` compiles cleanly in **< 10 s** (zero Mathlib, zero `sorry`).
- `merkle_verifyPath_complete` and `sumcheck_complete` proved with standard axioms only (`#print axioms` checked).
- `lake exe kv-m3a-test` passes all honest and adversarial tests; `lake exe kv-cost-report` prints the new `8× H100` VRAM-resident Maverick 400B comparison row.

#### Findings & Verified Results from Milestone 3a (Branch `kv-prove-m3a` @ `4286fb2a`, PR #12)
- **Zero-Mathlib crypto reuse confirmed:** `FlashProveCrypto` (`OnBytes.Field.Ext` + `Fmt.Blake2bFast`) builds cleanly with zero Mathlib (49.1 s initial cached build; 11.4 s incremental across all 4 executables; `kv-m3a-test` executes in 0.215 s).
- **Machine-checked completeness:** Both `merkle_verifyPath_complete` and `sumcheck_complete` verified with zero `sorry` under `[propext, Classical.choice, Quot.sound]`.
- **Cross-turn attention & adversarial verification:** Honest 3-turn Dense GQA (Turn 2: 24 score + 32 valMix Sumchecks; Turn 3: 36 score + 48 valMix Sumchecks) accepted; all 4 adversarial attacks (tampered past KV entry, swapped KV root, corrupted Sumcheck poly, invalid `InputReceipt` MAC) returned `accept = false`.
- **Multi-GPU `8× H100` Maverick 400B (640 GB VRAM, zero PCIe) vs. `1× H100` (`c = 128`, `perTurn + folded`):**
  - `B = 1, N = 10`: **1.87×** (`82.4 s → 44.2 s`, vs. `1.07×` on `1× H100`); `N = 20`: **2.99×** (`274.2 s → 91.6 s`).
  - `B = 24, N = 10`: **4.54×** (`49.0 s → 10.8 s`, within 16% of one-shot `9.3 s`); `N = 20`: **8.34×** (`207.5 s → 24.9 s`).
  - Temporal batching on `8× H100` (`B = 1, N = 10`): `k = 5` → **5.05×** (`16.3 s`), `k = 10` → **6.42×** (`12.8 s`, within 1.7% of one-shot `12.6 s`).

---

### 9B. Milestone 3b — Full-Model Zero-Trust Prover & Live Verifier on Tiny Synthetic Models

#### Purpose
Close the loop from Milestone 3a's incremental attention seam to a **complete, zero-trust, full-model multi-turn prover and live verifier** on our tiny synthetic GQA model (`L = 2, d = 8, hidden = 16, V = 16`) — where **every single layer** of `IntegerModel/Model.lean` (weights, linear projections, RMSNorm, RoPE, cross-turn attention, FFN, softmax/SiLU lookups, range checks, and output head) is cryptographically proved and verified, and Bob has zero access to weights, past KV caches, or hidden activations.

#### Round 1 (Spec & Verifier) → Round 2 (Prover & Tests) in `kv-prove/` (Zero Mathlib)
1. **`KVProve/WeightCommit.lean` (Offline Phase):**
   - *Round 1:* `WeightCommitment` ($C_M$) & `verifyWeightOpening`.
   - *Round 2:* `commitWeights` (committing `embedding`, `Wq`, `Wk`, `Wv`, `Wo`, `W_gate`, `W_up`, `W_down`, `head` into 32-byte Merkle root $C_M$) + `proveWeightOpening`.
2. **`KVProve/Lookup.lean` (Non-Linearities & Range Checks):**
   - *Round 1:* `LogUpProof` & `verifyLogUp` ($\sum \frac{1}{\gamma - a_i} = \sum \frac{m_j}{\gamma - t_j}$) for `EX` softmax table, `SiLU` table, 12-bit clamps, and range checks (`fits16` / `smallness`).
   - *Round 2:* `proveLogUp` + machine-checked completeness theorem **`logup_complete`**.
3. **`KVProve/LayerProof.lean` (Full Layer Spec & Proving):**
   - *Round 1:* `verifyLayerTurn` enforcing every equation of `IntegerModel/Model.lean` for the new chunk (embedding, RMSNorm, $W_q/W_k/W_v$ MatMul Sumchecks against $C_M$, RoPE, cross-turn attention via `AttnProof.lean`, $W_o$ + residual, FFN `W_gate`/`W_up`/`SiLU`/`W_down` + residual, final norm + `W_head`).
   - *Round 2:* `proveLayerTurn` generating those proofs from `runChunk`.
4. **`KVProve/Prover.lean` & `KVProve/Verifier.lean` (End-to-End `verifyTurn` / `proveTurn`):**
   - `verifyTurn` takes **only** `(weightCommitId C_M, SessionState, Turn, SpanPolicy, InputReceipt?, TurnProof)` — zero weights, zero raw KV cache, zero hidden activations — and advances `SessionState` only on accept.
   - `proveTurn` runs `runChunk` + full-layer proving + `commitKVBlock` + folded past-KV opening + span-adaptive output check, emitting `(TurnProof, updatedProverState, exactCounters)`.
5. **`KVProve/VerifyTest.lean` (`lake exe kv-verify-test`) & UI Integration:**
   - **Honest end-to-end runs:** Multi-turn sessions on tiny synthetic GQA (`exact` and mixed `clippedGap` + `exact` span policies, with and without signed `InputReceipt`) accept on every turn.
   - **Full adversarial suite (all 7 MUST return `accept = false`):** (1) forged output token in an `exact` span, (2) tampered model weight, (3) tampered FFN / RMSNorm intermediate activation, (4) tampered past KV entry, (5) swapped KV root, (6) corrupted Sumcheck polynomial, (7) invalid `InputReceipt` signature.
   - **Cost-counter cross-check:** Verifies `proveTurn`'s emitted counts against Milestone 2's `CostModel`.
   - **UI integration (optional follow-up):** Wire live `proveTurn` / `verifyTurn` + `CostModel` into `kv-prove/ui/`.

#### Acceptance Criteria for Milestone 3b (Completed — Draft PR #13, `kv-prove-m3b`)
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings; 9 files changed, `+2,800 / -17` lines).
- **Axiom audit:** `logup_complete`, `sumcheck_complete`, and `merkle_verifyPath_complete` depend only on `[propext, Classical.choice, Quot.sound]`.
- **End-to-end honest runs (`lake exe kv-verify-test`):**
  - Offline weight commitment $C_M$: 16 matrices committed in `1 ms`.
  - All-exact (`cap = 0`) 3-turn zero-trust session: `accept = true` on all 3 turns (`64–68 ms` prove, `62–72 ms` verify; `169 KB → 360 KB → 532 KB`), with `kvRows/turn = 20` matching `CostModel` and `incTrace = 9984` vs `naiveTrace = 19968` (`2.0×` savings over 3 turns).
  - Mixed `clippedGap` + `exact` + signed `InputReceipt` 3-turn session: `accept = true` on all 3 turns (`66–68 ms` prove, `63–72 ms` verify).
- **Adversarial rejection suite:** 7/7 attack vectors rejected (`accept = false`, `stateUnchanged = true`), including weight tampering ($W'$ vs $C_M$) and FFN/RMSNorm activation tampering.
- **Concrete findings from Milestone 3b (informing Milestone 4a & future optimizations):**
  1. *Merkle-path growth on tiny toy models:* Even with folded RS/sumcheck openings, each past turn has its own Merkle root, so Bob verifies `t - 1` Merkle paths at the queried columns (`169 KB → 360 KB → 532 KB` across Turns 1–3 on the toy model). Negligible next to an 11–27 MB 8B–400B proof, but a clear target for Merkle multiproofs or hierarchical KV trees.
  2. *Scope boundaries kept explicit for Milestone 4a:* Milestone 3b proves dense GQA end-to-end (matching `IntegerModel/Model.lean` dense mode; MoE router/expert proving is not yet wired into `LayerProof.lean`), and `LayerProof.lean` transmits intermediate layer activations directly inside `TurnProof` (appropriate for a tiny synthetic model where $d = 8$, whereas a production prover commits to them in a trace PCS table). Neither affects Milestone 4a/4b's soundness theorems for our incremental KV-binding and multi-turn composition seams.
- What remains for **Milestone 3.1–3.2** (before Milestone 4a): eliminating the three realism gaps between PR #13 and a production-shape 8B–400B succinct prover (LSM KV compaction + `F`-native leaves + batched openings in 3.1; Trace PCS commitment for intermediate activations + MoE layer proving in 3.2).

---

### 9C-0. Milestone 3.05 — Baseline Prover↔`CostModel` Lock-In & Modular Extension Hooks

#### Purpose
Before adding any new optimizations, lock down an **exact, verified baseline** connecting our existing Milestone 3b prover/verifier (`Verifier.lean`'s `measureTurnProof`) to `CostModel.lean`, and structure `Protocol.lean` / `CostModel.lean` with clean modular configuration knobs so every future optimization (3.1, 3.2, ...) can be specified and compared apples-to-apples against this baseline.

#### Concrete Deliverables (`kv-prove/`, Zero Mathlib)
1. **Modular Protocol Cost Configuration (`KVProve/Protocol.lean`):**
   - Introduce a clean `ProverConfig` (or modular mode fields) explicitly naming the current Milestone 3b baseline choices — `kvCompaction := .uncompacted`, `kvLeafEncoding := .extE24`, `matmulBatch := .separate7`, `merkleOpen := .individual` — so future milestones add new variants without breaking or rewriting the baseline.
2. **Exact Milestone 3b Baseline Model (`KVProve/CostModel.lean`):**
   - Add a concrete `toyBaselineTurnCost` (exact algebraic formula for our Milestone 3b `TurnProof` bytes, `merkleHashes`, `sumcheckRounds`, `logupEntries`, and `activeKVBlocks` as a function of `(Settings, pastBlocks, chunkLen)`) alongside the existing production 8B/70B/400B H100 `CostModel` (explicitly keeping **exact algebraic counts** separate from **H100 wall-clock projections** calibrated to `docs/figures.tsv`).
   - Also expose the exact $O(t)$ past-KV Merkle-path term honestly in `CostModel.lean` when `kvCompaction = .uncompacted` (closing the discrepancy between `KVCommit.lean` and `CostModel.lean`).
3. **Exact Baseline Assertion (`KVProve/VerifyTest.lean` & `CostReport.lean`):**
   - Assert exact agreement between live `measureTurnProof` and `CostModel.lean`'s Milestone 3b baseline formula across Turns 1, 2, 3 in `kv-verify-test` (not just `kvRows/turn`, but `activeKVBlocks`, `sumcheckRounds`, `merkleHashes`, and `proofBytes`).
   - Print a clean **Milestone 3b Locked Baseline** section in `lake exe kv-cost-report`.

#### Acceptance Criteria for Milestone 3.05
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings).
- `lake exe kv-verify-test` asserts exact equality between live `measureTurnProof` counters and `CostModel.lean`'s Milestone 3b baseline predictions, and all 7/7 adversarial rejections still pass.
- `Protocol.lean` and `CostModel.lean` are cleanly structured so Milestone 3.06 and 3.1a can prove extrinsic code-to-cost theorems and plug in new optimization variants against the locked 3.05 baseline.

---

### 9C-0b. Milestone 3.06 — Extrinsic Code↔`CostModel` Soundness Theorems

#### Purpose
Runtime tests in `VerifyTest.lean` check `measureTurnProof == CostModel` on one 3-turn trace; **Milestone 3.06 upgrades that link from empirical testing to machine-checked extrinsic Lean proofs** over *all* well-formed inputs (without polluting `TurnProof` with dependent types). This establishes a strict engineering invariant for the rest of the project:

> [!IMPORTANT]
> **Extrinsic Optimization Rule:** Every future ZK optimization (Milestone 3.1b, 3.2, ...) must ship with an **extrinsic Lean theorem** proving that the actual executable prover function satisfies its new `CostModel` bound — which, composed with the `CostModel` before-vs-after theorem, gives a **machine-checked end-to-end proof that the real implementation is strictly smaller/cheaper than the prior baseline**.
>
> **Ground-Truth & Mismatch Resolution Rule (Milestone 3.06):** During Milestone 3.06, the **Milestone 3b prover is the ground truth** — do **not** silently optimize or alter the prover to make a proof pass. If proving an extrinsic theorem surfaces a mismatch between the prover and `CostModel.lean`, **surface it explicitly**: fix `CostModel.lean` to match what the Milestone 3b prover actually does, and if the mismatch reveals an unforeseen inefficiency in the prover, record it as a candidate optimization postponed to Milestone 3.1a+.

#### Concrete Deliverables (`kv-prove/KVProve/CostProofs.lean`, Zero Mathlib)
Prove extrinsic theorems directly on the executable Milestone 3b prover functions (zero `sorry`, standard axioms only):
1. **`commitKVBlock_rows_eq_costModel`:** For any `Settings`, `chunkLen`, and `BlindingBudget`, `(commitKVBlock ...).block.numRows` equals `CostModel`'s exact `kvRowsCommitted` formula.
2. **`proveFoldedKVOpening_hashes_eq_costModel` & `proveFoldedKVOpening_bytes_eq_costModel`:** For any uniform array of `pastBlocks`, `numQueries`, and `rowIndices`, `foldedKVOpeningHashes (proveFoldedKVOpening ...)` and `foldedKVOpeningBytes (proveFoldedKVOpening ...)` equal `CostModel`'s exact uncompacted baseline formulas.
3. **`proveTurn_structuralCounters_eq_costModel`:** For any well-formed turn input, `measureTurnProof (proveTurn ...)` satisfies exact equality with `CostModel.m3bBaselineTurnCost` on all data-independent structural counters (`activePastKVBlocks`, `kvRowsCommitted`, `merkleHashes`, and worst-case upper bound on `proofBytes` / `sumcheckRounds` for data-dependent active-table LogUps).

#### Acceptance Criteria for Milestone 3.06
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings).
- `#print axioms` on all extrinsic theorems in `KVProve/CostProofs.lean` depend only on `[propext, Classical.choice, Quot.sound]`.

---

### 9C-0c. Milestone 3.07 — Roofline & Multi-GPU Cluster Hardware Model (Layer 2 Upgrade)

#### Purpose
Upgrade **Layer 2** of `CostModel.lean` from simple linear throughput functions (`traceTimeUs`, `attnTimeUs`) into a principled **Roofline + Multi-GPU Cluster Model** — driven directly by Layer 1's exact algebraic counts (`bytes`, `ops`, `merkleHashes`, `sumcheckRounds`) and calibrated to FlashProve's `docs/figures.tsv` — so we can reason formally about which ZK optimizations actually scale on `1× H100` (PCIe-bound) vs. `8× H100` (VRAM/NVLink-bound) clusters instead of optimizing only for a CPU.

#### Concrete Deliverables (`kv-prove/KVProve/CostModel.lean`, `CostReport.lean`, Zero Mathlib)
1. **Rich `HardwareProfile`:** Explicit hardware ceilings (`numGPUs`, `vramPerGPU_GB`, `hbmGBs`, `pcieGBs`, `nvlinkGBs`, per-GPU field-op and BLAKE2b throughput calibrated to `docs/figures.tsv`, plus inter-GPU barrier latency).
2. **Per-Stage Roofline Model:** For each prover kernel (`rsEncode`, `merkleHash`, `sumcheck`, `weightOpen`, `kvOpen`), compute `max(computeTime, bandwidthTime)` + multi-GPU parallel scaling (`parallelWork / numGPUs + commBytes / nvlinkGBs + syncRounds * barrierLatency`).
3. **Hardware-Aware Regime Theorems (zero `sorry`, standard axioms only):**
   - Prove explicit bottleneck dominance / sensitivity theorems showing when a Layer 1 reduction (e.g., 3× smaller `baseF8` KV leaves, RLC MatMul fusion, or `temporalBatch k`) moves Layer 2 wall-clock time vs. when it is masked by the `1× H100` PCIe weight-streaming cliff.
   - Maintain exact calibration to FlashProve's published `docs/figures.tsv` `1× H100` numbers (`CALIBRATION STATUS : PASS`).

#### Acceptance Criteria for Milestone 3.07 (Completed — Draft PR #15, `kv-prove-m3-07`)
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings, `7.71 s` incremental).
- `docs/figures.tsv` Roofline calibration: `CALIBRATION STATUS : PASS` (`58.79 s` vs. `58.80 s` at `B=1`, `9.20 s` vs. `9.21 s` at `B=24`).
- **Concrete Layer 2 findings (`N = 10, c = 128`, Incremental KV):**
  - `Llama-3.1 8B 1×H100 B=1`: `5.74 s` (`compute`-bound); `70B 1×H100 B=1`: `30.08 s` (`compute`-bound).
  - `Maverick 400B 1×H100 B=1`: `527.19 s` (`517.47 s` PCIe, `pcie`-bound) → `B=24`: `31.28 s` → `k=10`: `61.46 s`.
  - `Maverick 400B 8×H100 B=1`: **`5.83 s`** (`5.56 s` compute + `0.27 s` NVLink/sync, `0.00 s` PCIe, `compute`-bound) → `B=24`: **`1.55 s`**.
- **7 proved Layer 2 theorems (`[propext, Quot.sound]` only, no `Classical.choice`):** `rooflineStage_ge_compute`, `rooflineStage_ge_bandwidth`, `roofline_bandwidthBound_mono_in_bytes`, `roofline_bandwidthBound_strict_lt_in_bytes`, `roofline_8xH100_weightOpen_lt_1xH100`, `roofline_pcieCliff_dominates_1xH100`, `roofline_pcieCliff_dominates_1xH100_incremental10`.

---

### 9C. Milestone 3.1a (Spec & Formal Cost Proofs) → Milestone 3.1b (Implementation)

> [!IMPORTANT]
> **Strictly ZK-Domain Optimization (Zero Change to Inference):** Every optimization in Milestone 3.1 operates **exclusively inside the ZK proving and verification protocol**. Not a single weight, activation, rounding rule, or KV-cache value in `IntegerModel.Model` or vLLM inference changes. We are proving the exact same fixed mathematical model — only changing how Alice commits, batches, and opens her proof data.

#### 9C-a. Milestone 3.1a — Protocol Spec & Pre-Implementation Cost Proofs (`kv-prove/`, Zero Mathlib)
Before modifying any prover implementation, define the **exact wire-format types and `CostModel` formulas** (including merge-consistency overhead!) for Milestone 3.1's optimizations and formally prove their exact improvements over the Milestone 3.05 baseline:
- **Exact protocol types/contracts:** `CompactedKVState` & `KVCompactionProof` (LSM binary merge-consistency contract), `FLeafMerkleTree` (8-byte `F`-native leaves), `RLCMatMulProof` (fused `Wq/Wk/Wv` and `W_gate/W_up`), and `MerkleMultiProof`.
- **Exact `CostModel.lean` formulas + 4 machine-checked improvement theorems (zero `sorry`, standard axioms only):**
  - `lsmActiveBlocks_le_log2`: $\text{popcount}(t) \le \lfloor \log_2 t \rfloor + 1 \le t$ (strict for $t \ge 2$).
  - `baseF8_kvLeafBytes_eq_third`: 8-byte `F`-native leaves are exactly $1/3$ of 24-byte `E` leaves.
  - `rlcFused4_matmuls_strict_lt`: 4 RLC-fused MatMul Sumchecks/layer < 7 separate/layer (42.9% reduction).
  - `m31_kvOpeningBytes_lt_m3b`: strictly smaller per-turn past-KV opening bytes vs. Milestone 3.05 baseline for all $t \ge 2$.
- **Audited `kv-cost-report` Formal Ablation Table:** Parameterized by `(ProverConfig, WeightOpenMode, HardwareProfile)`, toggling each optimization one at a time (`uncompacted → lsmBinary`, `extE24 → baseF8`, `separate7 → rlcFused4`, `individual → multiproof`, plus `temporalBatch k` and `1× H100 → 8× H100`) so every optimization's exact Layer 1 attribution (bytes, hashes, Sumcheck rounds, active KV roots) and Layer 2 Roofline interaction effect is documented cleanly for Milestone 5's technical report.
- **Completed Findings (Draft PR #16, `kv-prove-m3-1a`, `KVProve/M31Spec.lean`, +621 lines):**
  - 9 machine-checked theorems (`[propext, Quot.sound]` only, zero `Classical.choice`, zero `sorry`).
  - Pre-registered Tiny GQA reductions (including honest LSM merge overhead): Turn 2 `-31.4%`, Turn 5 `-56.8%`, Turn 8 (3 cascading merges, `21.0 KB` merge proof) `-56.5%`, Turn 9 (`8 → 1` root) `-64.0%` (`1,554.6 KB → 558.7 KB`).
  - Pre-registered Production Turn 65 (`past = 64`, `64 → 1` root): `kvOpenBytes` drops **52.3×** across 8B (`11.66 MB → 0.22 MB`), 70B (`29.16 MB → 0.56 MB`), and 400B (`17.49 MB → 0.33 MB`).

#### 9C-b. Milestone 3.1b — Implementation & Verification (`kv-prove/`, Zero Mathlib)
Implement the frozen Milestone 3.1a spec in `KVCommit.lean`, `Crypto.lean`, `WeightCommit.lean`, and `LayerProof.lean`:
1. **Binary (LSM-Tree / Bentley–Saxe) KV Compaction (`KVProve/KVCommit.lean`, `Protocol.lean`):**
   - *Plain-English intuition (ZK-only):* In Milestone 3a/3b, Turn $t$ kept $t - 1$ separate past Merkle roots (one per past turn), so even with folded Reed–Solomon proximity testing, Bob still verified $t - 1$ Merkle authentication paths per queried column ($O(t)$ proof bytes and verifier hashes). With binary compaction, Alice and Bob maintain a stack of power-of-two sized committed KV blocks, exactly like counting in binary (base 2):
     - Turn 1 commits a size-1 block → active roots: `[1]`.
     - Turn 2 produces a size-1 block → merges with the existing size-1 block into one freshly committed size-2 block → active roots: `[2]`.
     - Turn 3 produces a size-1 block → active roots: `[2, 1]`.
     - Turn 4 produces a size-1 block → cascades `1+1→2`, `2+2→4` → active roots: `[4]`.
   - *Technical spec:* After Turn $t$, `SessionState.kvBlocks` contains **at most $\text{popcount}(t) \le \lfloor \log_2 t \rfloor + 1$** active KV roots (e.g., at Turn 100, at most 7 roots instead of 100 — a ~14× drop; at Turn 8, just **1** root!). Each past KV row is re-encoded at most $\log_2 t$ times ($< 0.5\%$ prover work because KV is only $0.8\%\text{–}1.6\%$ of the layer trace).
   - *Compaction soundness / binding:* Whenever two blocks $(B_1, B_2)$ merge into $B_{12}$, Alice emits `KVCompactionProof` proving consistency of $B_{12}$ against $(B_1, B_2)$ at a fresh Fiat–Shamir point so she cannot alter past KV entries during a merge.
   - *Formal invariant to prove:* `compactedBlocks_le_log2 : (compactKVState st).kvBlocks.size ≤ Nat.log2 t + 1` (0 `sorry`, standard axioms only).

2. **`F`-Native 8-Byte KV Leaves (`KVProve/KVCommit.lean`, `Crypto.lean`):**
   - *Plain-English intuition (ZK-only):* All clamped KV entries in `IntegerModel.Model` are 12-bit integers, which live in the **base field $F$** (Goldilocks 64-bit, **8 bytes** per element), not the cubic extension field $E = F[x]/(x^3 - 7)$ (**24 bytes** per element). Storing KV leaves as 8-byte `F` elements (`fArrayToBytes`) and lifting into $E$ only during extension-field folding/Sumcheck cuts KV leaf bytes and leaf-hashing work by **3×** with zero loss of soundness.

3. **RLC-Batched Projection Sumchecks & Merkle Multiproofs (`KVProve/WeightCommit.lean`, `LayerProof.lean`, `Crypto.lean`):**
   - *Plain-English intuition (ZK-only):* In every transformer layer, the fixed model computes $Q = X W_q$, $K = X W_k$, $V = X W_v$ on the same input $X$, and $G = Y W_{\text{gate}}$, $U = Y W_{\text{up}}$ on the same input $Y$. With random Fiat–Shamir challenges $\beta_1, \beta_2, \beta_3 \in E$, Alice proves the combined linear identities
     $$Q + \beta_1 K + \beta_2 V = X \cdot (W_q + \beta_1 W_k + \beta_2 W_v), \qquad G + \beta_3 U = Y \cdot (W_{\text{gate}} + \beta_3 W_{\text{up}})$$
     cutting per-layer MatMul Sumchecks from 7 to **4** (42.9% reduction) with zero change to the computed matrices.
   - *Merkle multiproofs (`Crypto.lean`):* Deduplicate shared internal sibling hashes near the root across queried columns (`MerkleMultiProof` + proved completeness `merkle_verifyMultiProof_complete`), cutting Merkle bytes and hashes by 30–50%.

#### Acceptance Criteria for Milestone 3.1b
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings).
- `#print axioms` on `compactedBlocks_le_log2`, `merkle_verifyMultiProof_complete`, `logup_complete`, and `sumcheck_complete` depend only on `[propext, Classical.choice, Quot.sound]`.
- `lake exe kv-verify-test` runs an **8-turn** session showing Turn 8 has **1** compacted past KV root (instead of 7), live `measureTurnProof` matches Milestone 3.1a's pre-registered `CostModel` predictions, and **8/8 adversarial rejections** pass (including **Attack 8: tampered KV entry during LSM compaction merge**).

---

### 9D. Milestone 3.2 — Full FlashProve Security-Parity: ZK-RS Commitments, Trace PCS, Masked Sumcheck/LogUp & Hidden MoE

#### Purpose & Security-Parity Audit Finding
Our line-by-line security audit against FlashProve's actual Lean formalization (`AtFullSide/Face/TheSixLines.lean`, `Code/Facts.lean`, `Blocks/SumCheckBlock.lean`, `Blocks/LookupSim.lean`, `docs/how-hiding-is-checked.md`; full report in `flashprove_security_parity_audit.md`) identified that Milestone 3b (and even initial `M32Spec.lean` in PR #17) missed **five mandatory FlashProve security requirements** — affecting **both Zero-Knowledge (Weight/Activation/KV Hiding) and Soundness at scale**:

> [!CAUTION]
> **Mandatory Security & Soundness Fix (Not Merely an Optimization):**
> 1. **ZK Reed–Solomon Encoding (Fixes BOTH Soundness Distance & Hiding):** Hashing unencoded raw columns has minimum distance $1$ (a 1-entry forgery in a 1,024-column matrix passes 16 queries with $98.4\%$ probability — breaking `Cb.BCHKS46RowsAt`!) AND appending bottom blinding rows hides nothing when a column is opened. Every committed matrix (`WeightCommit`, `KVCommit`, `TraceCommit`) must use **ZK Reed–Solomon encoding** appending $r$ uniform mask symbols *along the codeword/column axis* + folded mask rows (matching `Code/Facts.lean` / `Enc.Props.hides_table`).
> 2. **Zero Clear Intermediate Activations:** All intermediate tensors live exclusively inside the ZK-RS blinded Trace PCS $C_{\text{trace}}^{(t)}$ (restoring both activation hiding AND 3,405×–6,315× succinctness).
> 3. **Masked Sumchecks & Committed/Masked LogUp:** Sumcheck round polynomials must be masked with a random masking polynomial (`Blocks/SumCheckBlock.lean`), and LogUp `multiplicities`, `activeTable`, and `limbsHi` must be committed inside $C_{\text{trace}}^{(t)}$ rather than sent in the clear (`Blocks/LookupSim.lean`).
> 4. **Hidden MoE Routing:** `MoERouterProof` must prove top-$k$ expert selection inside $C_{\text{trace}}^{(t)}$ without leaking `chosenExperts` or `gatingWeights` in the clear (which would leak private `W_router` weights).
> 5. **Enforced Query Budgets & Refusal Discipline:** Wire `st.budget.withinBudget` into `proveTurn`/`verifyTurn` (with repeated-opening KV mask budget $r_{\text{KV}} = (N - 1)\cdot q$ kept $< 0.2\%$ of total prover time via wide RS rows or free LSM re-blinding) and enforce `refusedHandsOutNoProof` (empty proof on refusal so failed attempts leak zero information).

**Efficiency impact confirmed (Audit §6):** Adding all five FlashProve ZK mechanisms changes our `CostModel.lean` projected speedups by **$< 1.5\%$** across all regimes (8B/70B VRAM stays **~4.3×–8.2×**, 400B temporal batching stays **~5.0×–9.2×**, crossover remains **Turn 2**).

#### Concrete Deliverables (`kv-prove/`, Zero Mathlib)
1. **Per-Turn Blinded Trace PCS (`KVProve/TraceCommit.lean`):**
   - *Plain-English intuition (ZK-only):* Instead of mailing Bob every intermediate activation matrix of Turn $t$, Alice packs all Turn-$t$ intermediate activations into a single base-field (`F`-native, 8-byte) **Trace Table**, appends random blinding rows, and sends Bob one 32-byte Merkle root $C_{\text{trace}}^{(t)}$. Every linear, residual, RMSNorm, RoPE, and elementwise equation in `IntegerModel.Model` is then checked via **multilinear Sumchecks** whose final evaluation claims are opened against $C_{\text{trace}}^{(t)}$ (and $C_M$ for weights, and `SessionState.kvBlocks` for past KV).
   - *Technical spec:*
     - Remove raw intermediate `Matrix` fields from `RMSNormProof`, `LayerTurnProof`, and `TurnProof` (`TurnProof` holds **only** public inputs/outputs, 32-byte roots $C_{\text{trace}}^{(t)}$ & $C_{\text{KV}}^{(t)}$, Sumcheck/LogUp proofs, and PCS openings).
     - Bind `newKVCommit` ($C_{\text{KV}}^{(t)}$) directly to the proved `(K, V)` slice of $C_{\text{trace}}^{(t)}$ at a fresh Fiat–Shamir point.
     - Prove completeness of `TraceCommit` opening (`traceCommit_verifyOpening_complete`, zero `sorry`).
2. **MoE Layer Proving (`KVProve/LayerProof.lean`, `WeightCommit.lean`):**
   - *Technical spec:* Extend `commitWeights` ($C_M$), `proveLayerTurn`, and `verifyLayerTurn` to handle `s.experts > 0`: commit router weights `W_router` and per-expert `W_gate_e`/`W_up_e`/`W_down_e` into $C_M$, prove router logits + top-$k$ expert selection + gated expert FFN sum against $C_{\text{trace}}^{(t)}$ and $C_M$, while keeping dense GQA (`s.experts = 0`) unchanged.
   - Add an honest multi-turn MoE (`experts = 2`) session test + **2 new adversarial tests** (tampered MoE router logit / wrong expert selected; tampered expert FFN weight) to `VerifyTest.lean`.

#### Acceptance Criteria for Milestone 3.2
- **Milestone 3.2a (Completed — Draft PR #17, `kv-prove-m3-2a`, `KVProve/M32Spec.lean`, +528 lines):**
  - `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings); 8 machine-checked theorems (`m32_explicitActivationBytes_eq_zero`, `m32_succinct_1000x_beats_explicit_largeModel`, `m32_succinct_beats_explicit_symbolic`, `m32_moe_zero_when_dense`, etc.).
  - Concrete succinctness numbers (`c = 128, q = 128`): **Llama-3.1 8B** `3.70 GB → 1.09 MB` (**3,405×**); **Llama-3.1 70B** `17.44 GB → 2.76 MB` (**6,315×**); **Maverick 400B** `6.51 GB → 1.61 MB` (**4,039×**, plus 24 MoE layers = `3.46 MB`).
- **Milestone 3.2b (Completed — Draft PR #20, `kv-prove-m3-2b` @ `f96c391d`, `10 files, +3,361 / -5` lines):**
  - `SuccinctTurnProof` contains **0 bytes** of raw intermediate activation matrices (`clearActBytes = 0`), uses rate-$\frac{1}{4}$ ZK-RS encoding (`ZKRS.lean`), Trace PCS (`TraceCommit.lean`), masked Sumcheck, committed LogUp, hidden MoE (`SuccinctLayer.lean`), enforced `BudgetState.withinBudget`, `TurnVerdict.refusedEmpty` (`0` bytes on refusal), and mod-`pGold` logit wraparound hardening across M3b/3.1b/3.2b.
  - 14 machine-checked completeness & extrinsic theorems (`0 sorry`, standard axioms only), honest 3-turn Dense GQA (`16.9–17.2 KB`) and MoE (`17.8–18.1 KB`) sessions pass, and **11 / 11 adversarial attacks** (including Attack 9 hidden trace/RS forgery, Attack 10 MoE router/expert tampering, and Attack 11 mod-`pGold` logit wraparound) are rejected.

---

### 9E. Milestone 3.3 — Formal Ablation Table & Interactive Live Succinct/ZK Web UI

#### Purpose
1. **Formal Ablation Table (`CostModel.lean` & `CostReport.lean`):** Wire Milestone 3.2b's ZK-RS repeated-opening mask overhead (`ProverConfig.m32FullZK`) additively into Layer 2 of `CostModel.lean` (keeping all M3b/M3.1b/M3.2b extrinsic proofs 100% green!) and emit a publication-grade **Formal Ablation Table** from `lake exe kv-cost-report` showing step-by-step Layer 1 attribution (bytes, hashes, Sumcheck rounds, active KV roots) and Layer 2 Roofline interaction effects (`1× H100` vs. `8× H100`, `B = 1` vs. `B = 24`, `k = 1` vs. `k = 10`).
2. **Live Cryptographic Web UI (`KVProve/JsonCli.lean` & `kv-prove/ui/`):** Upgrade `kv-prove/ui/` (PR #10, currently Milestone 1 reference-model only) into a live, transparent light-theme cryptographic dashboard backed by our compiled Milestone 3.2b `proveTurnM32` / `verifyTurnM32` binary.

#### Concrete Deliverables (`kv-prove/`, Zero Mathlib)
1. **Formal Ablation Table (`KVProve/CostModel.lean`, `CostReport.lean`):**
   - Add `ProverConfig.m32FullZK` (additive — zero edits to `m3bBaselineTurnCost` or `M31Spec`!) incorporating ZK-RS `ρ⁻¹ = 4` + wide-row packed repeated-opening KV mask overhead (`0.87%–9.66%` of KV) + masked Sumcheck/LogUp.
   - Add Section 9 (`FORMAL ABLATION TABLE`) to `lake exe kv-cost-report` toggling each optimization one-by-one (`M3b baseline → +LSM compaction → +F-native leaves → +RLC MatMul fusion → +Merkle multiproofs → +M3.2b ZK-RS Trace PCS`, plus `temporalBatch k` and `8× H100`).
2. **Live Succinct/ZK CLI (`KVProve/JsonCli.lean` — `lake exe kv-prove-cli`):**
   - Merge `origin/main` (which has `kv-prove/ui/` and `JsonCli.lean`) cleanly into `kv-prove-m3-3`.
   - Extend `kv-prove-cli` to execute real **`proveTurnM32` / `verifyTurnM32`** (selecting Dense GQA `experts = 0` or MoE `experts = 2`, plus span policy `exact` vs. mixed `clippedGap`), returning JSON with:
     - `verdict` (`accepted` | `refusedEmpty`), `verdictBytes`, `clearActBytes` (`0`), `rsBlowup` (`4`), `proveMs`, `verifyMs`,
     - `sessionState` (`turnsVerified`, `transcriptSeal`, `kvUsedQ / kvMaxQ`, `leafUsed / leafMax`, active compacted KV root stack),
     - `tamperResult` for live interactive attack simulation: `none` | `forged_token` | `tampered_trace_rs` | `tampered_moe_router` | `mod_pgold_wrap` | `exhausted_budget` (proving `accept = false` and `stateUnchanged = true` / `refusedEmpty = 0 B` live!),
     - `ablationSummary` (8B / 70B / 400B Layer 2 Roofline projections from `CostModel.lean`).
3. **High-Contrast Light-Theme Web UI (`kv-prove/ui/server.py`, `index.html`):**
   - Keep the clean high-contrast light theme, bound strictly to Tailnet (`100.118.32.36:8766`).
   - Add: (a) live **3-Pillar Security Badge** (`Clear Activations: 0 B | RS Blowup: 4× | Budget: used/max | Refusal: 0 B`), (b) **Interactive Attack Selector** (all 5 live attacks above with clear red rejection banner + unchanged `transcriptSeal`), (c) **Compacted KV Root Stack** visualizer (`popcount t`), and (d) **8B / 70B / 400B Roofline & Ablation Panel** populated directly from the Lean binary.

#### Acceptance Criteria for Milestone 3.3
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings) with **all** existing extrinsic proofs (`CostProofs`, `M31CostProofs`, `M32CostProofs`) and all 4 executables + 11/11 adversarial tests still passing.
- `lake exe kv-cost-report` prints `CALIBRATION STATUS : PASS` + Section 9 Formal Ablation Table.
- `kv-prove-cli` executes live `proveTurnM32`/`verifyTurnM32` (Dense GQA & MoE) and rejects all 5 interactive tamper modes via HTTP API (`server.py` verified via `curl` on Tailnet).

---

## 10. Milestone 4 — Machine-Checked Multi-Turn Cryptographic Soundness (`kasper-thinkpad-2`)

### 10.1 Purpose
Close the final assurance gap left after Milestone 3b: prove **machine-checked cryptographic soundness in Lean 4** (zero paper-only proofs, zero `sorry`, standard axioms only) for our incremental multi-turn protocol — showing that no polynomial-time cheating prover can fool our live verifier with probability exceeding an explicit negligible bound $\varepsilon$, while directly reusing FlashProve's cached Mathlib + `Cb` / `Hash` / `Iop` / `Cms` theorems on `kasper-thinkpad-2`.

### 10.2 Package Isolation & Direct Reuse of FlashProve's Proved Theorems
To keep `kv-prove/` fast and Mathlib-free (~2 s local laptop builds), Milestone 4 lives in a **separate Mathlib-enabled package `kv-prove-soundness/`** built on `kasper-thinkpad-2` (where Mathlib and FlashProve's `.olean` cache already exist). It imports `kv-prove/` and directly reuses **six** already-proved FlashProve modules (zero reinvention of standard textbook proofs):
- **`Alg.SumCheck`** (`lean/Alg/SumCheck.lean`, `RoundFormat.count_bad_le`): round-by-round Sumcheck soundness (at most $\delta_i$ bad challenges per round).
- **`Alg.Lookup`** (`lean/Alg/Lookup.lean`, `count_badAlpha_le`, `forall_key_in_table`): lookup soundness without protocol overhead.
- **`Cb.BCHKS46At` / `Cb.BCHKS46RowsAt`** (`lean/Cb/Gen/CodeListRSAt.lean:88,95`, proved in `Cb/Bridge/`): exact Johnson-radius Reed–Solomon row-folding proximity bound `bchksBound n k e` over $F \subseteq E$.
- **`Hash.MerklePure`** (`lean/Hash/MerklePure.lean`) & **`Compile.MerkleList`** (`lean/Compile/MerkleList.lean`): Merkle tree extraction, binding, and collision bounds.
- **`VerifiableInference.Desc.Plain.fold_chain`** (`lean/Johnson/Desc/Plain/FoldChain.lean:61`): generic round-by-round soundness composition (`Leads` / `Doomed`) across sequential IOR pieces.
- **`TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at`** (`lean/Johnson/TypedOracleCompiler/RecCompile/FrontRootAns.lean:75`): generic ROM index-binding knowledge soundness (`ZKCP.Gen.HasIndexBindingWith`) with explicit error bound `soundnessBoundOverTypedOracles W εs`.

### 10.3 Two-Stage Split: Statements First (§10A) → Frozen-Statement Proofs Second (§10B)
To guarantee that no theorem statement is quietly weakened or left with vacuous hypotheses during proving, Milestone 4 is strictly split into **types first (4a)** and **proof terms second (4b)**:

#### 10A. Milestone 4a — Theorem Statements & Spec Audit (`kv-prove-soundness/`)
Write and type-check all definitions and **exact theorem signatures** (with temporary `sorry` bodies) against `kv-prove/` and FlashProve's `Alg`/`Cb`/`Hash`/`Cms`, then audit every hypothesis and conclusion:
1. **`Soundness/Bridges.lean`:**
   - Bridge definitions mapping `OnBytes.E` to Mathlib `[Field E] [Fintype E]`, `KVProve.Sumcheck.verifySumcheck` to **`Alg.SumCheck.RoundFormat.count_bad_le`**, and `KVProve.Lookup.verifyLogUp` to lookup soundness.
2. **`Soundness/KVFoldSound.lean` (Novel):**
   - Exact statement of `kvFold_sound`: using **`Cb.BCHKS46RowsAt`** + **`Hash.MerklePure`**, `KVProve.KVCommit.verifyFoldedKVOpening` binds Turn $t$'s cross-turn attention evaluations to the exact $(K_{\le t-1}, V_{\le t-1})$ extracted in Turns $1 \dots t-1$, with explicit error bound $\frac{t - 2}{|E|} + \text{bchksBound} + \varepsilon_{\text{Merkle}}$.
3. **`Soundness/MultiTurnSound.lean` (Novel, Two-Layer Split):**
   Mirrors FlashProve's `SoundOfVerifyPolicy.lean` → `SoundOfVerifyAt.lean`:
   - **Single-turn bridge (`singleTurnStepSound_of_primitives`):** Derives `SingleTurnStepSound` from `Bridges` + `KVFoldSound` + `WeightCommit` so no single-turn soundness hypothesis is left unproved.
   - **Layer 1 (`multiTurnSound_underPolicy`):** If `KVProve.Verifier.verifyTurn` accepts Turns $1 \dots N$ under any generic `SpanPolicy` (and valid `InputReceipt`s), then except with probability $\le N \cdot \varepsilon_{\text{turn}} + \varepsilon_{\text{weight}}$, the flattened session satisfies `sessionMatchesPolicy` at the unique extracted weights $M$ (via `fold_chain` + `cmsRA_binding_at`).
   - **Layer 2 (`multiTurnSound_exact` & `multiTurnSound_spanAdaptive`):** Corollaries plugging in Milestone 1's `KVProve.sessionMatchesExact_eq_full` and Milestone 2's `KVProve.turnMatchesPolicy_exact_iff`.
4. **`Soundness/ZeroKnowledge.lean` (Pillar 3 — Weight, Activation & Past-KV Hiding, Reusing FlashProve's Cached ZK Stack):**
   - Directly reuses FlashProve's cached `.olean` ZK library on `kasper-thinkpad-2`: `Code/Facts.lean` (`Enc.Props.hides_table`), `Blocks/SumCheckBlock.lean` (`SC.Prover.masked_sc_on`), `Blocks/LookupSim.lean`, `Ior/Masked.lean` (`Honest.MM`), `VerifiableInference/Final/ZeroKnowledgeBeforeHashing.lean` (`HonestVerifierZeroKnowledge`, `WholeView`), and `VerifiableInference/Final/CompilerTheorems.lean`.
   - States multi-turn **Honest-Verifier Zero-Knowledge (`multiTurn_hvzk`)** and **Repeated-Opening KV Hiding (`kvBlock_hides_across_turns`)** under the enforced mask budget $r_{\text{KV}} \ge (N - 1) \cdot q$ (or LSM re-blinding) + `refusedHandsOutNoProof`, matching FlashProve's 3-pillar parity (`AtFullSide/Face/TheSixLines.lean`).

- **Acceptance criteria for 4a:** `kv-prove-soundness/` compiles cleanly on `kasper-thinkpad-2` (types checked), every hypothesis is non-vacuous and audited by Kasper, and local `kv-prove/` remains 100% Mathlib-free.
- **Pre-Flight Completed Findings (`~/zk-inference/kv-prove-soundness/` on `kasper-thinkpad-2`):**
  - `lake build Soundness.Bridges` succeeds with **0 errors** in **`3.48 s` incremental** (`0` Mathlib rebuilds, `FlashProve/.lake` untouched).
  - **Two major reuse discoveries:** (1) FlashProve already ships a prebuilt `OnBytes.E` ↔ Mathlib `Field` bridge (`OnBytes.Slice.ProgField`: `Cb.Gl.F`, `Cb.Gl.E`, `OnBytes.Slice.readE`, and all proved ring homomorphisms); (2) `KVProve.foldMerklePath` is syntactically identical to FlashProve's `Compile.climbF`.
  - All 6 FlashProve soundness modules (`Alg.SumCheck`, `Alg.Lookup`, `Cb.Gen.CodeListRSAt`, `Hash.MerklePure`/`Compile.MerkleList`, `Johnson.Desc.Plain.FoldChain`, `Johnson.TypedOracleCompiler.RecCompile.FrontRootAns`) import cleanly alongside `KVProve.*`, and all 11 bridge statements in `Soundness/Bridges.lean` type-check cleanly for audit.

#### 10B. Milestone 4b — Proof Implementation (Frozen Statements, Zero `sorry`)
- **Hard rule:** All theorem statements from Milestone 4a are **frozen** (no silent edits to any theorem signature).
- Discharge every `sorry` in `Bridges.lean`, `KVFoldSound.lean`, `MultiTurnSound.lean`, and `ZeroKnowledge.lean`.
- **Acceptance criteria for 4b:** `lake build` succeeds on `kasper-thinkpad-2` with **zero `sorry`**, and `#print axioms` on all 30 theorems depend **only** on `[propext, Classical.choice, Quot.sound]`.
- **Formal-Verification Catch (Vindicating the 4a → 4b Frozen-Statement Split):**
  - On the first Milestone 4b pass, **29 / 30** frozen 3-pillar theorems discharged cleanly with **0 `sorry`** in `1.17 s` (`Bridges`: 11/11, `KVFoldSound`: 7/7, `MultiTurnSound`: 7/8, `ZeroKnowledge`: 4/4).
  - The 1 remaining theorem (`singleTurnStepSound_of_primitives`) was **strictly false as stated** — Lean exposed a **real mod-`pGold` logit-wraparound forgery exploit in our Milestone 3b `KVProve/Verifier.lean`** (FlashProve itself is unaffected because its Second Chain range-checks all tensors): `verifyTurn` checked `spanMatchesProvedLogits` on `Int` logits while `headProof` only bound `matrixToE proof.logits` mod `goldilocksP = 2^64 - 2^32 + 1`, so adding `goldilocksP` to a fake token's logit bypassed verification.
  - **Resolution (Completed — 30 / 30, 0 `sorry`):** (1) Patched Milestone 3.2b (`verifyTurnM32`) with mandatory `(-pGold/2, pGold/2)` range checks on proved logits + `< pGold` LogUp bounds + **Attack 11 (mod-`pGold` logit wraparound forgery)** in `VerifyTest.lean`; (2) proved `intToE_injective_of_abs_lt`, added the audited preconditions (`ExtractedKVBlocksMatchesCache`, `TurnProofRangeBounded`, `TurnOpeningsAndLogUpSpec`, `TurnLayersAndNormSound`) to `singleTurnStepSound_of_primitives`, and discharged the final `sorry` (`grep -rn "sorry" Soundness/` = 0 matches; `lake build` = `13.33 s`; all 31 theorems depend only on `[propext, Classical.choice, Quot.sound]`).

#### 10C. Milestone 4c — End-to-End Byte-Level Wire-Format & `Rom.OComp` Compiled Verifier Soundness & ZK

##### Purpose
Milestone 4b proves 31 machine-checked 3-pillar theorems for our **structured Lean verifier**. Original FlashProve (`Johnson.SoundOfVerifyAt` / `ProgramGuard`) goes one layer deeper: proving end-to-end soundness and ZK directly over **raw serialized `ByteArray` proof streams** executed inside FlashProve's `Rom.OComp` Random Oracle Model monad. To keep each agent task crisp, bounded, and verifiable, Milestone 4c is split into **two sequential sub-milestones** (both required for end-to-end completion):

##### 10C-1. Milestone 4c-1 — Incremental KV Seam Byte-Level Codec & `Rom.OComp` Lifting (`Soundness/OnBytesKV.lean`)
- **Prerequisite sync:** Update `kv-prove-soundness` on `kasper-thinkpad-2` to import our unified `kv-prove-m3-2b` worktree (so `kv-prove-soundness` builds directly against our hardened 3-pillar ZK-RS `kv-prove-m3-2b` code while keeping all 31 Milestone 4b theorems 100% green!).
- **Canonical Binary Codecs (Reusing FlashProve's `OnBytes` / `Iop.Ser` Conventions):**
  - Define exact little-endian wire encoders & total parsers (`ByteArray × Nat → Option (α × Nat)`) for primitives (`U64`, `F`, `E`, `Digest` 32B, `Array α`, `MerklePath`, `MerkleMultiProof`) and our incremental KV seam (`KVBlockCommitment`, `SessionState`, `FoldedKVOpeningProof`, `ZKRSColOpening`, `ZKRSFoldedKVOpeningProof`).
  - Prove injective **`decode_encode_roundtrip`** (0 `sorry`, standard axioms only) for every codec — ensuring canonical, unambiguous byte parsing.
- **`Rom.OComp` Random Oracle Model Lifting:**
  - Lift `verifyFoldedKVOpening` + `SessionState` transcript chaining into FlashProve's `Rom.OComp` monad (`verifyFoldedKVOpeningROM : ByteArray → ... → Rom.OComp Bool`), making every BLAKE2b transcript absorption and Merkle hash an explicit ROM oracle query.
  - Prove **`verifyFoldedKVOpeningROM_eq_structured`** (exact equivalence to our structured verifier when the ROM oracle instantiates BLAKE2b) and **`kvFoldBytes_sound`** (composing `decode_encode_roundtrip` + Milestone 4b's `kvFold_sound` + `cmsRA_binding_at` over raw `ByteArray` inputs!).
- **Acceptance criteria for 4c-1:** `lake build Soundness.OnBytesKV` succeeds on `kasper-thinkpad-2` with **0 `sorry`**, **0 Mathlib rebuilds**, and `#print axioms` strictly `[propext, Classical.choice, Quot.sound]`.

##### 10C-2. Milestone 4c-2 — Full End-to-End `SuccinctTurnProof` Byte-Stream & `Rom.OComp` Verifier (`Soundness/OnBytesTurn.lean`)
- Extend the proven `OnBytesKV` codecs and `Rom.OComp` lifting across the entire Milestone 3.2b `TurnVerdict` / `SuccinctTurnProof` (`TraceCommitment`, `MaskedSumcheckProof`, `CommittedLogUpProof`, `HiddenMoERouterProof`, `SuccinctLayerTurnProof`).
- Define `verifyTurnM32Bytes : ByteArray → ... → Rom.OComp (Bool × SessionState)` and prove:
  - `decodeTurnVerdict_encodeTurnVerdict` (injective roundtrip, with `.refusedEmpty` encoding to `ByteArray.empty` — 0 bytes!),
  - `verifyTurnM32Bytes_eq_structured`,
  - **`multiTurnSoundBytes_exact`**, **`multiTurnSoundBytes_spanAdaptive`**, and **`refusedTurnBytes_empty`** (full end-to-end raw-byte `Rom.OComp` soundness & refusal discipline matching FlashProve's `Johnson.SoundOfVerifyAt` assurance level!).
- **Acceptance criteria for 4c-2:** `lake build` across all `Soundness.*` modules succeeds on `kasper-thinkpad-2` with **0 `sorry`** and standard axioms `[propext, Classical.choice, Quot.sound]` only.

---

#### 10C-3. Milestone 4.4 — Formal Asymptotic Optimality, Lower-Bound Gaps & Constant-vs-Asymptotic Classification (`KVProve/Asymptotics.lean`)

##### Purpose
Provide a rigorous, self-critical TCS analysis — **machine-checked in Lean 4** (zero Mathlib, zero `sorry`, standard axioms only) — separating every cost metric and optimization of our protocol into four exact buckets:
1. **Asymptotically Optimal (Exact Match to Lower Bound):**
   - `incrementalFullLayerTrace_eq_oneShot`: `incrementalFullLayerTrace s N c = oneShotFullLayerTrace s N c` ($\Theta(N c)$, matching the non-ZK lower bound) and `naiveFullLayerTrace_eq_scaled_incremental`: `2 * naiveFullLayerTrace s N c = (N + 1) * incrementalFullLayerTrace s N c` (exact $\Theta(N)$ asymptotic speedup over Naive!).
   - `incrementalAttnOps_eq_oneShot`: `incrementalAttnOps s N c = oneShotAttnOps s N c` ($\Theta(N^2 c^2) = \Theta(T^2)$) and `naiveAttnOps_ge_cubic_ratio`: $\Theta(N)$ asymptotic speedup over Naive's $\Theta(N^3 c^2)$!
2. **Genuine Asymptotic Optimizations Achieved:**
   - **LSM Binary KV Compaction:** `lsm_perTurn_roots_log_vs_linear` ($O(\log t)$ vs. $\Theta(t)$) and `lsm_total_roots_nlogn_vs_quadratic` (total active roots summed over $N$ turns $\le N(\lfloor \log_2 N \rfloor + 1)$ vs. uncompacted $\frac{N(N-1)}{2} = \Theta(N^2)$!).
   - **ZK-RS Trace PCS ($C_{\text{trace}}^{(t)}$):** `tracePCS_log_vs_linear_activations` ($O(q \log(Lcd))$ vs. $\Theta(Lcd)$).
3. **Honest Non-Optimal Gaps (Stated & Proved Explicitly):**
   - `weightOpenings_linear_vs_oneShot_const`: `countWeightOpenings N .everyTurn = N` ($\Theta(N)$ vs. One-Shot $\Theta(1)$), and `temporalBatch_constant_factor`: `countWeightOpenings N (.temporalBatch k) = ceilDiv N k` (a constant-factor $k\times$ improvement unless $k = \Theta(N)$, which sacrifices live gating).
   - `totalProofBytes_linear_in_N`: emitting a fresh live proof on every turn incurs $\Omega(N)$ total bytes across $N$ turns vs. One-Shot's $O(\log(Nc))$.
4. **Pure Constant-Factor Optimizations (Explicitly Labeled):**
   - Structured `OptimizationKind := asymptotic | constantFactor | openGap` catalog classifying `F`-native 8B leaves (3×), RLC MatMul fusion (7→4, 1.75×), Merkle multiproofs (1.5×–2×), buffered Fiat–Shamir (10×–50×), and shared KV prefix $C_{\text{KV}}^{(0)}$ alongside the asymptotic wins above.

##### Acceptance Criteria for Milestone 4.4
- `lake build` compiles cleanly (zero Mathlib, zero `sorry`, zero warnings) with `#print axioms` on every theorem in `KVProve/Asymptotics.lean` depending only on `[propext, Quot.sound]` (or `[propext, Classical.choice, Quot.sound]`).

---

#### 10D. Milestone 4.5 — Verified Optimization Sprint (Post-4c, Full-Chain Proofs)

##### Purpose & Golden Chain Rule
Once Milestones 3.3 and 4c have locked down our full 3-pillar (Soundness + Completeness + Zero-Knowledge) end-to-end baseline, Milestone 4.5 aggressively pursues the remaining high-ROI ZK-domain optimizations — starting with a **fresh ideation audit** on the locked 3-pillar ZK-RS + Roofline system to surface any new opportunities.

> [!IMPORTANT]
> **Full Golden Chain Rule (Mandatory for Every Optimization in Milestone 4.5):**
> Every optimization implemented in Milestone 4.5 must satisfy **all three** machine-checked bars:
> 1. **3-Pillar Security Preservation:** Zero regression in Soundness, Completeness, or Zero-Knowledge/Hiding in `kv-prove-soundness/` (0 `sorry`).
> 2. **Extrinsic Layer 1 Proof:** Proves directly on the executable prover code that `newProverCost ≤ newCostModel < oldCostModel = oldProverCost`.
> 3. **Layer 2 Roofline Cluster Proof:** Proves `evalRooflineSession newConfig hw < evalRooflineSession oldConfig hw` under our `1× H100` / `8× H100` cluster model, and adds a row to `kv-cost-report`'s Formal Ablation Table.

##### Ranked Execution Roadmap (From Milestone 4.5-0 Online-vs-Offline Optimality Audit, `m45_online_optimality_and_ideation.md`)
1. **M4.5-1 — Event-Driven Irreversible-Barrier Batching (`KVProve/BarrierBatch.lean`, DONE — PR #24 @ `037db3a6`):** *Online-Asymptotic Win* ($\Theta(m)$ weight openings for $m \ll N$ irreversible barriers vs. $\Theta(N)$ every-turn); 11 Full Golden Chain theorems (`0 sorry`, `4.90 s` build) proving `barrierSettlement_complete`, `exec_barrierSession_openings_eq_barriers`, and `roofline_barrierBatch_strict_lt_everyTurn` (**8.58× / 8.65×** on `400B 1×H100`, **3.22× / 3.34×** on `400B 8×H100`).
2. **M4.5-2 — Explicit LSM Re-Blinding on Binary Merges (`KVProve/LSMReblind.lean`, DONE — PR #25 @ `05c47859`):** *Online-Asymptotic Win* ($O(1)$ KV mask ratio `q / D₀` for unbounded $N \to \infty$, $O(N \log N \cdot q)$ vs. static $\Theta(N^2 q)$); `10.21 s` build, `0 sorry`, proving `lsmReblindMerge_complete`, `reblindedLSM_never_exhausts_mask_budget`, `reblindedLSM_mask_ratio_const`, and `reblindedLSM_beats_static_mask_asymptotic` (`runLSMReblindSelfTests = true`).
3. **M4.5-3 — Cross-Layer Batched Sumchecks & NVLink Sync-Barrier Reduction (`KVProve/CrossLayerBatch.lean`, DONE — PR #26 @ `84e90ec6`):** *Online-Asymptotic Win in Depth $L$* ($L\times$ fewer rounds & NVLink sync barriers: `9,600 → 200` on Maverick 400B `8×H100`, `-26.0%` sumcheck time, `-90.3%` total comm, **`1.55 s → 1.41 s` (-9.1%)** at `B=24`); `5.60 s` build, 7 Full Golden Chain theorems (`0 sorry`), `runCrossLayerSelfTests = true`.
4. **M4.5-4 — Shared System-Prompt / Forked KV Prefix ($C_{\text{KV}}^{(0)}$) (`KVProve/SharedPrefix.lean`, DONE — PR #27 @ `962be3fe`):** $\Theta(S \cdot T_0) \to \Theta(T_0)$ across $S$ sessions (**2.58×** on `8B`, **2.49×** on `70B`, **2.42×** on `400B 8×H100 B=24` at $S=100, T_0=2{,}048$), `2.79 s` build, 11 Full Golden Chain theorems (`0 sorry`), `runSharedPrefixSelfTests = true`.
- *(Explicitly rejected Pareto trap:)* Closing $O(\log t) \to O(1)$ LSM roots via eager single-tree compaction regresses prover KV work $O(N \log N) \to \Theta(N^2)$ for negligible gain (`0.64–1.59 MB` at Turn 65). *(Deferred hygiene:)* Buffered Fiat–Shamir (`<0.1%` GPU impact).

---

#### 10E. Milestone 4.6 — End-to-End Flagship Optimization PR: Cross-Layer Batched Masked Sumchecks & Batched Trace PCS Openings — DONE (PR #28 Merged)

##### Purpose
Closed the **entire** Golden Chain end-to-end in one flagship PR (**PR #28**, **81 new machine-checked theorems**, 0 `sorry`, strictly standard axioms) for a general, **strict every-turn** optimization:
- **Row 5 (`400B 8×H100 B=24`):** `1.46 s → 1.29 s` (**1.05×** vs. One-Shot, **5.22×** vs. Naive), proof `16.65 → 13.02 MB`, NVLink barriers `9,600 → 200` (**48×**).
- **Row 1 (`8B`) & Row 2 (`70B`):** `5.45 → 5.23 s` (**1.05×** vs. One-Shot) and `28.62 → 27.54 s` (**1.11×** vs. One-Shot).
- **3-Pillar + `OnBytes` Security:** `Soundness/CrossLayerSound.lean` (64 theorems, 6.6 s ThinkPad build).

---

#### 10F. Milestones 4.7a & 4.7b — Parallel End-to-End Flagship Golden Chain PRs (Orthogonal & Composable)

1. **Milestone 4.7a (`kv-prove-m4-7a`) — End-to-End Explicit LSM Re-Blinding for Unbounded-Horizon Streaming ($N \to \infty$):**
   - **Live `kv-prove/`:** Wires explicit binary-merge re-blinding (fresh uniform RS mask + blinded `LinkVMasked` merge consistency) directly into `KVCommit.lean` / `Prover.lean` / `Verifier.lean` (`proveTurnM47a` / `verifyTurnM47a` on top of M4.6) + `ProverConfig.m47aReblindedLSM` + `CostReport` **Section 11 Long-Horizon Scaling ($N = 10, 65, 256, 512$)** + `M47aCostProofs.lean` + `Asymptotics.lean` ($\Theta(N^2 q/k) \to O(N q \log N)$ & $O(1)$ constant mask ratio) + **Attack 13a** (stale-mask / forged LSM merge).
   - **Formal Security (`kv-prove-soundness/Soundness/LSMReblindSound.lean`):** 3-pillar Soundness (`LinkVMasked` merge binding), Completeness, unbounded-$N$ Zero-Knowledge (`kvBlock_hides_across_turns` with zero $N_{\max}$ cap), and `OnBytes` `Rom.OComp` equivalence.
2. **Milestone 4.7b (`kv-prove-m4-7b`) — End-to-End Virtualized Residual Additions & `(K, V)` Trace Deduplication in $C_{\text{trace}}^{(t)}$:**
   - **Live `kv-prove/`:** Eliminates redundant RS encoding and Merkle hashing of linear residual additions (`attnRes = x + attnOut`, `layerOut = attnRes + ffnOut`, evaluated virtually inside Sumcheck as `MLE(a+b)(r) = MLE(a)(r) + MLE(b)(r)`) and deduplicates `(K, V)` (reading `K, V` directly from $C_{\text{KV}}^{(t)}$ instead of committing them twice in $C_{\text{trace}}^{(t)}$) — wired directly into `TraceCommit.lean` / `SuccinctLayer.lean` / `Prover.lean` / `Verifier.lean` (`proveTurnM47b` / `verifyTurnM47b` on top of M4.6) + `ProverConfig.m47bVirtualTrace` + `CostReport` **Step 7** & updated **Section 10 5-Regime Scoreboard** + `M47bCostProofs.lean` + `Asymptotics.lean` + **Attack 13b** (forged virtual residual sum / cross-commitment `(K, V)` substitution).
   - **Formal Security (`kv-prove-soundness/Soundness/VirtualTraceSound.lean`):** 3-pillar Soundness (MLE linearity binding for virtual residuals + cross-commitment `(K, V)` binding to $C_{\text{KV}}^{(t)}$), Completeness, Zero-Knowledge (strictly fewer committed trace elements, zero extra queries), and `OnBytes` `Rom.OComp` equivalence.

---

#### 10G. Post-Optimization Finishing Sequence — Harsh Self-Review & Real Academic LaTeX Paper (Upgraded Milestone 5)

---

#### 10H. Milestone 5.5 — End-to-End Agentic Verifiable Inference Benchmark Harness (Reusable Across Paper #1 & Paper #2)

##### Why This Milestone Is Genuinely Needed (Not Already Done)
Right now, our Lean 4 prover/verifier (`kv-prove/`) and 450-theorem formal security layer (`kv-prove-soundness/`) run on synthetic token ID arrays (`tinyGQASettings`), and our CUDA kernels run as isolated microbenchmarks. We do **not** yet have a **full end-to-end software harness** exercising the realistic agent loop from raw text to gated tool execution — which is essential to surface real-world seams (tokenizer boundaries, signed `InputReceipt` chaining, `<tool_call>` `SpanPolicy` tagging, refusal/rollback handling) and locks in a **single reusable benchmark harness** for both Paper #1 (Milestone 6 GPU silicon validation) and Paper #2 (real `vLLM` + `KV-Prove` Green Contexts).

##### Exact 6-Stage End-to-End Pipeline
1. **Real Prompt & Tokenizer Layer:** Takes real multi-turn agent tasks (e.g., math/calculator, file/code search, structured JSON API tool calls) and tokenizes with a real tokenizer (Llama-3.1 BPE or deterministic test tokenizer), explicitly handling BPE boundary alignment around `<tool_call>...</tool_call>` spans.
2. **Pluggable Inference + Prover Backend Interface (`Backend`):**
   - `LeanToyBackend` (runs today on CPU via compiled `kv-prove-cli` with real M4.7a/b proofs & 13/13 tamper checks),
   - `FlashProveCUDABackend` (plugs directly into `cp_prove` on `sm_89` / `sm_90a` for Paper #1 Milestone 6),
   - `VLLMGreenCtxBackend` (plugs directly into real `vLLM` + `KV-Prove` via `torch.cuda.ExternalStream` for Paper #2).
3. **SpanPolicy Tagger (`exact` vs. `clippedGap`):** Automatically parses generated output tokens, tagging prose spans as `.clippedGap` and `<tool_call>` action spans as strict `.exact` (`cap = 0`), verifying zero BPE split-token escape hatches.
4. **Pre-Action Cryptographic Verifier Gate & Rollback:** Runs the live verifier (`verifyTurnM47a` / `verifyTurnM47b` / `OnBytes`) **before** any tool executes. If verification fails or budget is exhausted (`refusedEmpty`), **blocks tool execution** and rolls back `SessionState` cleanly.
5. **Real Sandboxed Tool Executor & Signed `InputReceipt` Chain:** Executes deterministic real tools (calculator, key-value store, sandboxed read/query), computes `args_hash = BLAKE2b(tool_args)` and `result_hash = BLAKE2b(result_bytes)`, signs `InputReceipt = MAC/Sig(turn_id, args_hash, result_hash)` and feeds the receipt + tokenized tool output into Turn $t+1$'s `externalInput` (verifying receipt-to-previous-tool-call binding!).
6. **Accumulated Session Proof Archive & Telemetry Emitter:** Saves the full multi-turn proof bundle (`session_bundle.json` / binary stream) and emits exact per-turn telemetry (`input_toks`, `output_toks`, `decode_ms`, `tok_per_s`, `prove_ms`, `verify_ms`, `post_answer_wait_ms`, `tool_ms`, `proof_bytes`) directly matching our Paper #1 & Paper #2 KPIs.

##### Acceptance Criteria
- Runs a full 5–10 turn realistic tool-calling agent session end-to-end on CPU (`LeanToyBackend`) with real text, real tool calls, real signed `InputReceipt`s, SpanPolicy gating, and an adversarial end-to-end test confirming a tampered tool argument or forged receipt **physically blocks tool execution**.
- Clean backend adapter ready to drop `cp_prove` (Milestone 6) and `vLLM + GreenCtx` (Project 2) straight in with zero harness changes.

---

1. **Step 1 — Complete Flagship Golden Chain Wins (`M4.7a`, `M4.7b`) + Sensitivity Sweep:**
   - Merge both parallel flagship PRs (`M4.7a` + `M4.7b`) with full 3-pillar & `OnBytes` proofs on ThinkPad, verify the stacked `M4.6 + M4.7a + M4.7b` Living Benchmark Scoreboard, and add a reviewer-proof Sensitivity Sweep (`c ∈ {16, 32, 64, 128, 256}`, `N ∈ {1, 5, 10, 50, 100, 256}`) to `CostReport.lean`.
2. **Step 2 — Brutally Harsh Reviewer Self-Audit:**
   - Conduct an adversarial, top-venue (CCS / S&P / CRYPTO / OSDI) self-review across all Lean proofs, executable code, Layer 2 Roofline assumptions, and experimental claims — surfacing and fixing every overlooked gap, unproven seam, or unfair comparison *before* writing the paper.
3. **Step 3 — Publication-Grade LaTeX Paper (`paper/` → compiled `.pdf`):**
   - Replace internal milestone-report framing with a real academic paper written in **LaTeX** and compiled to PDF (`pdflatex` / `latexmk`):
     - **Main Paper (zero internal milestone/PR jargon):** *Abstract → 1. Introduction & Contributions → 2. Background & Threat Model → 3. Protocol Design (Incremental KV Commitments, Span-Adaptive Policies, ZK-RS Trace PCS, Optimizations) → 4. Formal Verification in Lean 4 (3-Pillar Soundness, Completeness, Zero-Knowledge & Raw-Byte `Rom.OComp`) → 5. Asymptotic Optimality & Calibrated Roofline Evaluation → 6. Agent Latency & Token Economics → 7. Related Work → 8. Limitations & Conclusion*.
     - **Structured Appendices:** Systematically distill each novel technical innovation across our PRs (exact theorem statements, proof sketches, Lean module cross-references, full ablation & sensitivity tables, and `Inference Proofs`-style Claim Card).

---

## 11. Milestone 6 — Real H100 CUDA Incremental Prover Prototype & Empirical Roofline Validation (\$100 GPU Budget)

### 11.1 Purpose & Reuse Strategy
Anthropic's FlashProve repo ships the full open-source CUDA prover in `prover/` (`prover/prover/cp_prove.cu`, `prover/hash_commitment/hf_commit.cu`, `hf_keeper.cu`, `prover/tests/attention_sumchecks_test.cu`, `blocks/frame/cp_frame.cpp`). Rather than writing new low-level CUDA math kernels from scratch, Milestone 6 reuses **100% of FlashProve's existing Goldilocks, RS-encoding, BLAKE2b Merkle, Sumcheck, and LogUp CUDA kernels** — modifying only the host/orchestration layer to feed committed past KV blocks from Turn $t - 1$ into Turn $t$'s attention-sumcheck and folded-opening passes.

### 11.2 Zero-Waste 3-Phase Execution Plan (\$100 Budget)
1. **Phase 6a — Offline Design on Local CPU (\$0):**
   - Audit `prover/prover/cp_prove.cu`, `prover/hash_commitment/hf_commit.cu`, and `blocks/frame/cp_frame.cpp` locally to design the exact minimal host/orchestration diff before renting any GPU time.
2. **Phase 6b — Bring-Up & Debugging on Budget GPU (~\$15–\$25 on 1× 4090 / L40S):**
   - Compile `cp_prove.cu`, verify FlashProve's existing CUDA tests (`base_kernels_test.cu`, `attention_sumchecks_test.cu`), and debug the incremental KV-cache diff on Llama-3.1 8B (5 GB VRAM, fits comfortably on a 24 GB GPU).
3. **Phase 6c — Real H100 Head-to-Head Benchmarks (~\$35–\$50 on 1× H100 80GB + ~\$25–\$40 reserve / optional 1 hr 8× H100):**
   - Run head-to-head **Naive Repeated FlashProve vs. Incremental KV-Cache** multi-turn benchmarks (`N = 1, 2, 5, 10, 20`, `c = 128`) on **Llama-3.1 8B** and **Llama-3.1 70B** (plus optional 1-hour validation on Maverick 400B `8× H100`).
   - Compare real measured H100 wall-clock seconds, proof bytes, and VRAM/PCIe timings directly against our Layer 2 Roofline `CostModel.lean` predictions, folding the empirical table into Milestone 5's Technical Report and Claim Card.

### 11.3 Milestone 6-Diff — CUDA ↔ Lean Bit-for-Bit Differential Testing
Before trusting any GPU timing or incremental CUDA prover run, we run an automated **differential test harness** on small synthetic models (`prover/build/make_model`) comparing:
1. The CUDA prover's `IntegerModel.Model` intermediate clamped 12-bit `(K, V)` tensors, logits, and argmax choices **bit-for-bit** against our Lean 4 `runTurns` reference model (`kv-prove/`), AND
2. Raw binary proof bytes emitted by the CUDA prover directly against our formally verified Lean 4 `OnBytes` verifier (`kv-prove-soundness/`, 450 theorems in `Rom.OComp`) — guaranteeing 100% cryptographic soundness without having to formally verify CUDA kernels.

### 11.4 Acceptance Criteria for Milestone 6
- Incremental `cp_prove.cu` passes FlashProve's verifier on real multi-turn Llama-3.1 8B (and 70B) sessions.
- Empirical H100 speedup curve (`N = 1..20`) is recorded alongside our Layer 2 Roofline `CostModel.lean` predictions (quantifying exact prediction error on real silicon).

---

## 12. Milestone 7 — End-to-End Agent Latency, Tool-Call Overlap & Falling-Token-Cost Economics

### 12.1 Purpose
Put our protocol's proving latency and compute cost in **real-world end-to-end agent perspective** (using Milestone 6's empirical H100 measurements + Layer 2 Roofline projections + public data), answering the two questions an actual deployer cares about:
1. *"How much wall-clock time and \$/M-token cost does incremental verifiable inference actually add to a real multi-turn agent run today?"*
2. *"Given falling token prices and smaller models reaching today's frontier capability, when does real-time verifiable frontier-quality inference become economically practical?"*

### 12.2 Concrete Deliverables
1. **Real Tool-Call Latency & Pipelining Analysis:**
   - Survey public empirical tool-call latency distributions from real agent benchmarks (e.g., coding agents compiling/running tests, SWE-bench trajectories, database/web-tool agents) where tool calls take 0.5 s–30+ s rather than 0 s.
   - Distinguish **synchronous gating on irreversible tool calls** (proving must finish before the action executes) from **pipelined overlap on read-only / non-destructive tool calls** (where Turn $t$'s proving runs concurrently with tool execution, hiding up to ~100% of proving latency on 8B/70B and `8× H100` 400B).
   - Compute true **end-to-end agent run wall-clock overhead** (%) rather than isolated per-turn proving seconds.
2. **\$/M-Token Cost Model (Proving vs. Raw Inference):**
   - Combine public H100 rental rates and open API token prices with our empirical/Roofline `B = 1` (low-latency) and `B = 24` (batched) timings to report exact **\$/M-token proving cost** and **proving-to-inference cost multiplier** across 8B, 70B, and 400B.
3. **Falling-Token-Cost & Smaller-Model Feasibility Trajectory:**
   - Use public capability-per-FLOP and inference-price deflation data (e.g., Epoch AI / open LLM pricing history) to model how model shrinkage (e.g., an 8B–70B model reaching today's 400B frontier) compounds multiplicatively with our 4×–8× incremental KV speedup.
   - Produce transparent sensitivity-bounded projections for when verifiable incremental inference at *today's* frontier capability crosses practical thresholds (e.g., `< 1 s/turn` added latency and `< 2×` raw inference cost).
