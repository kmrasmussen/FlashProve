# Research Feasibility & Prior-Art Report: Incremental Per-Turn Verifiable LLM Agent Execution via Committed KV-Cache

**Prepared for:** Kasper (ETH Zurich MSc CS — TCS + ML; 3-month solo project, CPU-only NixOS `aarch64`, 16 cores, 30 GB RAM, ~29 GB free disk)  
**Target Research Question:** Incremental per-turn verifiable LLM agent execution **built upon FlashProve's foundation** (hash-based PCS + multilinear sumcheck + segment-folding stack), using a cryptographically committed KV cache with pre-tool-call gating — borrowing only the tool-binding / interleaved-masking ideas from `zkAgent` (not its KZG/SHOUT stack).  
**Verdict:** **Conditional Go** (strong, genuinely open research gap; high feasibility *if* scoped to a FlashProve-style CPU tiny-Transformer prototype + calibrated cost model + crisp threat model, avoiding CUDA/recursion scope creep).

---

## 1. Prior Art & Overlap Check (2024–2026)

### What Has Already Been Done

| System / Paper | Venue / Year | What It Actually Does | Incremental / KV-Cache? | Pre-Tool-Call Gating? |
|---|---|---|---|---|
| **zkLLM** (Sun et al.) | ACM CCS 2024 | Proves a single forward pass of up to 13B LLMs using `tlookup` (tensor lookups) + `zkAttn` (attention proof). <15 min on GPU, <200 KB proof. | **No** — single forward pass, no multi-turn state. | **No** |
| **zkGPT** | USENIX Security 2025 | Non-interactive ZK proof for GPT-2 via constraint fusion + circuit squeeze (<25 s on GPT-2). | **No** — single-pass inference. | **No** |
| **DeepProve** (Lagrange Labs) | 2025–2026 | End-to-end ZKML for full Transformers (GPT-2, Llama, Gemma) using Sumcheck + LogUp GKR. | **No** — single inference pass; no committed KV state across agent turns. | **No** |
| **SASH zk-inference prover** (Berrang, Singapore AI Safety Hub) | Sept 2026 | Proves greedy decode of quantized Llama-3.1 8B (4K–16K context) via Circle STARK (Stwo / M31) + LogUp + Freivalds. ~1 h / \$3–5 per 4K+512 request on H100 (95% trace building). | **No** — explicitly lists **multi-turn** as one of 8 unresolved gaps in `statement-gap.md`. | **No** |
| **FlashProve** (Anthropic + EPFL/StarkWare/MIT) | Nov 2026 | Proves Llama 4 Maverick (~400B MoE, 1,024-token context) on 1 H100 at ~110 tok/s (batch 24) using hash-based PCS (RS + Merkle), Sumcheck, lookups, segment folding, and Lean-verified soundness. | **No** — fixed 1,024-token window; proves a full sequence in one pass, no cross-turn KV state. | **No** |
| **zkAgent** (Wang et al., ePrint 2026/199; `Noi1r/zkAgent-artifacts`) | ACM CCS 2026 | End-to-end verifiable LLM agent execution via **one-shot complete transcript proofs**, combining LLM proving with tool-call provenance (Coral / zkTLS / SP1). | **No** — proves the entire multi-turn transcript *post-hoc* in one shot. | **No** — post-hoc audit only; cannot stop a harmful tool call on Turn $t$. |
| **Tool Receipts, Not Zero-Knowledge Proofs** (Basu, arXiv:2603.10060, *NabaOS*) | 2026 | HMAC-signed runtime tool receipts cross-checked against LLM claims in ~15 ms to detect **agent hallucinations** (fabricated tool calls, misstated counts). | N/A (not a model-inference proof). | **Runtime hallucination check only** — assumes an honest model provider. |
| **Disaggregated KV-Cache Attestation** (*VeriAttn*, `kvcache_attest`) | 2026 | Protects KV caches transferred between prefill and decode nodes using **TEEs (hardware attestation)** and hashing. | Yes (hardware-attested KV transfer). | **No ZK / trustless proof** — relies on hardware vendor trust (TEEs). |

### What Is Genuinely Open
1. **No published ZK system implements or analyzes an incremental, cryptographically committed KV cache across multi-turn LLM agent loops.** Direct matches for verifiable/committed KV-cache ZK proofs on IACR ePrint are essentially nonexistent.
2. **Pre-tool-call cryptographic gating** (stopping a malicious or substituted model *before* an irreversible side-effect on Turn $t$, rather than auditing a full transcript post-hoc like `zkAgent`) is an open systems-and-cryptography design space.
3. **Multi-turn weight-hiding wear-out** and **multi-turn `WITHIN LIMITS` tool-call hijacking** (detailed below) have not been analyzed anywhere.

---

## 2. Technical Blockers vs. Non-Blockers (Brutally Honest)

### A. KV-Cache Commitment Math & Crossover Point

Take **Llama-3.1 8B (GQA)**: $L = 32$ layers, $d_{\text{model}} = 4096$, $n_q = 32$, $n_{\text{kv}} = 8$, $d_h = 128$, $d_{\text{ff}} = 14336$ (SwiGLU).

* **KV-cache size per token (all 32 layers):**
  $$2 \cdot L \cdot n_{\text{kv}} \cdot d_h = 2 \cdot 32 \cdot 8 \cdot 128 = 65{,}536 \text{ field elements/token}$$
  (512 KB/token in a 64-bit Goldilocks field; 256 KB/token in 31-bit M31. For **Llama 4 Maverick 400B** with $L=48, n_{\text{kv}}=8, d_h=128$, it is $98{,}304$ elements/token.)
* **Full-layer activation trace per token (excluding $O(N)$ attention):**
  Per layer: RMSNorms ($\sim 16\text{K}$), Q/K/V/O projections + residuals ($\sim 14\text{K}$), SwiGLU FFN (`gate`, `up`, `silu(gate)`, `gate*up`, `down` $\approx 61\text{K}$) $\approx 91\text{K}$ base values/layer $\times 32 \approx \mathbf{2.9\text{M}}$ **field elements/token** — and **6M–10M elements/token** once lookup/range-check auxiliary columns are included.
* **The Ratio:** The KV cache is only **~2% of the base forward-pass trace** (~45× smaller than re-proving a prefix token through the full model, and it skips **100%** of the prefix's weight matrix multiplications, RMSNorms, and SwiGLU lookups!).

**Asymptotic scaling across $T$ turns ($\Delta$ tokens per turn, total context $N = T\Delta$):**

| Approach | Full-Layer (FFN + Projections) Work | Attention Work | Pre-Tool-Call Gating? |
|---|---|---|---|
| **One-shot (`zkAgent`)** | $O(T\Delta)$ | $O(T^2 \Delta^2)$ | **No** (post-hoc only) |
| **Naive per-turn re-proving** | $O(T^2 \Delta)$ | $O(T^3 \Delta^2)$ | Yes |
| **Incremental KV-cache (yours)** | **$O(T\Delta)$** | **$O(T^2 \Delta^2)$** | **Yes** |

**The Crossover Point — and the Hidden Trap (`batch = 1` Weight Opening):**
* **In a trace-bound regime** (e.g., 8B–70B models, or batched multi-agent serving): Opening a committed KV block costs ~2–5% of re-proving those tokens through the full Transformer. The crossover over naive re-proving happens **immediately on Turn 2** (for equal turn lengths $\Delta$, Turn 2 costs $\sim 1.05\Delta$ vs. $2\Delta$ naive).
* **THE BLOCKER / TRAP — The Weight-Opening Floor:** In FlashProve (`guide/performance.md`), proving a single 1,024-token request on Llama 4 Maverick (400B) at `batch = 1` takes **58.8 s** (17.4 tok/s), whereas `batch = 24` drops amortized cost to **9.2 s/request** (111.2 tok/s, 221–226 s wall-clock). Why? Because opening/folding the 400B weight table is a huge **fixed per-turn cost** $C_{\text{weight\_open}}$.
  * **Honest implication:** Even with a committed KV cache, Turn $t$ still executes the model on $\Delta$ new tokens, so it **still pays $C_{\text{weight\_open}}$ on every turn**. For a 400B model at `batch = 1`, KV caching will *not* magically make Turn $t$ take 1 second. You only get the full win when (a) trace/attention work exceeds weight opening (longer contexts $N \ge 2\text{K}$–$8\text{K}$, or 8B–70B models), OR (b) multiple concurrent agents' turns are batched into one FlashProve batch. **Your cost model MUST show this explicitly** — it is a feature of an honest paper, not a flaw to hide.

---

### B. State Commitment Across Turns & Generalizing FlashProve's `[r, e)` Range — **NON-BLOCKER (Natural Fit for FlashProve!)**

* **Wrong way (fatal trap):** Putting a Merkle tree over KV entries and verifying Merkle paths *inside* an arithmetic circuit (R1CS/PLONK). Opening $2000 \times 65\text{K} = 131\text{M}$ entries via in-circuit hashing would blow up the prover by orders of magnitude.
* **Right way (Building Directly on FlashProve's Hash-Based / Sumcheck / Segment-Folding Stack):**
  1. **Native `[r, e)` Per-Turn Generalization (No Arbitrary Interleaved Masks Needed!):** In FlashProve (`docs/protocol.md` §2), a single request specifies a contiguous checked range `[r, e)` — positions `0..r-1` are the *unchecked* public prompt, and positions `r..e-1` are the *checked* generated tokens. Whereas one-shot `zkAgent` must introduce interleaved checked/unchecked masking across an entire multi-turn transcript (to skip tool outputs in the middle), **incremental per-turn FlashProve naturally reduces every Turn $t$ back to a single contiguous `[unchecked tool output] + [checked model output]` chunk!** The tool output tokens play the exact role of FlashProve's unchecked prompt prefix (bound by a signed tool receipt / zkTLS hash in the Fiat-Shamir input), and the assistant's new tokens + tool call are the checked `[r, e)` suffix.
  2. **Append-Only KV Block Commitments via Segment Folding:** At Turn $k$, FlashProve's segment prover *already* computes $(K^{(k)}, V^{(k)})$ for the $\Delta_k$ new tokens. Instead of discarding them after folding the segment trace, the prover commits to this block as a multilinear polynomial commitment $C_{\text{KV}}^{(k)}$ (RS-encoded rows + salted Merkle root — the exact same primitive FlashProve already uses for segments and weight tables).
  3. **Sumcheck-Native Cross-Turn Attention:** At Turn $t$, attention computes $Q^{(t)} \cdot [K^{(1)} \| \dots \| K^{(t)}]^T$ and $\text{Attn}^{(t)} \cdot [V^{(1)} \| \dots \| V^{(t)}]$. **Crucial insight:** Sumcheck reduces the entire $Q^{(t)} K_{\text{past}}^T$ matmul to **a single random multilinear evaluation claim** $\tilde{K}_{\text{past}}(r) = y$. You do **NOT** prove Merkle paths inside a circuit; you simply open the prior block commitments $C_{\text{KV}}^{(1)}, \dots, C_{\text{KV}}^{(t-1)}$ at the random point $r'$ (or fold them into a running commitment) using FlashProve's native linear fold + ~100 Merkle column openings!
  4. **Attention still touches past KV:** Yes, attention over all prior KV entries costs $O(\Delta_t \cdot N_t)$ on Turn $t$, which sums to $O(N^2)$ across all $T$ turns — matching one-shot proving's exact asymptotic attention cost (and beating naive re-proving's $O(T^3 \Delta^2)$).
* **Subtle Cryptographic Catch (Weight Hiding / Query Budget):**
  * As FlashProve's `docs/protocol.md` (§4, §6.3) shows, opening columns of a committed table leaks evaluations of its encoded rows unless the rows are blinded with enough random elements.
  * Because KV states depend on secret weights $W_K, W_V$, if block $C_{\text{KV}}^{(k)}$ is opened on every subsequent turn $k+1, \dots, T$, its blinding budget must cover $T_{\max} \cdot q_{\text{col}}$ column openings (e.g., $50 \times 100 = 5{,}000$ random elements per row). That is cheap, easy to bound, and a **genuinely novel protocol detail** to highlight!

---

### C. Float-vs-Integer (`WITHIN LIMITS`) Drift Across Turns — **SUBTLE SECURITY TRAP!**

* **Good news on KV state determinism:** In FlashProve, the proof is *always* about an exact **integer model**. Since the token sequence from Turns $1 \dots t-1$ is fixed and public, the integer KV cache $C_{\text{KV}}^{(t-1)}$ has **zero mathematical drift** relative to the integer model.
* **Bad news on float serving + `WITHIN LIMITS` (CRITICAL FINDING):**
  * FlashProve's `guide/performance.md` reports that the integer model's top token differs from 16-bit floating point at **6.81% of positions** (0 of 96 honest float replies pass exact match).
  * To allow float serving, FlashProve uses the `WITHIN LIMITS` (clipped-gap) policy: up to `cap` tokens may exceed the cost clip `C`, and `docs/protocol.md` (§2) explicitly warns: *"As many tokens as the second bound allows may cost more than `C`, and these can be any tokens, at any positions."*
  * **The Tool-Call Hijacking Trap:** In a pre-tool-call gate, if `cap >= 1`, a malicious provider can pass `WITHIN LIMITS` while **arbitrarily forging 1 to `cap` critical tokens inside a tool call** (e.g., changing `amount: 10` to `amount: 10000`, flipping `confirm: false` to `true`, or altering a shell command)!
  * **Design conclusion:** For pre-tool-call gating, you either (1) serve from the **exact integer model** (`cap = 0`, exact match — FlashProve's vLLM plugin already showed this works, at 0.58–1.46 s/tok), OR (2) enforce **span-specific strictness** (`cap = 0`, tight gap on tool-call JSON tokens, looser on natural-language reasoning). Analyzing this vulnerability is a high-impact contribution that directly connects to your existing FlashProve notes.

---

### D. Latency Reality Check & Threat Models

In pre-tool-call gating, a single agent waits for Turn $t$'s proof + verification before its tool executes. Realistic latency on 1 H100 (with an optimized FlashProve-style prover):
* **8B–70B model:** ~10–25 s proving + ~2–5 s CPU verification = **~15–30 s per gated turn**.
* **400B model (Maverick, `batch = 1`):** ~59 s proving + ~21 s CPU verification = **~80 s per gated turn** (dropping to ~10–20 s amortized only if batching concurrent agents).

| Regime | 10–60 s Gate Viable? | Why / Better Alternative |
|---|---|---|
| Interactive IDE / chat agent (30 grep/bash calls in 2 min) | **Dealbreaker** | Kills UX. Use **Tool Receipts (arXiv:2603.10060, ~15 ms)** for hallucination detection. |
| High-frequency trading / real-time robotics | **Dealbreaker** | Latency budget is milliseconds. |
| **Irreversible financial / DeFi / treasury actions** | **Yes** | Block finality / wire settlement already takes 12 s – minutes; preventing one hijacked transfer is worth 30 s. |
| **High-stakes governance / compliance / cross-border oversight** (e.g., US–China / institutional API gates, biolab/infra actions) | **Yes** | Threat model is a **malicious model provider** swapping models or covertly steering a tool call; neither Tool Receipts nor TEEs suffice. |
| **Privileged DevOps / prod deploys / IAM escalation** | **Yes** | CI/CD already takes minutes. |
| **Selective Gating (Hybrid)** | **Best practical pattern** | Gate *only* side-effecting tool calls; commit KV blocks lazily/asynchronously across read-only turns. |

---

## 3. Tailored Learning Map for Kasper

You already have a solid foundation in relations/soundness, simulators, Schwartz–Zippel, prime/extension fields, Freivalds, quotient polynomials + OOD checks, and a decent handle on Merkle trees and GKR.

### The Exact 4 Techniques to Master
1. **Multilinear Sumcheck for MatMul & Attention** (*Thaler, Proofs, Arguments, and Zero-Knowledge*, Ch. 4): Specifically how proving $C = Q \cdot K^T$ reduces to a single multilinear evaluation claim $\tilde{K}(r_1, r_2) = y$. This is the *entire mathematical glue* that lets Turn $t$ read Turn $t-1$'s committed KV cache without in-circuit Merkle paths.
2. **Hash-Based Multilinear PCS (Ligero / Brakedown / FlashProve code-switching & folding):** How rows are RS-encoded, salted, and Merkle-committed; how random folding proves proximity + linear evaluation claims; and how row-blinding query budgets work when a KV block is opened across $T$ turns.
3. **LogUp Lookups + Approximate Range Checks (`smallness`):** How non-linearities (Softmax $\exp$, RMSNorm, SwiGLU) and integer no-overflow bounds work modulo a prime without bit-decomposition blowup.
4. **Commitment Chaining via Fiat-Shamir Transcripts:** How to bind `(C_KV^(t-1), tool_receipt_hash, new_tokens) -> (C_KV^(t), tool_call)` using standard Fiat-Shamir hash chains and signed receipts (Ed25519 / zkTLS interface).

### What You Can Explicitly SKIP
* **Elliptic-curve pairings, KZG, Groth16, PLONKish custom gates:** Wrong proof family for LLMs (hash-based + sumcheck dominates).
* **Full Recursive SNARKs / IVC / Folding (Nova, HyperNova, ProtoStar):** **Skip for this project!** Because the verifier checks Turn $t$ *live* before executing the tool call, you do **not** need recursion to compress $T$ proofs into one constant-size proof. Direct commitment chaining ($C_{\text{KV}}^{(t-1)} \to C_{\text{KV}}^{(t)}$) is vastly simpler, faster, and avoids recursion overhead. (Mention recursive compression as future work for post-hoc archival.)
* **Full Lean 4 soundness formalization:** Too heavy for a 3-month solo project on a machine with ~29 GB free disk (Lean build alone takes ~4 h / ~30 GB).
* **CUDA kernel programming:** You have no GPU; calibrate your large-model cost model from FlashProve's `figures.tsv` and SASH's `constants.json`.

---

## 4. Concrete Engineering Blueprint (3-Month Solo Scope, CPU-Friendly)

### Codebase Choice: Standalone FlashProve-Style Rust Prototype + Python Cost Model (Recommended)
* **Do NOT build on `Noi1r/zkAgent-artifacts`:** Built around a KZG/SHOUT one-shot post-hoc stack (Coral/zkTLS/SP1); fighting its dependencies on NixOS `aarch64` with tight disk will burn weeks. Borrow only its **tool-binding interface and interleaved-masking contrast** (showing how incremental FlashProve's per-turn `[unchecked tool output] + [checked model output]` `[r, e)` chunks eliminate the need for whole-transcript interleaved masks).
* **Do NOT hack FlashProve's C++/CUDA prover directly:** Unmaintained, CUDA-only prover, massive codebase. Instead, **build on FlashProve's protocol architecture** (`docs/protocol.md` and `guide/performance.md`) as your exact technical foundation and GPU cost-model calibration.
* **DO build a clean, standalone FlashProve-style Rust prototype (~2,000–3,500 LOC) + Python cost-model & plots:**
  * Native `aarch64` CPU execution in seconds, < 500 MB disk, zero GPU required.
  * Target model: **Tiny synthetic integer GQA Transformer** (e.g., 2–4 layers, $d=64$, $n_q=4$, $n_{\text{kv}}=2$, $d_h=16$, vocab=256).
  * Proof backend (mirroring FlashProve): 64-bit Goldilocks field, multilinear Sumcheck, LogUp / approximate range checks (`smallness`), segment folding, and RS-encoded + salted Blake3 Merkle PCS with row blinding — plus per-turn `[r, e)` checked ranges and append-only KV block commitments.

### 12-Week Execution Plan
* **Weeks 1–3 (Foundations + Minimal Prover):** Master Multilinear Sumcheck + Ligero-style PCS; implement the tiny integer GQA Transformer forward pass + single-pass prover/verifier in Rust on CPU.
* **Weeks 4–6 (Committed KV-Cache Extension):** Add append-only per-turn KV block commitments $C_{\text{KV}}^{(k)}$, sumcheck-to-PCS cross-turn KV opening, and multi-turn blinding budget accounting. Verify end-to-end soundness on synthetic multi-turn transcripts ($T = 1 \dots 16$ turns).
* **Weeks 7–8 (Tool-Call Gate & `WITHIN LIMITS` Attack):** Implement the pre-tool-call verifier gate + Ed25519/SHA-256 tool-receipt transcript binding (modular hook for zkTLS/SP1). Build a small empirical experiment demonstrating the **`WITHIN LIMITS` (`cap >= 1`) tool-call hijacking** attack vs. exact-match / span-strict gating.
* **Weeks 9–10 (Empirical Benchmarks + Calibrated Cost Model):**
  * Measure your Rust prototype head-to-head across 3 modes on the exact same tiny Transformer: (1) One-shot (`zkAgent`-style), (2) Naive per-turn re-proving, (3) Incremental KV-cache proving.
  * Build a calibrated analytical cost model (Python) projecting crossover curves for **Llama-3.1 8B** (calibrated to SASH's `constants.json`) and **Llama 4 Maverick 400B** (calibrated to FlashProve's `figures.tsv`), explicitly contrasting `batch = 1` (weight-opening floor) vs. batched multi-agent serving.
* **Weeks 11–12 (Write-Up & Artifact Polish):** Clean technical report / workshop-or-conference-ready paper draft + reproducible Nix flake + pedagogical README (and share findings with SASH, since multi-turn is on their open gap list!).

---

## 5. Final Verdict: **Conditional Go**

* **Strongest Encouragement:** This is a **real, sharp, uncrowded problem** at the exact intersection of TCS/cryptography and AI safety/agents. Sumcheck + hash-based PCS makes committed KV-cache proofs remarkably clean mathematically, your tiny-Transformer Rust prototype + calibrated Llama-8B/400B cost model is 100% feasible solo on CPU in 3 months, and it uncovers two genuinely novel insights (multi-turn KV blinding wear-out and `WITHIN LIMITS` tool-call hijacking) while directly closing one of SASH's documented gaps.
* **Biggest Risks (Conditions for "Go"):**
  1. **Be brutally honest about the `batch = 1` weight-opening floor** on 400B models — show where incremental KV-cache wins (8B–70B models, long contexts, batched multi-agent turns) and where it hits the weight-opening wall.
  2. **Pre-empt the "Why not Tool Receipts or TEEs?" objection** with a crystal-clear threat model (malicious model provider + irreversible high-stakes tool calls where 10–60 s gating is acceptable).
  3. **Ruthlessly resist scope creep:** No CUDA, no recursive SNARKs/IVC, no full zkTLS/SP1 integration, no Lean formalization in the 3-month window.
