# Study Curriculum: Co-Leading Incremental Verifiable Inference on FlashProve

A concrete, ordered checklist of the exact technical topics you need to co-lead this project — split into **general ZK foundations** (Thaler's *Proofs, Arguments, and Zero-Knowledge* / online lectures), **FlashProve-specific machinery** (exact files in the repo), and **our incremental extensions**.

---

## Stage 1: Core Algebraic & Interactive Proof Foundations (~Week 1)
*Source: Justin Thaler, **Proofs, Arguments, and Zero-Knowledge (PAZK)** + his CMU/a16z online lectures.*

- [ ] **Finite fields & extension fields**
  - Prime fields $\mathbb{F}_p$ (specifically Goldilocks $p = 2^{64} - 2^{32} + 1$) vs. extension fields $\mathbb{F}_{p^3}$ (why 64-bit base field needs a cubic extension for 128-bit challenge soundness).
  - *Repo tie-in:* `lean/OnBytes/Field/Word.lean`, `Ext.lean`.
- [ ] **Multilinear extensions (MLEs) & Schwartz–Zippel** *(PAZK Ch. 3.5)*
  - Turning a vector of $2^v$ numbers into a unique multilinear polynomial $\tilde{f}(x_1, \dots, x_v)$ over $\{0, 1\}^v$.
  - Equality polynomial $\widetilde{\text{eq}}(x, r) = \prod_i (x_i r_i + (1 - x_i)(1 - r_i))$ and why evaluating an MLE at a random point $r$ compresses a table check.
- [ ] **The Sumcheck Protocol** *(PAZK Ch. 4.1)*
  - Round-by-round reduction of $\sum_{x \in \{0,1\}^v} g(x)$ to a single evaluation $g(r_1, \dots, r_v)$.
  - Prover work $O(2^v)$ via bookkeeping tables (linear-time prover, NOT $O(v \cdot 2^v)$!).
  - Soundness error $\le \frac{v \cdot d}{|E|}$.
- [ ] **Thaler's Matrix Multiplication Sumcheck** *(PAZK Ch. 4.2)*
  - How proving $C = A \cdot B$ reduces to one sumcheck over the inner dimension $k$ in $O(n^2)$ prover work (skipping $O(n^3)$ intermediate commitments).
  - *Direct tie-in to our project:* This is the exact mechanism for cross-turn attention $Q^{(t)} K_{\le t-1}^T$ and $E^{(t)} V_{\le t-1}$.
- [ ] **GKR (Layered Circuit Sumcheck)** *(PAZK Ch. 4.6)*
  - Why low-degree layers don't need intermediate commitments, and why non-linearities / rounding break GKR and force committed checkpoints.

---

## Stage 2: Hash-Based Commitments, Coding Theory & Lookups (~Week 2)
*Source: PAZK Ch. 10 / 16–18 + Ligero / Brakedown / LogUp papers + `docs/protocol.md`.*

- [ ] **Reed–Solomon codes & Merkle-tree matrix commitments (Ligero / Brakedown style)**
  - Encoding rows of length $k$ to codewords of length $n$ (e.g., 4× blowup), stacking rows into a matrix, hashing each **column** into a Merkle leaf.
  - Why changing 1 entry changes $> (1 - k/n)$ of columns, so ~50 random column openings catch lies.
- [ ] **Proximity testing, row folding & Johnson-radius list decoding**
  - Folding $m$ rows with random factors $\alpha^i$ into 1 row; code-switching / recursive folding.
  - **Out-of-Domain (OOD) samples:** Why proximity up to the Johnson radius allows multiple nearby codewords (list decoding), and how 1 random evaluation outside the RS domain pins down a unique message.
  - *Repo tie-in:* `docs/protocol.md` §5.1–5.5.
- [ ] **Lookup arguments (LogUp / Lasso intuition)**
  - Proving every entry of a committed vector belongs to a public table $T$ (used for SiLU, softmax `EX`, sigmoid, and weight digits).
  - *Note:* You only need the high-level multiset/rational-sum idea ($\sum \frac{1}{\alpha - a_i} = \sum \frac{m_j}{\alpha - t_j}$), not every implementation detail.
- [ ] **Fiat–Shamir & BCS Transformation (IOP → non-interactive SNARK in the ROM)**
  - Turning an interactive oracle proof into a static proof file via a running hash chain (seals, labels, proof-of-work rounds).
  - **Round-by-round soundness** (why standard soundness isn't enough for Fiat–Shamir or forked/batched DAG transcripts).
  - *Repo tie-in:* `docs/protocol.md` §5.6, `lean/SOUNDNESS-PROOF-MAP.md` §A.3–A.4.

---

## Stage 3: FlashProve-Specific Machinery (~Week 2–3)
*Source: FlashProve repo docs (`docs/protocol.md`, `docs/model.md`, `lean/SOUNDNESS-PROOF-MAP.md`).*

- [ ] **Integer Transformer model & 8 range conditions**
  - Fixed-point shifts (`roundShift`), 12-bit clamped $Q, K, V$, integer RMSNorm, table-based softmax/SiLU, and `allConditionsHold`.
  - *Repo tie-in:* `docs/model.md` §6–9, `lean/IntegerModel/Model.lean`.
- [ ] **Approximate random-sum range checks (`smallness`)**
  - Why mod-$p$ wrap-around breaks integer comparisons.
  - Testing $\tau = 128$ random $\{-1, 0, +1\}$ linear combinations via lookup instead of per-element range checks — and why this causes **imperfect completeness**.
  - *Repo tie-in:* `docs/protocol.md` §6.3, `prover/common/setting.h`.
- [ ] **Segments, Anchor vs. Leaf Tables, and Weight Hiding**
  - Splitting 48 layers into segments to fit an 80 GB H100.
  - Random masking / salting of RS rows (query bound $t$), Anchor → Leaf Table copies + Link Proofs, and why a Leaf Table wears out after 688,127 batches.
  - *Repo tie-in:* `docs/protocol.md` §4, §6.1–6.2.
- [ ] **The Fork–Join–Fork Batching Trick (First Chain → Batch Tree → Shared Chain → Second Chain)**
  - Boiling a request down to $g \cdot M \cdot e + \mu = v$, committing $w = g \cdot M$, opening the 232 GB weight table **once** for 24 requests via $u = M \cdot e^*$, and checking $w \cdot e^* = g \cdot u$.
  - *Direct tie-in to our project:* This is the exact mechanism behind both **concurrent multi-agent batching** and our candidate **temporal weight-opening batching** across turns.
  - *Repo tie-in:* `docs/protocol.md` §6.3.
- [ ] **Two-layer soundness separation (`SoundOfVerifyPolicy` vs. `SoundOfVerifyAt`) & `OnBytes` Layout Planners**
  - How FlashProve separates generic policy soundness from `exact match`, and how `OnBytes/Model/LayerLayout.lean`, `AttentionPlan.lean`, `RoundSizes.lean`, and `ProofLayout.lean` formally compute table & proof sizes.
  - *Repo tie-in:* `lean/SOUNDNESS-PROOF-MAP.md`, `lean/OnBytes/Model/LayerLayout.lean`.

---

## Stage 4: Our Incremental Protocol Extensions (Learn as We Build)
- [ ] **Append-only vs. paged KV-block commitments** (row packing & blinding padding overhead on short chunks).
- [ ] **Folding past KV-block openings** (reducing $t-1$ past block claims in Turn $t$ to $O(1)$ or $O(\log t)$ proximity tests).
- [ ] **Span-adaptive acceptance policies (`WITHIN LIMITS` vs. `cap = 0`)** (interaction between BF16-vs-integer drift and critical spans like tool calls).
- [ ] **Generalizing `cmsRA_binding_at` + `fold_chain`** from FlashProve's fixed 2-table chain (`Anchor → Leaf`) to a dynamic $t$-block KV chain (`Anchor → Leaf + KV_1..KV_t`).

---

## Explicitly Skip (Save Your Time)
- Elliptic curves, bilinear pairings, Groth16, Plonk/KZG trusted setups (FlashProve is 100% hash-based).
- Recursive SNARKs / IVC / Nova / HyperNova (not needed for live per-turn verification).
- Algebraic geometry / Nullstellensatz proofs behind Johnson-radius list decoding (already proved in `ThirdParty/ArkLib` + `Cb.BCHKS46At` — treat as a black-box theorem).
- CUDA kernel optimization & H100 low-level PTX.
