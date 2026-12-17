# Optimization Ideation: Incremental Multi-Turn Verifiable LLM Inference on FlashProve

This report maps concrete prover-time, verifier-time, proof-size, and systems optimizations for our live incremental multi-turn verifiable LLM inference protocol ([project_decision_incremental_kv_agent.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/project_decision_incremental_kv_agent.md)), grounded directly in our calibrated cost model ([CostModel.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/CostModel.lean)) and Milestone 3a cryptographic implementation ([Protocol.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/Protocol.lean), [KVCommit.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/KVCommit.lean)).

---

## 0. Grounding: Exact Bottleneck Map & One Hidden Code-Level Gap

Let $N$ be the number of turns in a session, $c$ be the number of new tokens per turn, $B$ be the concurrent session batch size in FlashProve's Shared Chain, $L$ be the number of transformer layers, $H$ be the number of query heads, and $G_k$ be the number of key-value heads.

### Bottleneck Split Across Our Four Calibrated Regimes (`c = 128`, `N = 10`, `perTurn + folded`, `everyTurn`)

| Regime ([CostModel.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/CostModel.lean)) | Weight-Open Cost / Turn | Weight-Open Share (`B=1`) | Trace + Attn + KV Share (`B=1`) | Dominant Bottleneck |
|---|---:|---:|---:|---|
| **Llama-3.1 8B** (`1× H100`, 5 GB VRAM) | `0.075 s` | ~6% | ~94% | **Trace + RS/Merkle + Lookups + Attention** |
| **Llama-3.1 70B** (`1× H100`, 38 GB VRAM) | `0.570 s` | ~28% | ~72% | **Trace + Attention** (weights secondary) |
| **Maverick 400B** (`1× H100`, 232 GB PCIe) | `51.75 s` | **98.2%** | 1.8% | **PCIe weight streaming** (`B=24` still ~65% weights) |
| **Maverick 400B** (`8× H100`, 232 GB VRAM) | `3.48 s` | **78.7%** (`34.8 s / 44.2 s`) | 21.3% (`9.4 s`) | **Weight opening at `B=1`**; **Trace+Attn at `B=24`** (`13.4%` weights) |

**Baseline proof size (`c = 1024`, Maverick 400B):** `18.78 MB` = `14.40 MB` First Chain (76.7%) + `3.90 MB` Shared Chain (20.8%) + `0.48 MB` Second Chain (2.6%). Under `perTurn + folded` (`c = 128`), `foldedProofSizeBound` is `≤ 11.73 MB` (8B) and `≤ 16.85 MB` (400B).

> [!WARNING]
> **Direct code-level finding in [KVCommit.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/KVCommit.lean#L55-L63):**
> `CostModel.lean` models `KVOpeningMode.folded` as $O(1)$ proof size and verifier work in turn index $t$. However, in the actual Milestone 3a implementation, `FoldedColOpening` sends `blockCols[b]` (length `committedRows`), `blockSalts[b]`, and `merklePaths[b]` for **every past block** $b \in \{0, \dots, t-2\}$. That makes `combinedRow` $O(1)$ in $t$, but makes `colOpenings` and verifier Merkle verification **$O(t)$** in $t$. Fixing this seam is directly addressed in Idea 2.1.

---

## 1. Cluster 1 — Attacking Weight-Opening & MatMul Dominance

### 1.1 Sparse MoE Expert-Selective Weight Commitments (Active-Expert Opening)

- **Mechanism:** Maverick 400B has $E_{\text{exp}} = 128$ routed experts (`expertHidden = 8192`) per MoE layer, yet each token activates only top-1 routed expert plus 1 shared expert (~17B active parameters out of 400B, i.e., **4.25%** of weights). Currently, FlashProve commits all 232 GB of weights into one flat Leaf Table and opens the entire table every batch. Instead, partition the offline weight commitment $C_M$ into:
  1. A **dense backbone commitment** $C_{\text{dense}}$ (~17 GB: embeddings, norms, $W_q/W_k/W_v/W_o$, router $W_r$, shared expert, output head), opened every turn.
  2. An **expert-indexed Merkle forest** $C_{\text{exp}} = \text{MerkleRoot}(C_{\text{exp}}^{(0)}, \dots, C_{\text{exp}}^{(127)})$, where each expert $e \in \{0, \dots, 127\}$ has its own independent Leaf Table root $C_{\text{exp}}^{(e)}$ (~1.7 GB per expert across all MoE layers, or per-layer expert sub-trees of ~70 MB each).
  
  At Turn $t$ with chunk size $c$, let $S_t \subseteq \{0, \dots, 127\}$ be the set of distinct experts routed by the $c$ tokens (at $c = 16$, $|S_t| \le 16$, i.e., at most 12.5% of experts; at $c = 1$, $|S_t| = 1$). The prover opens only $\{C_{\text{exp}}^{(e)} : e \in S_t\}$ and proves via a small Merkle-membership / Shout-style indexed lookup that each token's routed expert index $e_i$ matches the opened sub-table.
- **Target bottleneck:** Maverick 400B weight opening — `51.75 s/turn` (98.2% on `1× H100` PCIe) and `3.48 s/turn` (78.7% on `8× H100` VRAM) at `B = 1`.
- **Expected gain & regime:**
  - At $c = 1\text{--}16$ (`B = 1`), only 1–16 experts are touched per layer → **5× to 12× reduction** in weight bytes streamed/opened (`51.75 s → ~5–10 s` on `1× H100`; `3.48 s → ~0.3–0.7 s` on `8× H100`).
  - At $c = 128$ (coupon collector: $128 (1 - (127/128)^{128}) \approx 81$ distinct experts touched per layer), gain drops to **~1.5×**; at `B = 24, c = 128` (`3072` tokens), virtually all 128 experts are touched → **~1.0×** (no gain).
  - **Zero gain** on dense models (Llama-3.1 8B, 70B).
- **FlashProve / Lean 4 compatibility:** **High.** Fully hash-based (BLAKE2b Merkle tree over existing Leaf Tables), post-quantum, zero new cryptographic assumptions. Reuses FlashProve's `Cb.BCHKS46At` and `cmsRA_binding_at` per expert sub-table; only adds a Merkle-inclusion check binding $C_{\text{exp}}^{(e)}$ to $C_{\text{exp}}$.
- **Hidden costs / failure modes:**
  - **Weight-hiding / routing leakage:** Revealing *which* expert indices $S_t$ were opened leaks the router's argmax decisions for Turn $t$'s tokens! In a strict weight-hiding model where router outputs must remain hidden, you cannot reveal $S_t$ in the clear — you would need PIR/ORAM or full-table opening. If the threat model only hides *weights* and treats *expert routing patterns* as acceptable leakage (or if routing is public/masked via dummy expert openings), it is sound; otherwise it violates strict zero-knowledge.
  - **Smaller Leaf Tables** mean slightly higher per-expert Merkle/query overhead if experts are opened individually instead of folded across $S_t$.
- **Verdict:** **Tier 2** (High-impact paper angle for MoE at small $c$ / `B = 1`, with an explicit privacy trade-off on router-index leakage that makes a sharp systems+security discussion).

---

### 1.2 Cross-Turn Linear Claim Accumulation (Hash-Based `temporalBatch` vs. LatticeFold+ / Neo)

- **Mechanism:** Every turn $t$ reduces all linear projections ($W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}, W_{\text{head}}$) via sumcheck to multilinear evaluation claims of the form $g^{(t)} \cdot M \cdot e^{(t)} = v^{(t)}$ against the static weight matrix $M$. There are two distinct ways to amortize opening $M$ across $k$ turns:
  1. **Hash-based deferred batch opening (`temporalBatch k`, already in [Protocol.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/Protocol.lean#L55-L58)):** On non-destructive turns $1 \dots k-1$, the prover runs only the First Chain, commits `newKVBlock`, and appends the linear weight claim $(g^{(t)}, e^{(t)}, v^{(t)})$ to `SessionState`. On Turn $k$ (before an irreversible action gate), the prover folds all $k$ turns' claims into one Shared Chain opening of $M$ using a random challenge $\beta \in E$.
  2. **Post-quantum lattice folding (LatticeFold+ / Neo, 2025):** Replace FlashProve's hash-based weight commitment with an additively homomorphic Module-SIS Ajtai commitment over Goldilocks (`Neo` avoids NTTs and supports "pay-per-bit" commitments for 4-bit weights). Instead of storing $k$ unverified claims, fold Turn $t$'s weight-evaluation instance into a single running accumulator $(C_{\text{acc}}, x_{\text{acc}})$ on every turn, with norm/range checks keeping witness norms bounded, and open the accumulator once at the end.
- **Target bottleneck:** Maverick 400B `1× H100` (`51.75 s/turn`, 98.2%) and `8× H100` (`3.48 s/turn`, 78.7%) at `B = 1`.
- **Expected gain & regime:**
  - **`temporalBatch k`:** Already quantified in `CostModel.lean` — at `B = 1, N = 10`, `k = 5` gives **5.01×** (`1× H100`) and **5.05×** (`8× H100`); `k = 10` gives **9.25×** (`1× H100`) and **6.42×** (`8× H100`, within 1.7% of post-hoc one-shot). Proof size drops by `3.90 MB` on each buffered turn.
  - **LatticeFold+ / Neo:** Enables constant-size accumulation across arbitrary $k$ without growing the pending claim list, and removes RS blowup on weight commitments. However, on `1× H100` the prover must still touch all 232 GB of weights to compute the matmul witness/sumcheck anyway during inference (or during the final opening), and Ajtai commitment verification still requires an opening before an irreversible action if the verifier needs immediate soundness without trusting a deferred accumulator.
- **FlashProve / Lean 4 compatibility:**
  - **`temporalBatch k`:** **100% compatible.** Already specified in `Protocol.lean` and `CostModel.lean`; soundness is a direct application of Schwartz–Zippel + `cmsRA_binding_at` (days of Lean work).
  - **LatticeFold+ / Neo:** **Incompatible with FlashProve's stack.** Requires replacing the entire hash-based PCS with Module-SIS lattice assumptions, formalizing MSIS binding, Ajtai commitments, and norm-growth decomposition proofs in Lean 4 (6–12+ person-months).
- **Hidden costs / failure modes:**
  - Under `temporalBatch k`, turns $1 \dots k-1$ have **optimistic / delayed soundness** (a cheating prover could use fake weights on Turn 1 and get caught only at Turn $k$). This is safe *only* when turns $1 \dots k-1$ have no irreversible external side effects.
  - For Neo/LatticeFold+, folding a static 232 GB weight matrix into an accumulator still requires a final decider check before any irreversible action, offering no latency advantage over `temporalBatch k` on `k ≤ 20`.
- **Verdict:** **`temporalBatch k` = Tier 1** (already in our spec; implement in Milestone 3b/4 and formalize its delayed-settlement soundness theorem). **LatticeFold+ / Neo = Tier 3** (wrong stack for FlashProve/Lean 4).

---

### 1.3 Cross-Projection MatMul Fusion & Native Int4/Int8 Weight Packing

- **Mechanism:** In `IntegerModel/Model.lean`, multiple weight matrices multiply the **exact same** input vector:
  - $W_q, W_k, W_v$ all multiply the post-RMSNorm vector $a \in \mathbb{Z}^{c \times d}$.
  - $W_{\text{gate}}, W_{\text{up}}$ both multiply the post-attention normed vector $m \in \mathbb{Z}^{c \times d}$.
  
  Instead of running 3 separate MatMul sumchecks for $(Q, K, V)$ and 2 separate MatMul sumchecks for $(\text{gate}, \text{up})$, concatenate the weight matrices horizontally ($W_{qkv} = [W_q \mid W_k \mid W_v]$ and $W_{gu} = [W_{\text{gate}} \mid W_{\text{up}}]$) and prove each group with a **single** multilinear sumcheck over the shared input MLE $\tilde{a}(r)$ (one `evalMLE` on $a$, one combined sumcheck transcript). Second, pack 4-bit weights as 16 nibbles per 64-bit Goldilocks element (or commit 4-bit weights in small-bitwidth limbs) during offline RS encoding only when linear combinations permit — note that linear combinations over $F$ require unpacked field elements during sumcheck, so bit-packing saves *Merkle leaf storage* (hash calls) rather than field multiplications.
- **Target bottleneck:** Trace + MatMul sumcheck ops (`sumcheckFieldOps`) and First Chain proof bytes (`14.40 MB` on 400B) on 8B and 70B (`B = 1`), and 400B (`B = 24`).
- **Expected gain & regime:**
  - **QKV + Gate/Up fusion:** Reduces the number of MatMul sumchecks per layer from 7 to 4 (a **43% reduction** in MatMul sumcheck instances and shared-input MLE openings), saving ~10–15% of First Chain sumcheck prover time and ~15–20% of sumcheck proof bytes across all models (8B, 70B, 400B).
  - **Leaf-level bit-packing of 4-bit weights:** Reduces offline weight Merkle tree size and PCIe leaf-payload transfer by up to **2×–4×** on the non-RS-encoded base witness if weights are unpacked on-GPU during folding, though RS codewords themselves live in $F$ (64-bit) so codeword transfer is unchanged unless using a smaller base field (e.g., BabyBear $31$-bit or binary tower fields like Binius).
- **FlashProve / Lean 4 compatibility:** **High** for QKV + Gate/Up fusion (pure algebra over `Alg.SumCheck`; trivial in Milestone 3b `LayerProof.lean`). **Low** for switching base field to BabyBear/Binius (breaks direct reuse of FlashProve's Goldilocks `OnBytes.F`/`E` and `Cb.BCHKS46At` parameters).
- **Hidden costs / failure modes:** Horizontal concatenation requires padding column widths to a power of two (`queryWidth + 2 * keyValueWidth` = `4096 + 2048 = 6144 → 8192` on 8B, wasting 25% of padded width unless folded via a random linear combination $\gamma_1 W_q + \gamma_2 W_k + \gamma_3 W_v$ instead of concatenation — using a random linear combination avoids all power-of-two padding waste!).
- **Verdict:** **Random-linear-combination QKV + Gate/Up MatMul fusion = Tier 1** (easy, clean, zero padding waste, directly applicable in Milestone 3b). **Smaller-field / Binius switch = Tier 3** (breaks FlashProve reuse).

---

## 2. Cluster 2 — PCS, Commitment, Proof-Size & Verifier-Time Optimizations

### 2.1 Fixing `KVCommit.lean`'s $O(t)$ Seam via Bentley–Saxe (LSM-Tree) Hierarchical KV Compaction

- **Mechanism:** As identified in Section 0, [KVCommit.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/KVCommit.lean#L55-L63) currently keeps $t - 1$ separate committed KV blocks and opens a Merkle path in **every** block on Turn $t$, making `FoldedColOpening` proof size and verifier BLAKE2b work **$O(t)$** instead of $O(1)$.
  
  Apply **Bentley–Saxe dynamization (LSM-tree binary compaction)** to the append-only KV blocks:
  - Maintain at most $\lceil \log_2 t \rceil$ active committed KV blocks ("levels"), where level $j$ holds $2^j \cdot c$ tokens (e.g., for $t = 13 = (1101)_2$, only **3** active blocks of sizes $8c, 4c, 1c$ exist instead of 13!).
  - When Turn $t$ appends a new block of size $c$, if level 0 is occupied, merge level 0 + new block into a fresh level-1 block (size $2c$), cascading carries exactly like binary addition.
  - To avoid trusting the prover's merge, the prover proves **merge consistency** on the fly during the carry turn via a single linear-combination equality check (or random evaluation check $\text{evalMLE}(\text{Merged}, r) = \text{evalMLE}(\text{Left}, r_{\text{lo}}) \cdot (1 - r_{\text{hi}}) + \text{evalMLE}(\text{Right}, r_{\text{lo}}) \cdot r_{\text{hi}}$) against the two child roots before retiring them from `SessionState.kvBlocks`.
- **Target bottleneck:** `FoldedColOpening` proof size, verifier Merkle-path hashes, and `SessionState` size for long sessions ($N = 20\text{--}200$). Also **makes `CostModel.lean`'s sub-linear scaling claim actually true in `KVCommit.lean`!**
- **Expected gain & regime:**
  - Cuts active KV blocks from $t$ to $\le \lfloor \log_2 t \rfloor + 1$ (e.g., at $t = 64$, from 64 blocks to **1** block; at $t = 100$, from 100 blocks to **3** blocks — a **15×–33× reduction** in `colOpenings` proof bytes and verifier Merkle hashes!).
  - Amortized prover re-encoding cost is only $O(\log t)$ passes over KV entries, and since KV is only **1.2–2.0%** of the per-token trace (`kv_fraction_bound_standard`), even $O(\log t)$ KV re-encoding adds `< 0.5%` to total prover time.
  - Cuts blinding-row overhead from $t \cdot 64$ total blinding rows down to $\lceil \log_2 t \rceil \cdot 64$.
- **FlashProve / Lean 4 compatibility:** **Very High.** 100% hash-based (BLAKE2b + RS + `Cb.BCHKS46RowsAt`), zero new crypto assumptions. The merge check is a 10-line multilinear identity over `OnBytes.E`, and `kvFold_sound` in Milestone 4 applies unchanged to the $\le \log_2 t$ active roots.
- **Hidden costs / failure modes:**
  - **Latency spikes on power-of-two carry turns** (e.g., Turn 16, 32, 64 re-encodes $16c, 32c, 64c$ KV rows). Still tiny in absolute time (~10–50 ms on GPU for KV-only rows), or can be de-amortized across turns.
  - **Fresh blinding per merged block:** A merged block must get fresh blinding rows and fresh column salts so retiring child blocks doesn't leak via correlated blinding.
- **Verdict:** **Tier 1** (Directly fixes the real $O(t)$ gap in `KVCommit.lean`, gives a genuine $O(\log t)$ theorem, and is a clean, self-contained protocol contribution).

---

### 2.2 Upgrading Proximity Testing from Ligero/Brakedown to WHIR (or BaseFold / STIR)

- **Mechanism:** FlashProve uses a Ligero/Brakedown-style 2D Reed–Solomon proximity test (batching rows with random combinations and checking column Merkle openings, proved via `Cb.BCHKS46At` at the Johnson radius), which produces **18.78 MB** proofs (14.40 MB First Chain + 3.90 MB Shared Chain). **WHIR** (Arnon–Chiesa–Fenzi–Yogev, 2024) combines STIR's out-of-domain rate-improvement folding with BaseFold's multilinear sumcheck folding over constrained Reed–Solomon codes. Replacing the 2D RS opening with WHIR shrinks query complexity dramatically because each folding round improves the code rate while reducing degree.
- **Target bottleneck:** Proof size (`18.78 MB` baseline; `11.73–16.85 MB` incremental) and verifier CPU time (Merkle path verification).
- **Expected gain & regime:**
  - **Proof size:** **~10× to 100× smaller** (`16.85 MB → ~0.2–1.5 MB` per turn, since WHIR achieves ~114 KiB for 25-variable multilinear polynomials at 100-bit security).
  - **Verifier time:** Sub-millisecond (~0.5 ms per PCS opening vs. tens of ms for Ligero-style column openings).
  - **Prover time:** Roughly comparable or slightly slower on encoding/folding than flat 2D Ligero (WHIR adds FRI-like folding rounds and Merkle trees per round, though fewer queries). Does **not** fix the 400B PCIe weight-streaming floor.
- **FlashProve / Lean 4 compatibility:** **Low (short-term).** WHIR is hash-based and post-quantum (same Goldilocks `F`/`E` + BLAKE2b), so it is *philosophically* compatible. However, FlashProve's Lean soundness library only proves `Cb.BCHKS46At` (1-round row-folding proximity at the Johnson radius). Formalizing WHIR's multi-round constrained-RS list-decoding / mutual correlated agreement theorem in Lean 4 would take **6–12+ person-months** and cannot reuse `Cb.BCHKS46At` as a drop-in.
- **Hidden costs / failure modes:** WHIR's list-decoding soundness relies on stronger correlated-agreement conjectures (or tighter rate bounds) than Johnson-radius `BCHKS46At`, and multi-round folding complicates weight-hiding blinding analysis across turns.
- **Verdict:** **Tier 3 (for a 3-month solo Lean-verified project)**; **Tier 2** as a future follow-up once WHIR is formalized in Lean (e.g., via ArkLib).

---

### 2.3 Merkle Multiproofs, Cap-Pruning & Cross-Layer / Cross-Head Sumcheck Batching

- **Mechanism:** Two orthogonal, zero-assumption reductions to proof size and verifier work:
  1. **Merkle Multiproofs & Cap-Pruning:** When opening $q$ random columns in a Merkle tree of width $W$, naive per-column `MerklePath`s (`KVCommit.lean:165`) send $q \log_2 W$ sibling hashes, duplicating all upper-tree nodes. A **Merkle multiproof** deduplicates shared internal nodes and stops at a fixed tree cap of depth $d_{\text{cap}} \approx \log_2 q$ (sending the $2^{d_{\text{cap}}}$ cap hashes once), cutting Merkle proof bytes and verifier BLAKE2b calls by **~30–50%**.
  2. **Cross-Layer & Cross-Head Sumcheck Batching:** In `AttnProof.lean` (Milestone 3a), Turn 2 runs `24` separate score sumchecks + `32` value-mix sumchecks on tiny GQA; on Maverick 400B ($L = 48, H = 40$), running per-layer/per-head attention sumchecks means $1,920$ separate sumchecks per turn! Instead, sample a single random challenge $\lambda \in E$ from the transcript and fold all $L \cdot H$ attention score claims $\sum_j Q_{\ell, h}(i, j) K_{\ell, g(h)}(j) = s_{\ell, h, i}$ into **one** batched multilinear sumcheck (over the shared token-position variables $j \in \{0,1\}^{\log(tc)}$).
- **Target bottleneck:** `crossAttnSumcheckBytes`, First Chain proof size, Fiat–Shamir transcript hashing, and Lean verifier runtime across all models (8B, 70B, 400B).
- **Expected gain & regime:**
  - **Cross-layer/head sumcheck batching:** Cuts the number of attention sumcheck instances from $L \cdot H$ to **1** (a **1,024× to 5,120× reduction** in sumcheck protocol headers/transcript squeezes on 8B/70B/400B!), shrinking `crossAttnSumcheckBytes` by **$L \times$** (32×–80×) and eliminating $L \cdot H - 1$ redundant verifier sumcheck loops.
  - **Merkle multiproofs:** Cuts `kvOpeningBytes` and verifier BLAKE2b hashes by **30–50%** with zero prover overhead.
- **FlashProve / Lean 4 compatibility:** **Very High.** Both are purely combinatorial/algebraic: Merkle multiproof soundness reduces directly to `Hash.MerklePure` collision resistance, and batched sumcheck soundness is a 1-line Schwartz–Zippel lemma + `Alg.SumCheck.RoundFormat.count_bad_le`.
- **Hidden costs / failure modes:**
  - Batching across layers in cross-turn attention requires all layers to have been evaluated before the batched sumcheck runs (which is already true since inference runs forward through all $L$ layers before proving, or we batch across all $H$ heads per layer if streaming layer-by-layer to save GPU VRAM).
  - Per-layer batching (folding $H$ heads → 1 sumcheck per layer) already gets 32×–64× reduction while keeping peak prover VRAM at 1 layer.
- **Verdict:** **Tier 1** (Immediate, clean, zero-risk win for both proof size and Lean verifier speed).

---

### 2.4 DeepSeek-V3 Multi-Head Latent Attention (MLA) vs. GQA for KV Commitments

- **Mechanism:** Under GQA (`IntegerModel/Model.lean`), Maverick 400B and Llama-3.1 8B/70B cache $2 \times G_k \times d_{\text{head}} = 2 \times 8 \times 128 = 2,048$ clamped 12-bit values (`4,096` limbs in `kvElemsPerTokenLayer`) per token per layer. DeepSeek-V3's **MLA** compresses each token's KV state into a single low-rank latent vector $c_t^{\text{KV}} = W^{DKV} h_t$ of dimension `kv_lora_rank = 512` plus a decoupled RoPE key vector of dimension `64` (**576 values** total per token per layer — a **3.55× reduction** vs. GQA-8 and **85× reduction** vs. MHA-128).
  
  Crucially, in MLA, up-projection matrices $W^{UK}, W^{UV}$ can be **absorbed** into the query and output projections ($q_t' = (W^{UK})^T q_t$) so cross-turn attention computes $(q_t')^T c_j^{\text{KV}}$ directly against the committed latent $c_j^{\text{KV}}$ without ever materializing full $(K_j, V_j)$!
- **Target bottleneck:** KV commitment size (`incrementalKVCommittedElems`), KV RS-encoding/Merkle work, and KV opening width (`paddedWidth` drops from `1024` to `512` or `576 → 1024` padded, and only **1** latent matrix instead of separate $K$ and $V$ matrices).
- **Expected gain & regime:**
  - Cuts KV commitment elements by **3.55×** vs. GQA-8 (shrinking KV from ~1.2–2.0% of trace to **~0.35–0.55%** of trace).
  - Cuts cross-turn attention sumcheck inner dimension from $2 \times G_k \times d_{\text{head}}$ (separate $K$ and $V$ openings) to **1** shared latent opening ($c_j^{\text{KV}}$ is used for *both* attention scores and value accumulation!).
  - **Net wall-clock impact:** Modest (~1–3% total prover time) on current GQA models because KV is already only ~2% of trace, *unless* sessions are very long ($N \ge 50$) or chunk sizes are tiny ($c = 1\text{--}16$) where KV blinding overhead is ~6–15%.
- **FlashProve / Lean 4 compatibility:** **Medium.** Requires extending `IntegerModel/Model.lean` with an MLA layer variant (pure Mathlib-free Lean; ~150 lines) and proving Milestone 1's incremental equivalence for MLA's weight-absorption identity. The cryptographic layer (`KVCommit.lean`, `KVFoldSound`) works identically on $c_t^{\text{KV}}$.
- **Hidden costs / failure modes:**
  - **Weight absorption changes integer rounding!** In exact integer arithmetic (`IntegerModel`), $(q^T W^{UK}) c_j^{\text{KV}}$ and $q^T (W^{UK} c_j^{\text{KV}})$ can differ by $\pm 1$ if there is an intermediate clamp/shift after $W^{UK}$. Either the integer model spec defines absorbed-MLA directly (no intermediate clamp), or the prover must pay an extra matmul per turn.
  - Only applies to MLA architectures (DeepSeek-V2/V3/R1), not Llama-3.1/Llama-4 Maverick.
- **Verdict:** **Tier 2** (Clean architectural insight for a paper discussion / CostModel row comparing GQA vs. MLA, not needed in the core Milestone 3b/4 prover).

---

## 3. Cluster 3 — Lookup & Non-Linearity Optimizations (and Twist for KV Cache?)

### 3.1 Rigorous Analysis: Can Twist / Offline Memory Checking Replace Folded KV Commitments?

- **Mechanism:** In **Twist** (Setty & Thaler, 2025) and classical Blum–Evans–Gemmell–Kannan–Naor offline memory checking (used in Jolt / Spice), a prover proves read-write memory consistency by maintaining two multisets — a **Write Set** $W$ and a **Read Set** $R$ of `(address, value, timestamp)` tuples — initialized with the starting memory and finalized with the ending memory, proving $W \cup \text{Init} = R \cup \text{Final}$ via a grand-product / LogUp multiset hash.
  
  **Question:** Can Twist replace our Merkle+RS `KVCommit.lean` for the incremental KV cache?
  
  Let's trace what happens in our **live multi-turn** setting:
  1. **Write-once, read-many (WORM) advantage:** A KV cache is actually *simpler* than general RAM — every position $(layer, j)$ is written **once** on the turn that creates token $j$, and only **read** on subsequent turns (no overwrites!). That means it is closer to **Shout** (read-only memory with an append-only table) than full read-write Twist.
  2. **The live-finality trap:** Standard offline memory checking only guarantees that reads match writes *once the entire session ends* and the final memory set $\text{Final}$ is checked against $W$ and $R$. In a **live** multi-turn agent, Bob must accept Turn $t$ *before* Turn $t+1$ exists! To get live per-turn soundness with multiset memory checking, Bob would have to maintain a running incremental multiset digest (e.g., an elliptic-curve / lattice multiset hash, or a running LogUp rational-sum accumulator $A_t = \sum_{j \le tc} \frac{1}{\gamma - h(j, K_j, V_j)}$).
  3. **The Fiat–Shamir challenge-order trap (fatal for hash-based LogUp!):** A LogUp running sum $A_t(\gamma)$ requires the random challenge $\gamma \in E$ to be sampled **after** the entire multiset is committed! If $\gamma$ is fixed at Turn 1, a cheating prover at Turn 2 knows $\gamma$ in advance and can easily forge collisions $\frac{1}{\gamma - x'} = \frac{1}{\gamma - x}$ (or pick fake $(K_j, V_j)$ with matching rational sum). If instead $\gamma_t$ is sampled fresh at Turn $t$, the prover must recompute the sum over all $t \cdot c$ past KV entries *and* prove consistency with Turn $t-1$'s commitment — which brings you right back to needing a binding commitment to the past KV entries (i.e., our Merkle+RS `KVCommit`)!
  4. **Weight-hiding trap:** In Twist/Shout, sparse one-hot address indicators are committed; if Bob inspects the raw multiset or unblinded polynomial, past KV values leak weights. Blinding the Twist memory-increment polynomial across turns requires per-turn masking anyway.
- **Target bottleneck:** Past-KV opening overhead (`kvOpeningBytes` and `kvOpenUs`), which is already tiny (`~7.2 ms` on 48 layers under `folded` in `CostModel.lean`).
- **Expected gain & regime:**
  - **Negative / zero net gain for live multi-turn KV cache:** Because a hash-based LogUp multiset accumulator cannot safely reuse $\gamma$ across turns, Twist cannot replace binding KV commitments without either (a) giving up live per-turn soundness (post-hoc only, like `zkAgent`), or (b) introducing a collision-resistant homomorphic multiset hash (elliptic curves / lattices — breaking post-quantum hash-only transparency).
  - **Where Twist/Shout *does* win:** *Within a single turn* (or inside `zkAgent`'s post-hoc proof) for sparse MoE expert routing and non-linear lookup tables (see Idea 3.2).
- **FlashProve / Lean 4 compatibility:** **Low** for cross-turn KV (breaks live soundness without homomorphic multiset hash); **Medium** for within-turn lookups.
- **Hidden costs / failure modes:** Soundness break if $\gamma$ is reused across turns; loss of live per-turn finality if deferred to end-of-session.
- **Verdict:** **Tier 3 (Do NOT replace `KVCommit` with Twist)** — and documenting this exact impossibility / Fiat–Shamir $\gamma$-reuse analysis is a genuinely sharp theoretical insight for the technical report!

---

### 3.2 Shout & LogUp-GKR for Non-Linearities (`EX`, `SiLU`, 12-bit Clamps, Range Checks)

- **Mechanism:** In FlashProve and Milestone 3b (`Lookup.lean`), non-linearities (`EX` softmax table, `SiLU` table, 12-bit clamps, `fits16` range checks) are proved via flat **LogUp** ($\sum_i \frac{1}{\gamma - a_i} = \sum_j \frac{m_j}{\gamma - t_j}$). Flat LogUp has two inefficiencies in the **short-chunk incremental regime** ($c = 16\text{--}128$):
  1. **Prover commits helper fractional-sum columns** ($h_i = 1/(\gamma - a_i)$) inside the PCS, which adds RS encoding + Merkle hashing proportional to all lookup queries. **LogUp-GKR** (Papini & Haböck, 2023/2024) replaces those committed helper columns with a **GKR layered circuit** that sums fractions in binary trees using only sumcheck — **zero PCS commitment** for fractional-sum witnesses!
  2. **Dense table multiplicity commitment:** For a 16-bit table ($T_{\text{size}} = 65,536$ entries), committing the full multiplicity vector $m \in F^{65536}$ every turn wastes work when a short turn ($c = 16$) only touches a few hundred distinct table entries. **Shout** (Setty & Thaler, 2025) decomposes large tables into $d$-dimensional sub-tables (e.g., $256 \times 256$ for 16-bit) and proves read-only lookups via sparse one-hot sumchecks with prover work scaling purely with the **number of lookups** (independent of table size $T_{\text{size}}$), eliminating multiplicity commitments altogether.
- **Target bottleneck:** First Chain trace size (`traceElems`), RS encoding, and Merkle hashing on **8B and 70B** (where trace+lookups are 72–94% of wall-clock time), especially at small chunk sizes ($c = 16\text{--}64$).
- **Expected gain & regime:**
  - **LogUp-GKR:** Eliminates ~20–30% of committed First Chain witness columns (all LogUp inverse helper columns), cutting RS encoding and Merkle hashing on 8B/70B by **~1.25×–1.4×**, at the cost of a small GKR sumcheck (~50–100 KB proof bytes).
  - **Shout (decomposed 16-bit tables):** Eliminates the $O(T_{\text{size}})$ per-turn multiplicity-vector commitment overhead, which dominates when $c \ll T_{\text{size}}$ (e.g., $c = 16$ on a 65K `SiLU`/`EX` table).
- **FlashProve / Lean 4 compatibility:** **Medium-High.** Both LogUp-GKR and Shout are 100% hash-based, Goldilocks-native, and built purely on multilinear sumcheck (`Alg.SumCheck`) + `Alg.Lookup`. LogUp-GKR's GKR soundness is ~150 lines of Lean on top of `Alg.SumCheck.RoundFormat.count_bad_le`; Shout's decomposed-table sumcheck is ~200–300 lines.
- **Hidden costs / failure modes:**
  - LogUp-GKR trades PCS commitment work (prover) for extra sumcheck rounds (slightly larger proof + slightly more verifier field ops, though still tiny compared to 14.4 MB).
  - Shout's one-hot indicators require range/booleanity checks, which only beat flat LogUp when table size $T_{\text{size}}$ is large relative to lookup count (true for 16-bit `SiLU`/`EX` at small $c$; less helpful for small 8-bit tables).
- **Verdict:** **LogUp-GKR = Tier 2** (Strong prover optimization for 8B/70B with clean Lean formalizability). **Shout for 16-bit tables at small $c$ = Tier 2** (High leverage specifically for short-chunk multi-turn turns).

---

## 4. Cluster 4 — Multi-Turn Agent-Specific & Structural Optimizations

### 4.1 RadixAttention / Prefix-Tree Committed KV Sharing (SGLang-Style)

- **Mechanism:** Production LLM agents almost always share a long static prefix $P_0$ (system prompt + tool JSON schemas + few-shot examples, typically **1,000–8,000 tokens**) across thousands of sessions, and frequently **branch/fork** a conversation (e.g., tree-of-thought, parallel tool retries, multi-agent delegation).
  
  Because our KV blocks in [Protocol.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/Protocol.lean#L107-L126) are **immutable, append-only, and identified solely by a 32-byte Merkle root $C_{\text{KV}}^{(b)}$**, `SessionState.kvBlocks` naturally generalizes from a linear array to a **Merkle-DAG / Radix Tree of committed KV blocks**:
  - Offline (or once per system-prompt version), Alice proves the prefix $P_0$ once, producing a verified `PrefixCert = (C_KV^(0), π_0, len(P_0))`.
  - Any new session or forked branch starts with `SessionState.kvBlocks = #[C_KV^(0)]` (or the shared ancestor chain `#[C_KV^(0), ..., C_KV^(k)]`) and skips re-proving the entire 1K–8K-token prefix!
  - Bob simply verifies `π_0` once (caching `C_KV^(0)` as a trusted prefix root) and immediately verifies Turn 1's user/tool chunk against `C_KV^(0)`.
- **Target bottleneck:** Turn-1 prefill latency across **all** models (8B, 70B, 400B) whenever the system prompt / tool schema is 1K–8K tokens, plus multi-branch agent workflows.
- **Expected gain & regime:**
  - For a 2,048-token system prompt + 10 turns of `c = 128` (`1,280` session tokens): eliminates **61.5%** of all full-layer trace work (`3,328 → 1,280` tokens) and **~50%** of attention work on Turn 1, across 8B, 70B, and 400B (`B = 24`).
  - For $M$ concurrent sessions sharing the same agent prompt, amortizes prefix proving by **$M\times$** (effectively **0 ms** prefix cost per session).
- **FlashProve / Lean 4 compatibility:** **100% compatible (nearly free!).** `SessionState.init` simply accepts an optional verified prefix `Array KVBlockCommitment` instead of `#[]`. Zero changes to `KVCommit.lean`, `AttnProof.lean`, or Milestone 4's `MultiTurnSound` theorem (a prefix is just Turn 0!).
- **Hidden costs / failure modes:**
  - **Blinding / query-budget exhaustion on a shared prefix block!** If $M = 100,000$ sessions all open the *exact same* committed prefix block $C_{\text{KV}}^{(0)}$ at different random column queries, the prover leaks linear combinations of $C_{\text{KV}}^{(0)}$'s rows — exceeding `kvMaskRowsPerBlock = 64` and breaking weight hiding!
  - **Fix:** Either (a) refresh/re-blind $C_{\text{KV}}^{(0)}$ every `kvMaskRowsPerBlock / q` sessions (just like FlashProve's Leaf-Table rotation every `688,127` batches), or (b) allocate a larger blinding budget (e.g., `kvMaskRowsPerBlock = 2048`) specifically for long-lived shared prefix blocks. Explicitly formalizing this **shared-prefix blinding budget** in `BlindingBudget` is a great security catch!
- **Verdict:** **Tier 1** (Massive real-world agent ROI, near-zero implementation/Lean cost, and uncovers a genuine multi-session blinding-budget subtlety).

---

### 4.2 Pipelined / Speculative Proving During Tool-Call Wall-Clock Latency

- **Mechanism:** In real tool-calling agents, Turn $t$ emits a tool call $Y^{(t)}$, and then the system waits **0.5 s to 10+ s** of wall-clock time for the external tool (web search, database query, API, sandboxed code execution) to return $U^{(t+1)}$. Meanwhile, the prover GPU sits completely idle!
  
  Split Turn $t$'s prover work into **critical-path** (must finish before the tool call executes, if pre-action gated) vs. **background-pipelined** (can run *during* tool execution):
  1. **For read-only / non-destructive tool calls** (e.g., web search, `grep`, `read_file`): launch the tool call optimistically as soon as $Y^{(t)}$ is generated, and run Turn $t$'s *entire* proof (`proveTurn`, including `commitKVBlock` RS encoding + Merkle tree + First Chain) in parallel with the tool's network/I/O latency!
  2. **For gated / destructive tool calls** (where Turn $t$'s proof must verify *before* the tool executes): once Turn $t$'s proof is sent to Bob, while Bob verifies and the tool executes, Alice pre-generates Turn $t+1$'s random blinding rows (`deriveBlindingE`), column salts (`deriveColSalt`), and — on `1× H100` 400B — **pre-streams the first chunks of the 232 GB weight table over PCIe** (overlapping PCIe transfer with tool wall-clock time!).
- **Target bottleneck:** End-to-end user-perceived agent latency across all regimes; directly hides `1× H100` PCIe streaming (`51.75 s` can be partially overlapped with long tool calls or multi-second human/API waits) and hides 100% of 8B (`~0.5–1 s/turn`) and 70B (`~1.5–2 s/turn`) proving time behind typical 2–5 s tool calls.
- **Expected gain & regime:**
  - **8B & 70B (`1× H100`):** Perceived proving latency drops to **~0 s** on read-only tool turns (fully hidden behind 1–3 s tool I/O).
  - **400B (`8× H100`, `B = 24`):** `~1.0 s/turn` proving time is fully hidden behind tool I/O.
  - **Zero change to total GPU compute** (pure wall-clock latency hiding).
- **FlashProve / Lean 4 compatibility:** **100% compatible.** Purely a prover scheduling/systems optimization; zero changes to the verifier, proof format, or soundness theorems.
- **Hidden costs / failure modes:** On *gated* destructive turns, you cannot overlap Turn $t$'s proof with Turn $t$'s tool call (by definition, verification must precede execution). You can only overlap Turn $t$'s *post-verification* preparation for Turn $t+1$.
- **Verdict:** **Tier 1** (Zero cryptographic/Lean risk, huge practical latency impact for live agents, easy to model as a scheduling row in `CostModel.lean`).

---

### 4.3 Sliding-Window / Attention-Sink KV Pruning for 100+ Turn Agents

- **Mechanism:** Even with incremental KV caching, total causal attention work scales as $O(N^2 c^2)$ (`incrementalAttnOps` in `CostModel.lean:232`). At $N = 100, c = 128$ ($T = 12,800$ tokens), cross-turn attention sumcheck begins to rival or exceed full-layer FFN trace work on 8B/70B (and exceeds `positions = 8192`).
  
  Adopt **StreamingLLM / Attention-Sink + Sliding-Window Attention** (keeping the first $s_0$ sink tokens, e.g., $s_0 = 4$ or Turn 0's system prompt, plus the most recent $W$ tokens, e.g., $W = 4096$). In our protocol, this is a **pure eviction of old roots** from `SessionState.kvBlocks`: once a past KV block falls outside the sliding window, both Alice and Bob simply drop its 32-byte root from `SessionState.kvBlocks`!
- **Target bottleneck:** $O(N^2 c^2)$ causal attention sumcheck (`attnOps`) and `pastBlockCount` growth in very long-horizon agents ($N \ge 50\text{--}200$).
- **Expected gain & regime:**
  - Reduces total $N$-turn attention work from $O(N^2 c^2)$ to **$O(N \cdot c \cdot W)$** (strictly linear in $N$!).
  - Bounds active KV blocks to $O(W / c)$ (or $O(\log(W/c))$ with LSM compaction) and bounds prover warm KV RAM to a fixed constant regardless of session length.
  - **No gain** for short sessions ($N \cdot c \le W$).
- **FlashProve / Lean 4 compatibility:** **High.** Requires a 20-line sliding-window variant of `attendHead` in `IntegerModel` (or `KVProve/Incremental.lean`) and dropping expired entries from `SessionState.kvBlocks`. Soundness holds automatically since the verifier deterministically knows which blocks are evicted.
- **Hidden costs / failure modes:** Changes model semantics (no longer equivalent to full-context `IntegerTransformer.model` beyond $W$ tokens — only equivalent to sliding-window attention, e.g., Mistral / Gemma-2 local-attention layers). Notably, **Llama-4 Maverick and Gemma-2 already use interleaved local/sliding-window attention layers!** For those native local-attention layers, pruning old KV blocks preserves **exact** bit-for-bit model equivalence!
- **Verdict:** **Tier 2** (Especially sharp if framed around **native local-attention layers** in hybrid architectures like Llama-4 / Gemma-2, where pruning is 100% lossless!).

---

### 4.4 Speculative Decoding + Multi-Token Burst Verification in ZK

- **Mechanism:** Standard autoregressive LLM serving decodes 1 token at a time, which would force $c = 1$ per turn if verified token-by-token (catastrophic RS padding + blinding overhead: `65` committed rows for `1` real token!). However, **ZK verification of a transformer forward pass is naturally parallel across tokens** — just like prefill or speculative decoding's target-model verification pass!
  
  In an agent turn, Alice generates the entire response $Y^{(t)}$ (e.g., $c = 64\text{--}256$ tokens) — either autoregressively or via speculative decoding with a fast draft model — and proves the **entire chunk $U^{(t)} \mathbin{\|} Y^{(t)}$ in a single parallel forward-pass proof** (which our protocol already does!). Going one step further for **streaming interactive chat** (where the user wants live verified tokens every ~16–32 tokens rather than waiting for a 256-token turn): Alice runs a draft model to produce a speculative burst of $k = 16\text{--}32$ tokens, runs one target-model verification forward pass, and proves that $k$-token burst in one `proveTurn` call.
- **Target bottleneck:** Short-chunk RS padding/blinding overhead and streaming latency when users want sub-turn verification granularity.
- **Expected gain & regime:**
  - Proving a $k = 32$-token burst vs. 32 single-token proofs gives **~20×–30×** reduction in weight openings and KV blinding overhead (`32 × 65 = 2,080` KV rows → `96` KV rows).
  - Note: For **turn-level** agent proving (`c = 64..256`), our protocol *already* captures 100% of this parallelism — speculative decoding only helps *inference* speed on Alice's side, not proving speed, because the ZK prover never needs to prove the draft model (it only proves the target model's verification pass on the accepted tokens!).
- **FlashProve / Lean 4 compatibility:** **100% compatible.** Zero protocol changes — the draft model is completely untrusted and invisible to the ZK proof.
- **Hidden costs / failure modes:** If a speculative burst has rejected draft tokens, those rejected tokens must be discarded before proving (or masked out), so only accepted tokens enter `Turn.modelOutput`.
- **Verdict:** **Tier 3 (as a ZK optimization — already subsumed by our chunked `Turn` design)**; worth 1 paragraph in the paper clarifying why draft-model speculative decoding is *free* to pair with our prover (zero extra constraints).

---

## 5. Cluster 5 — Verifier-Side & Formal-Verification-Friendly Optimizations (Lean 4 Lens)

### 5.1 Making the Verified Lean 4 Verifier Concretely Faster

In `kv-prove/`, our executable verifier runs directly as compiled Lean 4 code using `OnBytes.F` (Goldilocks $p = 2^{64} - 2^{32} + 1$), `OnBytes.E` (cubic extension), and `Fmt.blake2bF`. Four concrete optimizations speed up the verified Lean 4 verifier without adding Mathlib or proof burden:

1. **Base-field (`F`) storage & evaluation before extension-field (`E`) folding:**
   - Currently [KVCommit.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/KVCommit.lean#L187) stores KV entries as `Array E` (24 bytes/element, 3 `F` limbs) even though clamped 12-bit $(K, V)$ values are **base-field elements in `F`** (8 bytes/element, or even 2 bytes packed!).
   - **Gain:** Storing `blockCols` in `F` (8 B) instead of `E` (24 B) immediately cuts `FoldedColOpening` proof size and BLAKE2b leaf-hashing bytes by **3×**, and cuts `evalMLE` / linear-combination multiplications by **~3×** (since `F × E` costs 3 `F`-muls instead of `E × E`'s 6–9 `F`-muls).
2. **Coarse-grained Fiat–Shamir transcript absorption:**
   - Currently `absorbFoldedStatement` ([KVCommit.lean:79](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/KVCommit.lean#L79-L87)) calls `blake2bHash` **3 times per past block** (`kv.root`, `kv.row`, `kv.eval`) plus once per coordinate of `r`. Buffering all statement bytes into one `ByteArray` and calling `Fmt.blake2bF` **once** per round cuts transcript hash invocations by **10×–50×**.
3. **Cross-head/layer sumcheck batching (Idea 2.3):** Cuts verifier sumcheck loops and transcript squeezes from $L \cdot H$ to $1$ (or $L$).
4. **LSM-tree KV compaction (Idea 2.1) + Merkle multiproofs (Idea 2.3):** Cuts verifier Merkle-path BLAKE2b calls from $O(q \cdot t \cdot \log W)$ to $O(q \cdot \log t \cdot \log(W/q))$.

- **FlashProve / Lean 4 compatibility:** **100% compatible.** All four stay in Mathlib-free Lean 4 and preserve identical soundness statements in Milestone 4.
- **Verdict:** **Tier 1** (Especially #1 `F`-native KV leaves — 3× smaller KV openings and 3× faster leaf hashing for ~20 lines of Lean!).

---

### 5.2 Brutally Honest Formalization Cost Audit (What Helps vs. Hurts Lean 4)

Our Milestone 4 soundness layer (`kv-prove-soundness/`) derives all its leverage from **reusing** six already-proved FlashProve modules (`Alg.SumCheck`, `Alg.Lookup`, `Cb.BCHKS46At` / `Cb.BCHKS46RowsAt`, `Hash.MerklePure`, `fold_chain`, `cmsRA_binding_at`). Here is the honest Lean 4 formalization cost of each cryptographic direction:

| Optimization Family | Reuses FlashProve `.olean` Proofs? | Est. New Lean 4 Proof Burden | Verdict for 3-Month Solo Project |
|---|---|---|---|
| **Base-field `F` KV leaves, buffered Fiat–Shamir, QKV/GateUp fusion, Radix prefix sharing, `temporalBatch k`** | **100%** (`Alg.SumCheck`, `Cb.BCHKS46RowsAt`, `cmsRA_binding_at`) | **< 1 week** (50–200 LOC each) | **Do now** |
| **LSM-tree KV compaction + Cross-head sumcheck batching + Merkle multiproofs** | **~95%** (`Cb.BCHKS46RowsAt`, `Hash.MerklePure`, `Alg.SumCheck`) | **1–2 weeks** (200–400 LOC) | **Do now** |
| **Sparse MoE expert-selective sub-tables** | **~90%** (`cmsRA_binding_at` + Merkle inclusion) | **1–2 weeks** (plus privacy caveat) | **CostModel + design section** |
| **LogUp-GKR / Shout decomposed lookups** | **~75%** (`Alg.SumCheck`, `Alg.Lookup`) | **3–6 weeks** (new GKR/Shout soundness lemmas) | **Follow-up / stretch** |
| **WHIR / STIR / BaseFold PCS** | **0%** (replaces `Cb.BCHKS46At` entirely) | **6–12+ months** (constrained RS list decoding) | **Do not attempt** |
| **LatticeFold+ / Neo (MSIS Ajtai folding)** | **0%** (replaces hash PCS + adds lattice hardness) | **9–18+ months** (MSIS, norm bounds, ring modules) | **Do not attempt** |
| **KZG / HyperNova / ProtoStar (elliptic curves)** | **0%** (breaks post-quantum transparency & Lean stack) | **12+ months** (pairings, AGM/EC formalization) | **Do not attempt** |

---

## 6. Comparison Matrix

| # | Optimization Idea | Target Bottleneck (`CostModel.lean`) | Expected Gain & Regime | Lean 4 / FlashProve Fit | Hidden Cost / Risk | Tier |
|---|---|---|---|---|---|---|
| **1.1** | Sparse MoE active-expert opening | 400B weight open (`51.75 s` / `3.48 s`) | **5×–12×** weight open at `B=1, c≤16` (1× at `B=24`) | High (hash-based) | **Leaks router expert indices** | **Tier 2** |
| **1.2a** | Hash-based `temporalBatch k` | 400B weight open (`B=1`) | **5.0×–9.25×** (`k=5..10`) | **100%** (in `Protocol.lean`) | Optimistic soundness on turns `< k` | **Tier 1** |
| **1.2b** | LatticeFold+ / Neo folding | 400B weight open | Constant accumulator; still needs decider before gate | **Very Low** (MSIS in Lean) | 9–18 mo formalization | **Tier 3** |
| **1.3** | QKV & Gate/Up MatMul fusion (RLC) | 8B/70B trace + First Chain bytes | **43% fewer** MatMul sumchecks; ~10–15% prover | **100%** (`Alg.SumCheck`) | None (with RLC, zero padding waste) | **Tier 1** |
| **2.1** | LSM-tree (Bentley–Saxe) KV compaction | `KVCommit.lean`'s $O(t)$ openings | **$O(t) \to O(\log t)$** KV opening bytes & verifier hashes (**15×–33×** at $t=100$) | **Very High** (`BCHKS46RowsAt`) | Power-of-2 carry spikes (tiny) | **Tier 1** |
| **2.2** | WHIR / STIR / BaseFold PCS | Proof size (`18.78 MB`) & verifier | **10×–100×** smaller proofs; ~0.5 ms verifier | **Low** (replaces `BCHKS46At`) | 6–12 mo Lean formalization | **Tier 3** |
| **2.3** | Cross-head/layer batching + Merkle multiproofs | `crossAttnSumcheckBytes`, verifier time | **$L \times$** smaller attn sumcheck; **30–50%** smaller Merkle proofs | **Very High** | Layer-batching holds 1-pass state | **Tier 1** |
| **2.4** | DeepSeek-V3 MLA latent KV cache | KV commitment size & width | **3.55×** smaller KV vs. GQA-8; 1 latent vs. K+V | Medium (new model layer) | Absorbed-MLA integer rounding | **Tier 2** |
| **3.1** | Twist / offline memory checking for KV | Past-KV openings | **Zero / negative** for live turns | Low (breaks live finality) | **Fiat–Shamir $\gamma$-reuse breaks soundness** | **Tier 3** |
| **3.2** | LogUp-GKR & Shout (16-bit tables) | 8B/70B trace/RS/Merkle at small $c$ | **1.25×–1.4×** First Chain prover on 8B/70B | Medium-High (`Alg.SumCheck`) | Extra GKR sumcheck rounds | **Tier 2** |
| **4.1** | RadixAttention / Prefix-tree KV sharing | Turn-1 prefill (1K–8K system prompt) | **50–62%** total session work saved; $M\times$ across sessions | **100%** (nearly free) | **Shared-prefix blinding exhaustion** | **Tier 1** |
| **4.2** | Pipelined proving during tool I/O | End-to-end agent wall-clock latency | **~0 s** perceived latency on 8B/70B read-only turns | **100%** (pure scheduling) | Cannot hide latency on gated writes | **Tier 1** |
| **4.3** | Sliding-window / attention-sink pruning | $O(N^2 c^2)$ attention at $N \ge 50$ | **$O(N^2) \to O(N \cdot W)$** attention | High | Exact only on native local-attn layers | **Tier 2** |
| **4.4** | Speculative decoding + burst ZK verify | Sub-turn streaming granularity | Free to pair; already subsumed by chunked `Turn` | **100%** | Discard rejected draft tokens | **Tier 3** |
| **5.1** | `F`-native KV leaves + buffered FS | Lean verifier speed & KV proof bytes | **3×** smaller KV openings & leaf hashes; **10×–50×** fewer FS hashes | **100%** (20–50 LOC) | None | **Tier 1** |

---

## 7. Top 5 Recommended Angles of Attack (Ranked by ROI for a 3-Month Solo Research Project)

1. **Bentley–Saxe (LSM-Tree) Hierarchical KV Compaction + `F`-Native KV Leaves (Ideas 2.1 + 5.1)**
   - **Why #1:** Directly eliminates the real $O(t)$ opening bug we found in [KVCommit.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3a/kv-prove/KVProve/KVCommit.lean#L55-L63), turning it into a genuine, machine-checked $O(\log t)$ theorem in both proof size and verifier Merkle hashes — while switching `blockCols` from `E` (24 B) to `F` (8 B) gives an immediate **3×** constant-factor cut in KV opening bytes and BLAKE2b hashing. Minimal Lean proof burden (~200 LOC, reuses `Cb.BCHKS46RowsAt`).
2. **RadixAttention / Prefix-Tree Committed KV Sharing + Shared-Prefix Blinding Budget (Idea 4.1)**
   - **Why #2:** Highest real-world agent impact per line of code. System prompts and tool definitions are 1K–8K tokens in almost every agent; reusing a single verified `C_KV^(0)` cuts total session work by >50% and unlocks branching/forking agents for free. Explicitly formalizing the **multi-session blinding rotation budget** on shared prefixes turns a systems trick into a genuine cryptographic contribution.
3. **Cross-Head/Layer Attention Sumcheck Batching + QKV/Gate-Up MatMul Fusion (Ideas 2.3 + 1.3)**
   - **Why #3:** Directly accelerates Milestone 3b (`LayerProof.lean`) and the verified Lean verifier. Folding $H$ heads per layer (or all $L \cdot H$) into 1 attention sumcheck and fusing $(W_q, W_k, W_v)$ and $(W_{\text{gate}}, W_{\text{up}})$ via random linear combinations cuts MatMul sumchecks by 43% and attention sumchecks by $L \cdot H \times$, using only `Alg.SumCheck` + Schwartz–Zippel.
4. **Formalized `temporalBatch k` + Tool-Call Pipelining in `CostModel.lean` & Milestone 4 (Ideas 1.2a + 4.2)**
   - **Why #4:** This is the **only** FlashProve-native way to break the 400B `B = 1` weight-opening wall (`51.75 s` PCIe / `3.48 s` VRAM → **5.0×–9.25×** speedup) without a 12-month lattice/WHIR rewrite. Pairing `temporalBatch k`'s delayed-settlement soundness theorem in Milestone 4 with a tool-latency overlap analysis gives a complete, honest systems story across both VRAM-resident (8B/70B/8×H100) and PCIe-streamed (1×H100) regimes.
5. **Theoretical Sharpness & Architectural Stretch (for Technical Report / CostModel):**
   - Include **(a)** the **Twist / LogUp $\gamma$-reuse impossibility note** (Idea 3.1: why offline memory checking cannot replace binding KV commitments under live per-turn finality without homomorphic multiset hashes), **(b)** a **Sparse MoE active-expert opening** analysis with its router-privacy trade-off (Idea 1.1), and **(c)** a **DeepSeek-V3 MLA vs. GQA** comparison row in `CostModel.lean` (Idea 2.4). All three require zero risky crypto rewrites while substantially raising the intellectual depth of the final report.
