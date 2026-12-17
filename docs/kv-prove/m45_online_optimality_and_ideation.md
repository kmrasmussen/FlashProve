# Milestone 4.5-0: Online-vs-Offline Optimality Analysis & Post-3.3/4.4 Verified Optimization Ideation

> [!IMPORTANT]
> **Bottom Line:** Under **Online / Sequential Live-Gating** in a hash-only transparent PCS (without recursive IVC/SNARKs), our locked Milestone 3.3 / 4.4 protocol already matches the non-ZK lower bound on **trace work** ($\Theta(Nc)$) and **causal attention** ($\Theta(N^2 c^2)$), and hits the hash-only Pareto frontier on **per-turn KV roots** ($O(\log t)$). However, three genuine **Online-Asymptotic Wins** remain wide open — **Event-Driven Irreversible-Barrier Weight Batching** ($\Theta(N) \to \Theta(m)$ weight openings; **8.65×** wall-clock win on `400B 1×H100` and **3.34×** on `400B 8×H100`), **Explicit LSM Re-Blinding** ($\Theta(N^2 q/k) \to O(1)$ mask ratio for unbounded $N \to \infty$), and **Cross-Layer Batched Sumchecks & Trace Openings** ($O(L \log d) \to O(\log d)$ rounds & NVLink barriers; **$L\times$** verifier/barrier reduction, **~10%** wall-clock win on `400B 8×H100 B=24`) — plus one high-ROI systems win (**Shared KV Prefix $C_{\text{KV}}^{(0)}$ with Cross-Session Mask Rotation**, **~2.5×** on `8B`/`70B` agentic workloads).

---

## 1. Locked Baseline Snapshot (Post-3.3 Roofline & Post-4.4 Asymptotics)

Anchored directly to [Asymptotics.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m4-4/kv-prove/KVProve/Asymptotics.lean), [CostModel.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m3-3/kv-prove/KVProve/CostModel.lean), `kv-cost-report` Sections 8–9, and [flashprove_security_parity_audit.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/flashprove_security_parity_audit.md):

### 1.1 Layer 2 Roofline Bottleneck Map (`ProverConfig.m32FullZK`, $N = 10, c = 128, q = 128$)

| Regime | Total Wall (s) | `rsEncode` (s) | `merkleHash` (s) | `sumcheck` (s) | `weightOpen` (s) | `kvOpen` (s) | `NVLink+Sync` (s) | Dominant Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama-3.1 8B (`1× H100`, `B=1`)** | **5.45 s** (4.92×) | 1.68 (29%) | 1.63 (28%) | 1.39 (26%) | 0.75 (14%) | 0.00 | 0.00 | **`compute`** (3-way RS/Merkle/SC split; HBM3 = 0.66 s) |
| **Llama-3.1 70B (`1× H100`, `B=1`)** | **28.62 s** (4.67×) | 8.11 (28%) | 7.87 (27%) | 6.88 (24%) | 5.70 (20%) | 0.00 | 0.00 | **`compute`** (HBM3 = 3.78 s) |
| **Maverick 400B (`1× H100`, `B=1`)** | **526.63 s** (1.08×) | 3.31 (0.6%) | 3.21 (0.6%) | 2.62 (0.5%) | **517.47 (98.2%)** | 0.00 | 0.00 | **`pcie`** (232 GB streamed over 64 GB/s PCIe Gen5) |
| **Maverick 400B (`8× H100`, `B=1`)** | **5.74 s** (1.92×) | 0.41 (7%) | 0.40 (7%) | 0.45 (8%) | **4.47 (78%)** | 0.01 | 0.27 (5%) | **`compute`** (`weightOpen` dominates; `kvOpen` is `nvlink_sync`) |
| **Maverick 400B (`8× H100`, `B=24`)** | **1.46 s** (4.61×) | 0.41 (28%) | 0.40 (27%) | 0.45 (31%) | 0.19 (13%) | 0.01 | **0.16 (11%)** | **`compute`** (`NVLink+Sync` is 11% of total wall-clock!) |

*(Note: `sumcheck` reflects the 18% RLC MatMul fusion reduction applied in `evalAblationRow`; `kvOpen` is `<0.01 s` across all single-GPU regimes.)*

### 1.2 Mandatory 3-Pillar Security-Parity Invariants (Non-Negotiable)

Every Milestone 4.5 optimization MUST strictly preserve all three FlashProve pillars:
1. **Soundness & Binding:** RS distance amplification (`blowup = 4`) + padded OOD samples + folded-row proximity checks (`BCHKS46RowsAt`, `cmsRA_binding_at`), with zero distance-1 unencoded openings.
2. **Completeness:** Exact `CompleteOn` for all well-formed `CanServe` multi-turn sessions.
3. **Zero-Knowledge / Hiding:** `0` bytes of clear intermediate activations/logits/MoE routing, RS mask codes hiding every opened column ($b \le r$), blinded Sumchecks (`SC.Prover.masked_sc_on`), blinded LogUp, enforced query-budget counters, and `refusedHandsOutNoProof` (empty proof on refusal).

---

## 2. Online (Sequential Live-Gating) vs. Offline (One-Shot) Optimality Analysis

We separate two fundamentally distinct optimality benchmarks:
- **Offline (One-Shot) Optimality:** Prover sees all $N$ turns ($T = Nc$ tokens) at once and emits one proof at the end ($\Theta(Nc)$ trace, $\Theta(N^2 c^2)$ attention, $\Theta(1)$ weight opening, $O(\log(Nc))$ proof bytes).
- **Online / Sequential (Live-Gating) Optimality:** At Turn $t$, external input $x_t$ arrives *only after* $y_{t-1}$ is committed, and Bob **must** receive a sound, zero-knowledge verdict on Turn $t$ *before* Turn $t$'s irreversible action executes.

### 2.1 Gap A — Weight Openings: $\Theta(N)$ vs. $\Theta(1)$ (and the $\Theta(m)$ Barrier Breakthrough)

| Setting | Lower Bound | Achievable in Hash-Only ZK-RS | Verdict |
|---|---|---|---|
| **Offline One-Shot** | $\Omega(1)$ | $\Theta(1)$ | Matched |
| **Online Every-Turn Live Gating** | **$\Omega(N)$** | $\Theta(N)$ | **Inherent Online Lower Bound** (hash-only, no IVC) |
| **Online Barrier-Parameterized ($m \ll N$ irreversible turns)** | **$\Omega(m)$** | **$\Theta(m)$** via Event-Driven Barrier Batching | **Genuine Online-Asymptotic Win!** |

- **Why $\Omega(N)$ is inherent under every-turn live gating (without IVC):** Because our PCS is hash-only (transparent RS + Merkle, not additively homomorphic like KZG/IPA and without recursive SNARK/IVC verification), Bob cannot verify a deferred linear weight claim at Turn $t$ without opening $C_M$ at Turn $t$. Deferring the opening to Turn $t' > t$ allows a cheating prover to fabricate arbitrary weight evaluations at Turn $t$ and pass Turn $t$'s live gate.
- **How Event-Driven Irreversible-Barrier Batching achieves $\Theta(m)$ cleanly under FlashProve's ZK-RS PCS:**
  - In agentic workflows (search, plan, draft, tool-read, then execute), only $m \ll N$ turns trigger **irreversible** side effects (API mutations, trades, emails, deployments).
  - On **reversible turns**, the prover proves the First Chain ($C_{\text{trace}}^{(t)}$, blinded Sumchecks/LogUp, $C_{\text{KV}}^{(t)}$, cross-turn attention) and appends a 32-byte **deferred weight-evaluation claim** $(r_{\text{row}}^{(t)}, r_{\text{col}}^{(t)}, \hat{w}^{(t)})$ to the running session transcript — **zero weight-table opening**.
  - On an **irreversible barrier turn** $t^*$ (or max safety window $k_{\max}$), the prover folds all $k_j$ pending weight claims via Fiat–Shamir RLC into **one** Shared Chain ZK-RS opening — reusing FlashProve's exact `BatchSeqZk.lean` / `fold_chain` mechanism!
  - **Security & Budget Bonus:** At barrier $t^*$, Bob gets full cryptographic soundness over the entire causal prefix before the irreversible action fires, while consuming **1 leaf-table batch instead of $k_j$** ($N/m\times$ longer leaf-table lifetime).

### 2.2 Gap B — Total Live Proof Bytes: $O(N \log N)$ vs. $\Omega(N)$ Online Lower Bound

- **True Online Lower Bound ($\Omega(N)$):** Any live-gated protocol emitting a sound per-turn verdict must send $\Omega(\lambda)$ bits per turn (`liveTotalProofBytes_ge_linear_in_N` proves $\ge 2{,}188 \cdot N$ bytes in `Asymptotics.lean`).
- **Can we close the remaining $\log N$ factor ($O(\log t)$ active LSM roots $\to O(1)$ per turn)?**
  - **Merkle Mountain Range (MMR) / Root-of-Roots:** **No.** Hashing the $O(\log t)$ LSM roots into one 32-byte super-root only saves $32 \log t$ header bytes; the prover must *still* open $q$ columns from all $O(\log t)$ distinct RS-encoded LSM blocks!
  - **Eager Single-Tree Re-Encoding:** **Trap!** Re-encoding all $t$ past blocks into one RS matrix every turn gives $O(1)$ roots per turn, but blows up prover KV work from $O(N \log N)$ to **$\Theta(N^2)$** — strictly worse!
  - **Concrete Byte Check on 8B–400B:** Under `M3.2b Full ZK` (`q = 128`, multiproofs, 8B leaves), `kvOpenBytes` at $N = 10$ (`popcount(9) = 2`) is only **1.22 MB** on 8B (~10% of the ~11.7 MB turn proof), and at $N = 65$ (`popcount(64) = 1`) it is **0.64 MB / 1.59 MB / 0.96 MB** on 8B / 70B / 400B. On Layer 2 Roofline, `kvOpen` is **0.00 s** on 1×H100 and **0.01 s** on 8×H100.
- **Verdict:** $O(\log t)$ roots per turn ($O(N \log N)$ total KV bytes + $O(N \log N)$ total KV rebuild work) is the **hash-only Bentley–Saxe Pareto optimum**. **Do NOT chase $O(1)$ roots via eager compaction or MMR.**

### 2.3 Gap C — Repeated-Opening KV Mask Budget ($r_{\text{KV}} = (N - 1) q$) & Explicit LSM Re-Blinding

- **The Hidden Asymptotic Failure of Static Masking:** Without re-blinding, Turn 1's KV block requires $r_{\text{KV}} = (N - 1) q$ mask symbols per RS row. Two fatal consequences in the **unbounded online model**:
  1. You **must** cap the maximum session length $N_{\max}$ at Turn 1 (breaking true unbounded streaming).
  2. Even on wide rows ($k = 65{,}536, q = 128$), `ZKMask%` hits **12.5%** at $N = 65$ (Section 9b of `kv-cost-report`), **100%** (2× blowup) at $N = 513$, and **$\Theta(N q / k)$** asymptotically — pushing total KV-block RS work to **$\Theta(N^2 q / k)$**!
- **Explicit LSM Re-Blinding (Genuine Online-Asymptotic Win):**
  - Every binary LSM merge of two level-$\ell$ blocks into a level-$(\ell+1)$ block encodes the merged block with **brand-new uniform RS randomness** and proves consistency via a blinded Link-style folded-row check (`Ior/LinkVMasked.lean`).
  - A level-$\ell$ block lives for **at most $2^\ell$ turns** before merging and retiring forever $\implies$ needs only $r_\ell = 2^\ell \cdot q$ mask symbols while carrying $2^\ell \cdot D_0$ data elements.
  - **Result:** With level-scaled row width $k_\ell \propto 2^\ell$ (or periodic top-level re-blinding at cap $\ell_{\max}$ where $2^{\ell_{\max}} q \le 0.05 k$), the **mask-to-data ratio stays $O(1)$ ($\le 2\text{--}5\%$) for arbitrarily large $N \to \infty$**, dropping total mask symbols from $\Theta(N^2 q)$ to $O(N q \log N)$ and removing the $N_{\max}$ session cap permanently!

### 2.4 Newly Discovered Gaps (Exposed Only After ZK-RS Trace PCS + Layer 2 Roofline Landed)

| Gap | Where Exposed | Exact Mechanism & Impact |
|---|---|---|
| **Gap D — Per-Layer Sequential Sumcheck & NVLink Sync Barriers ($O(N L \log d)$)** | `CostModel.lean` L1290–1319 & Section 8(b) `8× H100` | `scSyncRounds = N * L * 20` pays 15 µs NVLink all-reduce **per layer** (`0.14 s` = 26% of `sumcheck` on `8×H100 B=1`; `0.16 s` = **11% of total wall-clock** on `8×H100 B=24`). Cross-layer RLC batching collapses rounds & barriers by **$L\times$ ($32\times\text{--}80\times$)**! |
| **Gap E — Trace PCS Opening Multiplicity ($14 L + 4$ slices/turn)** | `Asymptotics.lean` L435 (`tracePCS_log_upper_bound`) | Opening $14 L + 4$ slices individually costs $O(L \log(L c d))$ bytes & verifier hashes. Batching same-point/cross-layer openings into a single RLC claim collapses this to $O(\log(L c d) + L)$ (~15–25% proof-size drop, $L\times$ verifier speedup). |
| **Gap F — Compute-Bound 3-Way Split on VRAM-Resident `8B` / `70B`** | `kv-cost-report` Section 8(b) | On `8B` and `70B`, `rsEncode` (29%), `merkleHash` (28%), and `sumcheck` (26%) are all **compute-bound** with 8.7× HBM3 headroom. Only reducing committed trace elements (e.g., **Shared KV Prefix $C_{\text{KV}}^{(0)}$** for system prompts) moves the needle on `8B`/`70B`! |
| **Gap G — Long-Horizon GPU VRAM Footprint of Active LSM Blocks** | `CompactedKVState` memory model | Active LSM blocks hold $4 \cdot t \cdot D_0$ RS elements (~16 GB at $T = 2{,}560$ on 400B). Offloading cold top-level LSM blocks to host RAM (only $q = 128$ columns opened/turn) keeps GPU KV VRAM $O(1)$ in $N$. |

---

## 3. Master Candidate Optimization Ranking (Golden Chain Rule)

Every candidate is evaluated across **Asymptotic Class**, **Layer 1**, **Layer 2 Roofline (`8B`, `70B`, `400B 1×H100`, `400B 8×H100`)**, and **3-Pillar Security Parity**.

### 3.1 Comparative Matrix

| Rank | Candidate Optimization | Classification | Layer 1 Impact | Layer 2 Roofline Impact (`N=10, c=128, B=1`) | 3-Pillar Security Parity |
|---:|---|---|---|---|---|
| **1** | **Event-Driven Irreversible-Barrier Batching** (`eventDrivenBatch` + executable `temporalBatch k`) | **Online-Asymptotic Win** ($\Theta(N) \to \Theta(m)$ barriers; $k\times$ for fixed $k$) | Weight openings $N \to m$; Shared Chain bytes $N/m\times$ smaller; leaf-table lifetime $N/m\times$ longer | **`400B 1×H100`:** `526.6s → 112.6s` (`m=2`, **4.7×**) / `60.9s` (`m=1`, **8.65×**)<br>**`400B 8×H100`:** `5.74s → 2.16s` (`m=2`, **2.66×**) / `1.72s` (`m=1`, **3.34×**)<br>**`70B`:** `28.6s → 23.5s` (**1.22×**)<br>**`8B`:** `5.45s → 4.77s` (**1.14×**) | **PASS** — Reuses FlashProve `BatchSeqZk` RLC folding; verifier enforces no irreversible action before barrier clears. |
| **2** | **Explicit LSM Re-Blinding on Merges** (level-scaled mask budget + Link check) | **Online-Asymptotic Win** ($\Theta(N^2 q/k) \to O(1)$ mask ratio; unbounded $N \to \infty$) | Drops `ZKMask%` at $N=65$ from `12.5% → ~1–2%` (and at $N=513$ from `100% → ~2%`); eliminates $N_{\max}$ hard cap | Short $N=10$: `<0.2%` delta across all 4 regimes.<br>Long $N \ge 200$: prevents 2×–5× KV-block RS/Merkle blowup on `8B`/`70B`/`400B`. | **PASS (Required for unbounded ZK)** — Instantiates `MaskLink.OK` (`Ior/LinkVMasked.lean`) on every LSM merge with fresh uniform RS mask. |
| **3** | **Cross-Layer Batched Sumchecks & Trace/KV Openings** *(Newly Discovered)* | **Online-Asymptotic Win in Depth $L$** ($O(L \log d) \to O(\log d)$ rounds & NVLink barriers) | **$L\times$ ($32\times\text{--}80\times$)** fewer Sumcheck rounds & verifier work; **~15–25%** smaller turn proofs (~1.5–4.5 MB/turn saved) | **`400B 8×H100 B=24`:** `1.46s → ~1.31s` (**~10% win**, cuts NVLink sync `0.16s → 0.01s`)<br>**`400B 8×H100 B=1`:** `sumcheck` **-25%** (~8% total when combined with Rank 1)<br>**`8B` / `70B`:** ~2–5% compute win + **$L\times$ verifier speedup** | **PASS** — Schwartz–Zippel RLC ($\le (L-1)/|E| \approx 2^{-185}$) + 1 shared blinded mask polynomial (`masked_sc_on`). |
| **4** | **Shared KV Prefix $C_{\text{KV}}^{(0)}$ with Cross-Session Mask Rotation** | **Constant-Factor Win in $N$** (Asymptotic $\Theta(S \cdot T_0) \to \Theta(T_0)$ across $S$ sessions) | Eliminates 100% of $T_0$-token prefill trace, attention, and prefill weight opening on $S-1$ sessions; $+1$ active KV root | For $T_0 = 2{,}048$ system prompt + $N=10, c=128$:<br>**`8B`:** **~2.5×** session wall-clock win<br>**`70B`:** **~2.4×** session wall-clock win<br>**`400B 8×H100`:** **~1.8×**<br>**`400B 1×H100`:** **-51.75 s** per session (**~2.0×** with `m=1`) | **PASS WITH GUARD** — Must use Anchor→Leaf prefix mask rotation or enforced `prefixQueryBudget` counter so $S$ sessions never exhaust $r_0$. |
| **5** | **Buffered Fiat–Shamir Transcript Absorption** | **Constant-Factor Win** (fewer BLAKE2b permutations; same absorbed bytes) | **0** proof-byte reduction; **0** Sumcheck/weight-opening reduction; ~2–5× fewer transcript BLAKE2b calls | **`<0.1%` (~0.00 s)** across all 4 GPU regimes (`8B`, `70B`, `400B 1×/8×H100`). ~10–20% faster on tiny CPU testbed (`kv-prove-cli`). | **PASS WITH GUARD** — Requires canonical length-prefixed framing (`tag \|\| len \|\| payload`) to preserve ROM injectivity. |
| **✗** | **Eager Single-Tree KV Compaction / MMR Root-of-Roots** *(Gap B)* | **Inherent Online Lower Bound (Hash-Only Pareto Frontier)** | MMR saves only $32 \log t$ B (still opens $O(\log t)$ blocks); eager compaction blows up prover KV work to **$\Theta(N^2)$** | Strictly negative ROI (eager compaction regresses `rsEncode` + `merkleHash` quadratically). | N/A — **DO NOT BUILD.** |

---

## 4. Recommended Milestone 4.5 Execution Order (Top 4 by Golden-Chain ROI)

Execute strictly under the **Golden Chain Rule** (executable Lean prover + verifier + exact algebraic counters + Roofline ablation row + zero-`sorry` Lean theorem for every step):

1. **M4.5-1 — Event-Driven Irreversible-Barrier Weight Batching (`eventDrivenBatch` / `temporalBatch k`):**
   - *Why first:* Largest Layer 2 Roofline win in the entire backlog (**8.65×** on `400B 1×H100`, **3.34×** on `400B 8×H100`), turns a Bucket-3 non-optimal gap into a genuine $\Theta(m)$ online-asymptotic win for barrier-sparse agentic sessions, and directly increases leaf-table lifetime by $N/m\times$.
   - *Formal witness:* `eventDrivenBatch_weightOpenings_eq_barriers` ($\Theta(m)$) + barrier soundness (no irreversible action before pending weight-claim RLC clears).
2. **M4.5-2 — Explicit LSM Re-Blinding on Binary Merges:**
   - *Why second:* Closes the only remaining asymptotic ZK-budget flaw (unbounded $N \to \infty$ with $O(1)$ mask-to-data ratio instead of $\Theta(N q / k)$ blowup), bringing Milestone 3.1's `KVCompactionMergeProof` to full 3-pillar FlashProve parity.
   - *Formal witness:* `lsm_reblind_mask_budget_bounded` (`r_level ≤ 2^level * q`, constant mask ratio) + `hidesQueries` preservation across merges.
3. **M4.5-3 — Cross-Layer Batched Sumchecks & Trace/KV Openings:**
   - *Why third:* Genuine $L\times$ asymptotic reduction in Sumcheck rounds, Trace PCS opening proofs, verifier time, and `8× H100` NVLink sync barriers (~10% wall-clock win on `8× H100 B=24`, ~15–25% smaller proofs).
   - *Formal witness:* `crossLayerBatch_sumcheckRounds_div_L` + `roofline_8xH100_commUs_strict_lt` (strict Layer 2 NVLink reduction theorem!).
4. **M4.5-4 — Shared KV Prefix Commitment ($C_{\text{KV}}^{(0)}$) with Cross-Session Mask Rotation:**
   - *Why fourth:* Unlocks **~2.4×–2.5×** session wall-clock speedups on `8B` and `70B` (the only optimization that cuts `rsEncode + merkleHash + sumcheck` on VRAM-resident models for system-prompt-heavy agents!) while enforcing cross-session ZK mask rotation.
   - *Formal witness:* `sharedPrefix_amortizes_prefill_across_sessions` + `prefixBudget_enforced_zk_hiding`.
5. *(Optional / M4.5-5 Hygiene)* **Buffered Fiat–Shamir Transcript Absorption:** Only if desired for `kv-prove-cli` CPU ergonomics; zero Layer 2 GPU impact.
