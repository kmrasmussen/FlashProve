# Phase 6a: FlashProve CUDA Prover Audit & Minimal Incremental KV-Cache Diff Design

> [!IMPORTANT]
> **Key Audit Verdict:**
> 1. **Zero new math/field/sumcheck/hash CUDA kernels are required.** FlashProve's Goldilocks (`gl64`), Reed–Solomon / `EngineGpu`, BLAKE2b tree-hash, Lookup Forest (`Forest`), `SC3` (`a_s3_prep`/`a_s3_run`), `SCD` (`a_scd`/`a_scd_end`), and `LIN` (`HfKeeperUnit`) kernels are **100% reusable verbatim**.
> 2. **Zero Hopper-only PTX (`wgmma` / TMA) exists in the codebase.** Despite `-arch=sm_90a` being hardcoded in [build.sh](file:///home/kasper/zk-inference/FlashProve/prover/build.sh#L617), all tensor-core instructions are standard SM ≥ 80 `mma.sync.aligned.m16n8k32` and SM ≥ 75 `nvcuda::wmma`. Changing `-arch=sm_90a` → `-arch=sm_89` unlocks cheap RTX 4090 / L40S bring-up immediately.
> 3. **Dense Llama-3.1 8B & 70B (`NE = 0`) are natively supported** by `cp_prove` (`mo = NE > 0` in [inputs.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/inputs.cuh#L235-L238)), and both satisfy all `APlan::build()` invariants (`dh = 128`, `G = 8 | H`, `lt >= 6`, `lB >= 4`).

---

## 1. Exact Call Graph of `cp_prove.cu` & Frame Orchestration

### 1.1 End-to-End Execution Pipeline

```mermaid
flowchart TD
    A["cp_prove.cu::main()"] --> B["Prover::run() (service.cuh)"]
    B --> C["read_inputs() / setup_g_forks() / chain_make()"]
    C --> D["Prover::serve() -> prove_the_batch()"]
    D --> E["begin_the_batch_on_a_leaf() (isk.cuh)\nSelects leaf table k, derives batch Coins, starts HfKeeperUnit::leaf_begin()"]
    E --> F["Wave Loop: prove_wave() (wave_order.cuh)\nStreams weights once per -in-step requests"]
    F --> G1["FIRST CHAIN (per request, ChainRun in chain_run.cuh)"]
    G1 --> G2["seat_begins() -> begin_request()\nCommits index-mask oracle, starts ReqProver"]
    G2 --> G3["For g = 0 .. NGr-1: seat_turn(g) -> prove_layer_group(g)"]
    G3 --> L1["Layer Fork G_g (layer_prove.cuh)\ng_commit -> g_product_tests -> g_weight_tables -> g_norm_sums\n-> g_token_sumchecks -> g_stack -> g_gated_products\n-> g_row_passes -> g_fold -> g_walk -> g_equations_and_columns"]
    L1 --> L2["copy_qkv_for_attention(g)\nExtracts Aq, Ak, Av (int16) & Aqa (int8 limbs)"]
    L2 --> A1["Attention Fork A_g (prove_attention_fork -> attn/fork.cuh)\nHd.phase1(Aq, Ak, Av) -> compare_attention_cells()\n-> Hd.prove(tr) [Forest + SC3x7 + SCD + U3 + HiddenTail + hd::close]"]
    A1 --> G4["seat_ends() -> prove_head_fork() -> finish_request()\nCode switch + proximity test -> First Chain Seal -> BatchOpening::put()"]
    G4 --> H["SHARED CHAIN (fold_walk.cuh + batch_opening.h)\nfold_begin() spawns thread -> BatchOpening::open() -> hf_open_lin()\nfold_walks() runs 2 weight passes via HfKeeperUnit"]
    H --> I["SECOND CHAIN (service.cuh::end_the_batch)\nFor each slot: BatchOpening::second(s.part)\nlin_second_prove() + lin_second_tests_prove() -> Stage .proof"]
```

### 1.2 Where Each Protocol Component Lives

| Stage | Primary File & Entry Point | What Runs Here |
|---|---|---|
| **Offline Frame & Soundness Planner** | [cp_frame.cpp](file:///home/kasper/zk-inference/FlashProve/blocks/frame/cp_frame.cpp), [cp_plan.cpp](file:///home/kasper/zk-inference/FlashProve/blocks/numbers/cp_plan.cpp) | Computes code lengths, round errors, hiding budgets (`hiding_conditions.h`), and proof byte sizes from `policy.txt` before any GPU run. `cp_prove` invokes `blk::configure()` inside [chain_frame.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/chain_frame.cuh#L120). |
| **First Chain (Per-Request Transcript)** | [chain_run.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/chain_run.cuh), [chain_frame.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/chain_frame.cuh) | Runs `blk::ReqProver` over `2*NGr + 1` segments (`G_0, A_0, ..., G_{NGr-1}, A_{NGr-1}, H`). Each segment calls `first()` (commits arrays via `CardTables::lay` → `EngineGpu`), `later()` (U3 / range-check tables), and `close()` (folds linear claims into one carried claim). |
| **Layer Sub-Proof `G_g`** | [layer_prove.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/layer_prove.cuh#L33-L554), [layer_setup.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/layer_setup.cuh) | Exact integer forward pass (`K.g.forward(1)`), lookup forest (`forest_prove_graph`), weight row passes (`g_weight_tables`), RMSNorm sums (`g_norm_sums`), token sumcheck (`g_token_sumchecks`), batched inner-product (`g_stack`), SwiGLU gated products (`g_gated_products`), evaluation tables (`g_row_passes`), approximate range check (`g_fold`), and claim merge (`g_walk`, `hd::close`). |
| **Attention Sub-Proof `A_g`** | [layer_prove.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/layer_prove.cuh#L564-L588), [fork.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/fork.cuh), [front.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/front.cuh), [engines.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/engines.cuh) | `AFront::phase1(Aq, Ak, Av)` computes causal scores/softmax/values via `a_forward_all()`, fills matrices `as, ah, ao, bA, qa`, and checks `qa == Aqa`. `AFront::run()` executes Lookup Forest `FO`, degree-3 sumchecks `SC3` (`a_s3_prep`/`a_s3_run` for `Q·K`, `Z·O`, `E·V`, `Q·K[argmax]`, `argmax` bits), varying-degree `SCD` (`a_scd`/`a_scd_end` for argmax gather), `U3` evaluation tables (`a_tables_n`), `HiddenTail`, and `hd::close`. |
| **Shared Chain (`LIN` Weight Opening)** | [fold_walk.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/fold_walk.cuh), [batch_opening.h](file:///home/kasper/zk-inference/FlashProve/prover/prover/batch_opening.h), [hf_keeper.cu](file:///home/kasper/zk-inference/FlashProve/prover/hash_commitment/hf_keeper.cu) | Amortized across up to `-batch B` requests. Runs `hf_open_lin()` on a background thread while the service thread executes `closer->walks()` (= 2) passes over committed weights `W` (Pass 1: folded row `u`; Pass 2: opened Merkle columns against `hcnodes.bin`). |
| **Second Chain (Per-Request Finalization)** | [batch_opening.h](file:///home/kasper/zk-inference/FlashProve/prover/prover/batch_opening.h#L85-L107), [service.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/service.cuh#L399-L400) | Ties each request's pending weight claims and index-mask oracle to the Shared Chain's `Omega` via `lin_second_prove()` + `lin_second_tests_prove()`, attaches the binding-tree Merkle path, and stages `.proof`. |

### 1.3 Exact GPU Buffers Holding `Q`, `K`, `V`, and Border Matrix `qa`

| Buffer | Type & Location | Exact Shape & Layout | Lifecycle |
|---|---|---|---|
| `K.g.b.qa` | `i8*` in `ForkMemory` slab ([layer_prove.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/layer_prove.cuh#L526)) | `2 * Lam * (2*dq + 2*dkv) * NT` bytes. Balanced signed byte limbs (`lo + 256*hi`), transposed `[limb][lam][channel][t]` in order: `Q`, `K`, `V`, `O`. | Written by `K.g.forward(1)`, **committed as border matrix `M_qa` (`shr != 0`) at `moment 0` of `G_g`**, and read by `A_g` without re-committing ([chain_frame.cuh](file:///home/kasper/zk-inference/FlashProve/prover/prover/chain_frame.cuh#L99)). |
| `Aq`, `Ak`, `Av` | `i16*` on GPU ([prover.h](file:///home/kasper/zk-inference/FlashProve/prover/prover/prover.h#L396-L398)) | `Aq`: `[Lam][NT][dq]`; `Ak`, `Av`: `[Lam][NT][dkv]` (`dq = H*dh`, `dkv = Gk*dh`). | Populated by `copy_qkv_for_attention(g)` (`k_c2t` from `K.g.qcell`) right before `G_g`'s `hd::close()`, then passed to `Hd.phase1(Aq, Ak, Av)`. |
| `Aqa` | `i8*` on GPU ([prover.h](file:///home/kasper/zk-inference/FlashProve/prover/prover/prover.h#L399)) | Copy of `K.g.b.qa`. | Compared against `A.cell[A_QA]` via `kA_differ` in `compare_attention_cells()` to enforce consistency between `G_g` and `A_g`. |
| `A.cell[A_QA]` | `i8*` on GPU ([front.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/front.cuh#L62)) | Reconstructed by `gf::k_pre_q`, `gf::k_pre_kv`, `gf::k_post_o` ([forward.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/forward.cuh#L192-L246)): `oK = 2*Lam*dq`, `oV = 2*Lam*(dq + dkv)`. | Evaluated by `a_tables_n(nQA, cell[A_QA], ..., phiQA, WQA)` in [front.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/front.cuh#L777) to discharge `SC3`/`SCD` end-value claims on `Q, K, V, O`. |
| `A.kx[f].kf`, `A.n2b`, `A.KC` | `T*` (`Ext`, 24 B/elem) on GPU ([front.cuh](file:///home/kasper/zk-inference/FlashProve/prover/attn/front.cuh#L127-L145)) | `kf`: `[Lam][G][nT][dh]` (tile-folded `K`); `n2b`: `[Lam][G][Tn]` (channel-folded `V`); `KC`: `[Lam][G][Tn]` (channel-folded `K` for `SCD`). | Ephemeral per-attention-fork sumcheck operand buffers built from `Ak`/`Av` on side stream `sxs`. |

---

## 2. Exact Minimal Incremental KV-Cache Diff (~650–900 LOC, 0 New Math Kernels)

### 2.1 Core Architectural Insight

In FlashProve, `qa` is **already a cross-segment border matrix** (`shr != 0`): `G_g` commits to `qa` once, and `A_g` opens linear claims against it. In **Naive Repeated FlashProve**, turn $r$ with $N_{\text{past}} = (r-1)\cdot T_{\text{blk}}$ cached tokens and $T_{\text{new}}$ new tokens re-proves all $T_{\text{ctx}} = N_{\text{past}} + T_{\text{new}}$ tokens through every layer `G_g` ($O(T_{\text{ctx}})$) and full causal attention `A_g` ($O(T_{\text{ctx}}^2)$).

In **Incremental KV-Cache FlashProve**:
- **Layer sub-proof `G_g`** runs **only on the $T_{\text{new}} = 2^{lt_q}$ new tokens** (`NT = T_new`), shrinking all linear projections, norms, RoPE, SwiGLU FFN, lookup forests, and row passes by $T_{\text{ctx}} / T_{\text{new}}$ (up to $20\times$).
- **KV-Cache Persistence (`KVSessionState`):** After `copy_qkv_for_attention(g)` on turn $r$, we persist:
  1. Device `i16` slices `Ak_hist[g][r]` and `Av_hist[g][r]` (for Llama-3.1 8B, 32 layers × `G=8, dh=128`: **128 KB/token** → 2,048 tokens = **256 MB VRAM**; for Llama-3.1 70B, 80 layers: **320 KB/token** → 2,048 tokens = **640 MB VRAM**).
  2. The committed `qa` Merkle root / `blk::TableId` metadata for each past `KVBlock` $b \in \{0, \dots, r-1\}$, so past `K`/`V` evaluation claims in `A_g` bind directly to the previously committed `KVBlock` roots without re-committing or re-proving past layers.
- **Rectangular Attention Sub-Proof `A_g` ($T_q = T_{\text{new}}$ queries vs. $T_{kv} = T_{\text{ctx}}$ keys/values):**
  - Score matrix shrinks from $T_{\text{ctx}} \times T_{\text{ctx}}$ to $T_q \times T_{kv}$ ($O(T_{\text{new}} \cdot T_{\text{ctx}})$ instead of $O(T_{\text{ctx}}^2)$).
  - Every `SC3` (`a_s3_prep`/`a_s3_run`), `SCD` (`a_scd`/`a_scd_end`), Lookup Forest (`FO`), and `a_tables_n` kernel is **reused verbatim** — only the host-side shape parameters (`lt_q`, `lt_kv`, `nT_q`, `nT_kv`) and the `phiQA` block-split evaluation hook change!

### 2.2 Verbatim Reused CUDA Kernels (0 Modifications)

- **Field & Extension Arithmetic:** `prover/field/lazy_gl64.cuh`, `prover/field/transform_groups_gl64.cuh`, `blocks/field/gl64.h`
- **Polynomial Commitment & Hashing:** `prover/engine/engine_gpu.cuh`, `prover/engine/tiled.cuh`, `prover/common/blake2b_f.h`, `blocks/hash/`
- **Weight Commitment & Shared Chain (`LIN`):** `prover/hash_commitment/hf_commit.cu`, `hf_keeper.cu`, `hf_open_lin.h`, `prover/weights_blocks/*`
- **Lookup Forest & Range Check:** `prover/hiding/forest*.cuh`, `prover/hiding/tail*.cuh`, `prover/common/zfold_turned.cuh`
- **Attention Sumcheck Engines:** `prover/attn/engines.cuh` (`a_s3_prep`, `a_s3_run`, `a_scd`, `a_scd_end`, `a_tables_n`), `prover/attn/engines_s3.cuh`, `prover/attn/engines_sums.cuh`
- **Layer Forward & Layer Sub-Proof:** `prover/prover/forward.cuh`, `prover/prover/layer_prove.cuh` (`g_commit` through `g_walk`)

### 2.3 Exact File-by-File Minimal Diff (~650–900 LOC)

| File | Approx. LOC | Exact Functions & Changes |
|---|---|---|
| **NEW** `prover/prover/kv_cache.cuh` | ~180 LOC | Defines `struct KVBlock { i16 *Ak, *Av; i8 *qa_kv_cells; blk::Digest root; size_t tokens; };` and `struct KVSession { int session_id; int turn; size_t cached_tokens; std::vector<std::vector<KVBlock>> blocks; /* [NGr][turn] */ };`. Provides `append_kv_block(g, Ak_new, Av_new, qa_new, root)` (async D2D copy into persistent session pool outside `ForkMemory::wipe()`), `gather_kv_context(g, Ak_cat, Av_cat)` (concatenates past `KVBlock`s + current `Ak`/`Av` into contiguous `[Lam][T_kv][dkv]` buffers), and `split_kv_claims(phiQA_kv, WQA_blocks)` (runs verbatim `a_tables_n` per persisted `KVBlock` to emit linear claims against each past block's committed `qa_kv_cells`). |
| `prover/attn/plan.cuh` | ~75 LOC | Extend `struct AP` with `int lt_kv, T_kv, nT_kv, lnT_kv;` (defaulting to `lt, T, nT, lnT` when `lt_kv == 0` so naive mode is 100% unchanged). Update `APlan::build()` so region `M` covers the `(nT_kv - nT_q) * nT_q` strictly-past rectangular tiles plus the lower triangle of the `nT_q × nT_q` current-turn block, and region `D` covers only the `nT_q` diagonal tiles of the current turn. |
| `prover/attn/forward.cuh` & `forward_kernels.cuh` | ~140 LOC | Parameterize `k_pre_kv`, `k_split`, `k_splitT`, `a_pos`, and `gfk::scores_values` by `(p.T, p.T_kv)` so `Q` has `p.T` (`T_new`) rows while `K`/`V` have `p.T_kv` (`T_ctx`) columns. RoPE positions for new tokens shift by `pos_offset = N_past` (1 integer add in `k_ropeF` / `ForwardPass::rope_tables` offset). |
| `prover/attn/front.cuh` & `fork.cuh` | ~180 LOC | In `AFront::plan()` / `AFront::run()`: size `kx[f].kf`, `n2b`, `KC`, `epj` using `T_kv`/`nT_kv`/`lt_kv` while keeping `qf`, `o`, `mo`, `io`, `Zo`, `eiW`, `eri` sized to `T_q = p.T`. Pass `lt_kv` for `j`-rounds and `lt` for `i`-rounds to `a_scd`/`a_scd_end` (the degree schedule in `engines_sums.cuh` already treats `pj` and `pi` as separate loops of length `lt_j` and `lt_i`!). In `AForkHid::buildWalk()` / `AFront::run()`, route `phiQA` evaluations for `K`/`V` over `[0, N_past)` through `KVSession::split_kv_claims()` against persisted `KVBlock` commitments. |
| `prover/prover/prover.h`, `request.cuh`, `layer_prove.cuh` | ~120 LOC | Add `KVSession kv_session;` and CLI flags `-kv-incremental`, `-kv-turns N`, `-kv-block-tokens T_blk` in `arguments.h`. Exclude `kv_session` device pool from `kept_between_turns()` / `wipe_behind_the_wave()` in `request.cuh`. In `prove_attention_fork(g)`: if incremental mode is enabled, call `kv_session.gather_kv_context(g, Ak_ctx, Av_ctx)` before `Hd.phase1(Aq, Ak_ctx, Av_ctx)`, and `kv_session.append_kv_block(g, ...)` after `g_equations_and_columns(g)`. |
| `prover/prover/chain_frame.cuh` & `blocks/frame/check.h` | ~90 LOC | Bind `kv_history_root = BLAKE2b(kv_root[0..r-1])` into the First Chain statement (`bind_request_statement`), and register the persisted `KVBlock` oracle claims in `ReqProver` so `hd::close()` + `finish()` verify continuity against the prior turns' roots. |
| `prover/build.sh` | ~5 LOC | Allow `ARCH=${CUDA_ARCH:-sm_90a}` on line 617 (`-arch=$ARCH`) so `CUDA_ARCH=sm_89 ./build.sh tests` compiles cleanly for RTX 4090 / L40S without modifying production H100 defaults. |

**Total Estimated Diff:** ~790 LOC across 7 files, **0 new cryptographic/math CUDA kernels**.

---

## 3. Build & Benchmark Runbook for the \$100 GPU Budget

### 3.1 Model Configurations & Hardware Footprint

| Model | `policy.txt` Core Shape (`NE = 0`) | 4-bit Weights | KV Cache (2,048 tok, `i16`) | Peak Host RAM | Peak GPU VRAM (`B=1`) | Target GPU |
|---|---|---|---|---|---|---|
| **Llama-3.1 8B** | `L=32, ll=2 (NGr=8), d=4096, H=32, G=8, dh=128, f=14336, V=128256, NE=0` | ~4.9 GB | 256 MB | ~24–32 GB | ~14–18 GB | **1× RTX 4090 (24 GB)** or **L40S (48 GB)** or **H100 (80 GB)** |
| **Llama-3.1 70B** | `L=80, ll=2 (NGr=20), d=8192, H=64, G=8, dh=128, f=28672, V=128256, NE=0` | ~42 GB | 640 MB | ~96–128 GB | ~40–55 GB (`-memory lean`) | **1× H100 80 GB** (≥128 GB host RAM) |

> [!TIP]
> **Synthetic Weights vs. Real GGUF for Benchmarking:** FlashProve's own [guide/performance.md](file:///home/kasper/zk-inference/FlashProve/guide/performance.md#L15) shows that synthetic weights (`-weights generated`) match real 4-bit GGUF weights within **<2%** (`109.09 ± 0.22` vs. `111.23 ± 0.92 tok/s`) because every kernel runs the exact same dense/quantized workload with data-oblivious execution. Using `./build.sh tests` + `-weights generated` avoids downloading 42 GB GGUF shards and multi-hour `scales/fit_scales.py` calibration during benchmarking, while still letting us validate 1 real Llama-3.1 8B GGUF run for end-to-end fidelity!

### 3.2 Hidden Gotchas Checklist (Check Before Renting / Running)

1. **Exact Toolchain:** `nvcc 13.2.86` (CUDA 13.2 Update 2) + `gcc/g++ 13` + NVIDIA driver `>= 580`. Install `nvcc 13.2.86` in 60s via PyPI (no root needed):
   ```bash
   cuda=$HOME/cuda-13.2.86 && mkdir "$cuda"
   python3 -m pip install --target "$cuda" "cuda-toolkit[nvcc,cublas,cccl,crt,nvvm,cudart]==13.2.2"
   lib="$cuda/nvidia/cu13/lib"
   for n in cublasLt cublas cudart; do ln -s lib$n.so.13 "$lib/lib$n.so"; done
   mkdir "$lib/stubs"
   ln -s "$(/sbin/ldconfig -p | awk '/libcuda\.so\.1 .*x86-64/ { print $NF; exit }')" "$lib/stubs/libcuda.so"
   chmod -R go-w "$cuda"
   export PATH="$cuda/nvidia/cu13/bin:$PATH"
   nvcc --version   # Must end in: release 13.2, V13.2.86
   ```
2. **CPU SHA-NI & `MADV_WIPEONFORK`:** Immediately after SSHing into a rented node, run:
   ```bash
   grep -m1 -ow sha_ni /proc/cpuinfo && /sbin/ldconfig -p | grep libcuda.so.1 && nvidia-smi
   ```
   Abort and switch host if `sha_ni` is missing (otherwise `cp_commit` crashes with `Illegal instruction`, exit 132).
3. **Compile on Cheap Hardware (Not H100!):** `prover/build.sh` takes **~25–35 min** for `serving` (~12–18 min for `cp_prove` alone) and **needs no GPU** when `CUDA_VISIBLE_DEVICES=""` is set. Build on a cheap 4090/CPU box, or build `CUDA_ARCH=sm_89` for 4090 and `CUDA_ARCH=sm_90a` for H100 ahead of time, then `rsync` the binaries to H100!
4. **Directory Permissions (`0700`) & Clean GPU (`<2 GiB` used):** Always create work/isk/spool directories with `mkdir -m 0700` under `/tmp` or `/var/tmp` (avoids `umask 002` / `0775` rejection), and verify `nvidia-smi` shows `<2 GiB` used (avoids `gpu-in-use` exit).
5. **NUMA Pinning:** Pin `cp_commit` / `cp_prove` to the GPU's NUMA node (`numactl --cpunodebind=...`), or verify `# GPU ... is on NUMA node ...; this thread is pinned` in logs (cross-NUMA slows `cp_commit` by ~38%).

### 3.3 Exact Build & Benchmark Commands

#### Step A: Build Verifier + Prover (Test Build for Rapid Bring-Up & Benchmarking)
```bash
# 1. Build CPU verifier (1-2 min)
cd /path/to/FlashProve
unset OUT BUILD GPU_RUN
verifier/build.sh

# 2. Build attention sumcheck unit test first (fast ~2 min sanity check on 4090/L40S!)
cd prover
CUDA_ARCH=sm_89 ./build.sh attention_sumchecks_test
./build/attention_sumchecks_test

# 3. Build test_build cp_commit + cp_prove (with -measure, -test-seed, -weights generated)
#    On 4090/L40S: CUDA_ARCH=sm_89  |  On H100: CUDA_ARCH=sm_90a
CUDA_ARCH=sm_89 ./build.sh tests
```

#### Step B: 1× RTX 4090 / L40S Bring-Up (Llama-3.1 8B, Synthetic Weights)
```bash
WORK=$(mktemp -d /tmp/fp_8b.XXXXXX) && chmod 0700 "$WORK"
mkdir -m 0700 "$WORK/config" "$WORK/in" "$WORK/out"

# Generate policy.txt, KL.bin, layout.txt for Llama-3.1 8B (NE=0, L=32, d=4096, H=32, G=8, dh=128, f=14336)
# Verify parameter soundness & hiding offline on CPU first:
./blocks/cp_frame -plan request "$WORK/config/policy.txt"

# Commit once to synthetic weights (-M 1, -test-seed for deterministic bring-up)
prover/build/hc/test_build/cp_commit \
  -weights generated -config "$WORK/config" -M 1 \
  -ivk "$WORK/ivk" -isk "$WORK/isk" -test-seed "$WORK/test_seed.bin"

# Head-to-head benchmark: Naive Repeated FlashProve vs. Incremental KV-Cache
# Turns N in {1, 2, 5, 10, 20}, T_blk = 64 tokens/turn (T_ctx = 64 .. 1280 -> padded to 2^lt)
for N in 1 2 5 10 20; do
  # Naive: proves full prefix length T_ctx = N * 64 every turn
  prover/build/hc/test_build/cp_prove \
    -isk "$WORK/isk" -in "$WORK/in_naive_N${N}" -out "$WORK/out_naive_N${N}" \
    -batch 1 -in-step 1 -measure -memory lean

  # Incremental: proves T_new = 64 tokens/turn with persisted KVBlock commitments
  prover/build/hc/test_build/cp_prove \
    -isk "$WORK/isk" -in "$WORK/in_inc_N${N}" -out "$WORK/out_inc_N${N}" \
    -batch 1 -in-step 1 -measure -memory lean -kv-incremental -kv-turns "$N" -kv-block-tokens 64

  # Verify every generated proof on CPU:
  bin/cp_verify "$WORK/config" "$WORK/ivk" ... -id "$COMMITMENT_ID"
done
```

#### Step C: 1× H100 80 GB Production Benchmark (Llama-3.1 8B & 70B)
```bash
# Transfer prebuilt sm_90a binaries (or build with CUDA_VISIBLE_DEVICES="" on CPU first)
# Run identical N = {1, 2, 5, 10, 20} sweep on:
#   1. Llama-3.1 8B  (T_blk = 64, 128; batch = 1, 8)
#   2. Llama-3.1 70B (T_blk = 64, 128; batch = 1, 8; -memory lean; requires >=128 GB host RAM)
# Collect wall-clock stage breakdowns from `-measure` ("measure: pass ... stages ..."):
#   Forward | Commit | Tables | Sums | Rows | Closing | Attention | Head | Fold (Shared Chain) | Second Chain | Verify
```

### 3.4 Realistic Time & Dollar Estimate (\$100 Budget Allocation)

| Phase | Hardware & Rate | Duration | Est. Cost | Deliverable |
|---|---|---|---|---|
| **1. Build & Unit Test (`sm_89`)** | 1× RTX 4090 24 GB (16 vCPU, 64 GB RAM) @ ~\$0.40/hr | 2.0 hrs | **~\$0.80** | `cp_verify`, `attention_sumchecks_test`, `cp_commit`/`cp_prove` (`test_build`), incremental diff compiled & verified on `target_small_f2_roomy`. |
| **2. Llama-3.1 8B Bring-Up & Debug** | 1× RTX 4090 24 GB @ ~\$0.40/hr | 6.0 hrs | **~\$2.40** | Full Naive vs. Incremental `N = 1, 2, 5, 10, 20` passing `cp_verify` on Llama-3.1 8B + cross-compile `sm_90a` binaries. |
| **3. Llama-3.1 8B & 70B H100 Benchmarks** | 1× H100 80 GB SXM5 (24+ vCPU, 192+ GB RAM) @ ~\$2.50/hr | 8.0 hrs | **~\$20.00** | Clean H100 SXM5 measurements (3 trials each) for Llama-3.1 8B & 70B (`N = 1, 2, 5, 10, 20`, `batch = 1` and `8`), stage-by-stage timing breakdown, proof sizes, and `cp_verify` times. |
| **4. Real 8B GGUF Validation (Optional)** | 1× H100 80 GB @ ~\$2.50/hr | 3.0 hrs | **~\$7.50** | End-to-end validation on real Meta Llama-3.1 8B `Q4_K` GGUF weights (`./build.sh serving`, `-public-weights`) to confirm <2% delta vs. synthetic weights. |
| **Total Expected Spend** | — | **~19 GPU-hrs** | **~\$30.70** | **~\$69.30 safety buffer remaining** inside the \$100 Milestone 6 budget. |
