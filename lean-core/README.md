# FlashProve Lean Core — Mathlib-Free Dev Setup & Architecture Map

This directory provides a lightweight, **Mathlib-free** Lake project (`lean-core/`) for working on FlashProve's self-contained Lean 4 core on a laptop (ARM64 or x86-64) without downloading or building the ~26 GB `lean/.lake` + Mathlib cache.

## Quick start

```sh
cd lean-core
lake build Fmt.Blake2bFast Fmt.FieldEFast   # ~45s first build, 0 Mathlib
lake exe bench                              # native microbenchmark (~9s)
```

---

## 1. Map of `lean/` (29,563 files)

Static import-graph breakdown of `lean/` (28 top-level directories):

- **Total `.lean` files:** 29,563
- **Mathlib-free:** 2,159
- **Needs Mathlib:** 27,404

Key directories:

| Directory | Mathlib-free | Needs Mathlib | Role |
|---|---:|---:|---|
| `Fmt/` | **221** | **0** | Wire format, `Ext3` field arithmetic (`FieldE`, `FieldEFast`), `Blake2bFast`, round/chain rules |
| `Run/` | 29 | 320 | Executable primitives (`Run.Blake2b.*` is 100% Mathlib-free) |
| `IntegerModel/` | 33 | 28 | Integer-quantized LLM semantics |
| `OnBytes/` | 716 | 2,358 | Byte-level verifier glue & `verify-on-bytes` (`OnBytes.Main`) |
| `Johnson/` | 1,127 | 19,287 | Protocol compilation, `PVR.Program` (`lean-verify` entry), soundness/ZK proofs |
| `Cb/`, `E2E/`, `AtFullSide/`, `Compile/`, `ShapeLines/`, `Iop/`, `Ior/`, `Blocks/`, `Cm/`, `Rom/`, ... | ~33 | ~5,400 | IOP/IOR theory, coding theory (adapted from ArkLib), top-level theorems |

The **entire import closure of `Fmt/`** is **233 modules with zero external dependencies**:
- `Decl.Declared` (1)
- `Run.Blake2b.*` (11)
- `Fmt.*` (221)

---

## 2. The three verifiers

| Verifier | Location | Proved sound? | How it runs |
|---|---|---|---|
| `cp_verify` | `verifier/` (C++) | No (AI-generated from Lean) | Standalone binary (~17–34 s on CPU) |
| `verify` (executable form) | `lean/Johnson/PVR/Program.lean` + `tools/lean-verify/` | Yes (`sound_of_verify_at` + `verdictOf_is_verify`) | `#eval` inside `lean --load-dynlib=libnative.so` (19–39 min, 9–16 GB RAM, 1 core) |
| `verify-on-bytes` | `lean/OnBytes/Main.lean` | No (hand translation of `cp_verify`) | Not built as a standalone binary |

---

## 3. Why `tools/lean-verify` isn't a standalone binary (the 6 OOM `leftOut` modules)

In Lean 4, a compiled binary runs module initializers (evaluating 0-arg `def`s / CAFs) for every transitively imported module before `main` starts. Six modules in `tools/lean-verify/LeanVerifyWalk.lean` (`leftOut`) OOM (>24 GB RAM) at module init (e.g., `Code.FieldEnum` constructs data-carrying `FinEnum` instances over finite field extensions), plus `OnBytes.Main` defines a conflicting `main`.

As a result, `lean_verify.sh` compiles 5,056 safe modules (1,670 local + 3,386 Mathlib) into `libnative.so` and **leaves 2,502 local modules interpreted** (including all 3 `Johnson.PVR.*`, all 43 `Johnson.Top.Fire.Code.*`, and 894/1,541 `OnBytes.*`).

Shortest import paths from `Johnson.PVR.Program` to each reached `leftOut` module:

- `OnBytes.Slice.LinkAt` (depth 8):
  `Johnson.PVR.Program -> Johnson.Top.Fire.Code.PvFront -> Johnson.Top.ArmsAtFilesSmall -> Johnson.Flat.SmallAtFiles -> Johnson.Flat.ClaimsSizes -> OnBytes.Slice.FullRecLink -> OnBytes.Slice.LinkChainJoh -> OnBytes.Slice.MembFacts -> OnBytes.Slice.LinkAt`
- `OnBytes.Slice.SimSample` (depth 9):
  `Johnson.PVR.Program -> Johnson.Top.Fire.Code.PvFront -> Johnson.Top.ArmsAtFilesSmall -> Johnson.Flat.SmallAtFiles -> Johnson.Flat.ClaimsSizes -> OnBytes.Slice.FullRecLink -> OnBytes.Slice.RowsXRec -> OnBytes.Slice.RowsX -> OnBytes.Slice.BlockBat -> OnBytes.Slice.SimSample`
- `Code.FieldEnum` (depth 9):
  `Johnson.PVR.Program -> Johnson.Top.Fire.Code.PvFront -> Johnson.Top.ArmsAtFiles -> Johnson.Flat.ThreeAtFiles -> Johnson.Flat.ThreeFiles -> Johnson.Flat.ScalesOf -> Cm.Rel2Guards -> Cm.RelTrue -> Inst.Model.IndexM -> Code.FieldEnum`
- `OnBytes.Main` (depth 12):
  `Johnson.PVR.Program -> Johnson.Top.Fire.Code.PvFront -> Johnson.Top.PreThreePub -> OnBytes.Tie.Decl.ProofPre -> OnBytes.Tie.ChainsAtCfg -> OnBytes.Tie.EntryPlanAtCfg -> OnBytes.Tie.EntryAtCfg -> OnBytes.Tie.ZeroAt -> OnBytes.Tie.LeafCall -> OnBytes.Shell.AtPart -> OnBytes.Shell.AtSize -> OnBytes.Shell.AtMain -> OnBytes.Main`
- `Cb.GlVal.GlGuardTower` (depth 19):
  `Johnson.PVR.Program -> ... -> OnBytes.Slice.FullRecLink -> ... -> Cb.GlVal.GlGuardJohn -> Cb.GlVal.GlGuardTower`
- `Inst.Model.Params.Setup`, `Inst.R0.Numbering`: not reached from `Johnson.PVR.Program`.

---

## 4. First microbenchmark results (aarch64, Lean 4.29.1, native `lake exe bench`)

Measured on `formality-cax41` (aarch64, 1 core):

| Primitive | Measured speed | Note |
|---|---|---|
| `Fmt.blake2bF` (64 B Merkle node) | **0.62 µs/hash** (103.6 MB/s) | Pure Lean — already fast! |
| `Fmt.blake2bF` (1,024 B message) | **2.27 µs/hash** (451.0 MB/s) | Pure Lean — already fast! |
| `Fmt.Fld.mulE` (naive, 17 reds) | **7,346 ns/op** | Converts `UInt64` → GMP `Nat` |
| `Fmt.Fld.mulEF` ("fast", 3 reds) | **3,705 ns/op** | Still converts `UInt64` → GMP `Nat` — **6× slower than hashing a 64 B Merkle node** |

**Key takeaway:** Pure-Lean BLAKE2b is already ~451 MB/s, whereas a single cubic-extension multiply (`Fld.mulEF`) takes **3.7 µs** because it allocates GMP `Nat`s via `.toNat` on every call. Replacing `toNat` with pure `UInt64` carry/Goldilocks reduction (proved equal to `mulE`) is an immediate, self-contained, Mathlib-free optimization target.
