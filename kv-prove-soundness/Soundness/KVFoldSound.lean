/-
# Milestone 4b: Novel Cross-Turn Folded KV Binding Soundness (`Soundness/KVFoldSound.lean`)

Establishes cryptographic soundness of Turn-`t` folded past-KV openings
(`KVProve.verifyFoldedKVOpening` in `KVProve/KVCommit.lean`) against the committed Merkle roots
`st.kvBlocks`:
1. **`ExtractedKVBlocks`:** The unique past `(K_0, V_0), ..., (K_{t-2}, V_{t-2})` matrices
   extracted from `st.kvBlocks` outside `Ev.HashEvent`.
2. **Schwartz–Zippel Folding Error (`kvFold_badAlpha_card_le`):** At most `B - 1` (`= t - 2`
   for `t - 1` past turns) folding challenges `α ∈ GlE` can satisfy `BadKVFoldAlpha`, giving
   error `(t - 2) / |GlE|`.
3. **Johnson-Radius RS Row-Folding Proximity (`kvFold_rsRows_badCount_le`):** Directly invokes
   FlashProve's `Cb.BCHKS46RowsAt GlF GlE` with bound `Cb.bchksBound n k e`.
4. **Merkle Binding (`kvFold_colAgreement_of_merkle`):** Outside `Ev.HashEvent`, every queried
   column in `verifyFoldedKVOpening` matches the folded extracted columns via
   `Bridges.kvProveMerkle_binding`.
5. **Main Theorem (`kvFold_sound` & `kvFold_sound_fullColumns` & `kvFold_sound_probBound`):**
   If `KVProve.verifyFoldedKVOpening` accepts against `kvBlocks` at challenge `rCol`, then
   outside the explicit negligible bad event (Merkle collision ∪ RS proximity / query miss ∪
   folding challenge collision), every `claimedEvals[b]` equals the exact mathematical MLE
   evaluation `evalMLEGlE` of the extracted past KV block `b`.
-/
import Soundness.Bridges
import KVProve.KVCommit
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness

open Polynomial
open scoped ENNReal

/-! ## 1. Field Homomorphism Bridge for `foldPowersE` -/

private theorem readE_foldPowersE_go (alpha : OnBytes.E) (vals : Array OnBytes.E) :
    ∀ (rem b : ℕ) (powA acc : OnBytes.E) (hrem : vals.size - b = rem),
      OnBytes.Slice.readE (KVProve.foldPowersE.go alpha vals b powA acc) =
        OnBytes.Slice.readE acc +
          OnBytes.Slice.readE powA *
            ∑ j : Fin rem,
              (OnBytes.Slice.readE alpha) ^ j.val *
                OnBytes.Slice.readE (vals[b + j.val]'(by have := j.isLt; omega))
  | 0, b, powA, acc, hrem => by
    have hge : ¬ (b < vals.size) := by omega
    rw [KVProve.foldPowersE.go, dif_neg hge]
    simp
  | rem + 1, b, powA, acc, hrem => by
    have hlt : b < vals.size := by omega
    rw [KVProve.foldPowersE.go, dif_pos hlt]
    have hrem' : vals.size - (b + 1) = rem := by omega
    rw [readE_foldPowersE_go alpha vals rem (b + 1)
        (OnBytes.mulE powA alpha) (OnBytes.addE acc (OnBytes.mulE powA (vals[b]'hlt))) hrem']
    rw [OnBytes.Slice.readE_add, OnBytes.Slice.readE_mul, OnBytes.Slice.readE_mul]
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero, one_mul, Nat.add_zero, Fin.val_succ]
    have hsum :
        OnBytes.Slice.readE powA * OnBytes.Slice.readE alpha *
          ∑ j : Fin rem, (OnBytes.Slice.readE alpha) ^ j.val *
            OnBytes.Slice.readE (vals[b + 1 + j.val]'(by have := j.isLt; omega)) =
        OnBytes.Slice.readE powA *
          ∑ j : Fin rem, (OnBytes.Slice.readE alpha) ^ (j.val + 1) *
            OnBytes.Slice.readE (vals[b + (j.val + 1)]'(by have := j.isLt; omega)) := by
      rw [mul_assoc, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      have hidx : b + 1 + j.val = b + (j.val + 1) := by omega
      simp only [hidx, pow_succ]
      ring
    rw [hsum]
    ring

/-- Bridge lemma: executable `KVProve.foldPowersE alpha vals` maps under `onBytesEToGlE`
    to the exact power-folded sum `∑ b, α^b · vals[b]` over `GlE`. -/
theorem readE_foldPowersE (alpha : OnBytes.E) (vals : Array OnBytes.E) :
    onBytesEToGlE (KVProve.foldPowersE alpha vals) =
      ∑ b : Fin vals.size, (onBytesEToGlE alpha) ^ b.val * onBytesEToGlE vals[b] := by
  unfold KVProve.foldPowersE onBytesEToGlE
  rw [readE_foldPowersE_go alpha vals vals.size 0 OnBytes.oneE OnBytes.zeroE (Nat.sub_zero _)]
  rw [OnBytes.Slice.readE_zero, OnBytes.Slice.readE_one, zero_add, one_mul]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp

/-! ## 2. Extracted Past KV Blocks & ROM Merkle Commitment Invariant -/

/-- Leaf preimage hashed by `KVProve.kvColumnLeafHash`: `(colIdx, colSalt, colVals)`. -/
abbrev KVLeafPreimage : Type := Nat × ByteArray × Array OnBytes.E

/-- An extracted past KV block corresponding to a committed `KVBlockCommitment`, storing
    the exact committed `committedRows × paddedWidth` matrix over `OnBytes.E` and per-column
    32-byte salts. -/
structure ExtractedKVBlock (blk : KVProve.KVBlockCommitment) where
  /-- Row-major committed matrix `(committedRows) × (kvPaddedWidth blk.kvWidth)`. -/
  rows : Fin blk.committedRows → Fin (KVProve.kvPaddedWidth blk.kvWidth) → OnBytes.E
  /-- Per-column 32-byte blinding salts. -/
  colSalts : Fin (KVProve.kvPaddedWidth blk.kvWidth) → ByteArray

/-- Column `c` of an extracted KV block as an `Array OnBytes.E` of length `blk.committedRows`. -/
def ExtractedKVBlock.colVec {blk : KVProve.KVBlockCommitment}
    (eb : ExtractedKVBlock blk) (c : Fin (KVProve.kvPaddedWidth blk.kvWidth)) : Array OnBytes.E :=
  Array.ofFn fun (rIdx : Fin blk.committedRows) => eb.rows rIdx c

/-- Row `rIdx` of an extracted KV block as an `Array OnBytes.E` of length `kvPaddedWidth blk.kvWidth`. -/
def ExtractedKVBlock.rowArr {blk : KVProve.KVBlockCommitment}
    (eb : ExtractedKVBlock blk) (rIdx : Fin blk.committedRows) : Array OnBytes.E :=
  Array.ofFn fun (c : Fin (KVProve.kvPaddedWidth blk.kvWidth)) => eb.rows rIdx c

/-- An extracted collection of past KV blocks `(K_0, V_0), ..., (K_{B-1}, V_{B-1})` for all
    committed roots in `kvBlocks` (e.g., `st.kvBlocks` at Turn `t`, where `B = t - 1`). -/
abbrev ExtractedKVBlocks (kvBlocks : Array KVProve.KVBlockCommitment) : Type :=
  ∀ b : Fin kvBlocks.size, ExtractedKVBlock kvBlocks[b]

/-- A single `ExtractedKVBlock` is committed in ROM trace `tr` under oracle `V` at depth
    `kvColVars blk.kvWidth` when every column `c < paddedWidth` has a recorded Merkle opening
    to `blk.merkleRoot`. -/
def ExtractedKVBlock.CommittedIn {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (tr : List EvT)
    (blk : KVProve.KVBlockCommitment) (eb : ExtractedKVBlock blk) : Prop :=
  ∀ c : Fin (KVProve.kvPaddedWidth blk.kvWidth),
    ∃ path : KVProve.MerklePath,
      path.index = c.val ∧
      path.siblings.size = KVProve.kvColVars blk.kvWidth ∧
      KVProve.MerkleTree.verifyPath blk.merkleRoot
        (KVProve.kvColumnLeafHash c.val (eb.colSalts c) (eb.colVec c)) path = true ∧
      PathRecordedIn V tr (c.val, eb.colSalts c, eb.colVec c)
        (KVProve.kvColumnLeafHash c.val (eb.colSalts c) (eb.colVec c)) blk.merkleRoot path

/-- Every past block `b < kvBlocks.size` in `extracted` is committed in ROM trace `tr`. -/
def ExtractedKVBlocks.CommittedIn {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (tr : List EvT)
    (kvBlocks : Array KVProve.KVBlockCommitment) (extracted : ExtractedKVBlocks kvBlocks) : Prop :=
  ∀ b : Fin kvBlocks.size, ExtractedKVBlock.CommittedIn V tr kvBlocks[b] (extracted b)

/-- Every Merkle authentication path checked inside `proof.colOpenings` is recorded in ROM
    trace `tr` under oracle `V` at the expected column tree depth `kvColVars kvBlocks[b].kvWidth`. -/
def FoldedOpeningRecordedIn {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (tr : List EvT)
    (kvBlocks : Array KVProve.KVBlockCommitment) (proof : KVProve.FoldedKVOpeningProof) : Prop :=
  ∀ (q : Fin proof.colOpenings.size) (b : Fin kvBlocks.size),
    let op := proof.colOpenings[q]
    let blk := kvBlocks[b]
    let colVals := op.blockCols.getD b.val #[]
    let salt := op.blockSalts.getD b.val ByteArray.empty
    let path := op.merklePaths.getD b.val default
    path.siblings.size = KVProve.kvColVars blk.kvWidth ∧
    PathRecordedIn V tr (op.colIdx, salt, colVals)
      (KVProve.kvColumnLeafHash op.colIdx salt colVals) blk.merkleRoot path

/-! ## 3. Explicit Bad Events & Soundness Error Bounds -/

/-- The true folded value at column `c` of the extracted past KV blocks under folding
    challenge `alpha : GlE` and target row indices `rowIndices`. -/
def foldedExtractedCol {kvBlocks : Array KVProve.KVBlockCommitment}
    (extracted : ExtractedKVBlocks kvBlocks)
    (rowIndices : Array Nat) (hRows : ∀ b : Fin kvBlocks.size, rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (kvWidth : Nat) (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = kvWidth)
    (alpha : GlE) (c : Fin (KVProve.kvPaddedWidth kvWidth)) : GlE :=
  ∑ b : Fin kvBlocks.size,
    alpha ^ b.val *
      onBytesEToGlE ((extracted b).rows
        ⟨rowIndices.getD b.val 0, hRows b⟩
        ⟨c.val, by rw [hWidth b]; exact c.isLt⟩)

/-- **Bad Event 1 — Folding Challenge Collision (`BadKVFoldAlpha`):**
    Some past block `b < kvBlocks.size` has a claimed MLE evaluation that disagrees with
    the true mathematical MLE of `(extracted b).rowArr rIdx`, yet the random linear
    combination weighted by `alpha^b` cancels the discrepancy. -/
def BadKVFoldAlpha {kvWidth : Nat}
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (extracted : ExtractedKVBlocks kvBlocks)
    (rowIndices : Array Nat)
    (hRows : ∀ b : Fin kvBlocks.size, rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = kvWidth)
    (rVec : Fin (KVProve.kvColVars kvWidth) → GlE)
    (claimedEvals : Array OnBytes.E)
    (alpha : GlE) : Prop :=
  (∃ b : Fin kvBlocks.size,
    onBytesEToGlE (claimedEvals.getD b.val OnBytes.zeroE) ≠
      evalMLEGlE ((extracted b).rowArr ⟨rowIndices.getD b.val 0, hRows b⟩)
        (fun i => rVec ⟨i.val, by rw [← hWidth b]; exact i.isLt⟩)) ∧
  (∑ b : Fin kvBlocks.size,
      alpha ^ b.val * onBytesEToGlE (claimedEvals.getD b.val OnBytes.zeroE)) =
    (∑ b : Fin kvBlocks.size,
      alpha ^ b.val *
        evalMLEGlE ((extracted b).rowArr ⟨rowIndices.getD b.val 0, hRows b⟩)
          (fun i => rVec ⟨i.val, by rw [← hWidth b]; exact i.isLt⟩))

/-- **Bad Event 2 — Query-Column Miss (`BadKVQueryMiss`):**
    `combinedRow` disagrees with the true folded extracted row `foldedExtractedCol` at some
    column `c < paddedWidth`, yet agrees on every queried column in `qCols`.
    (Vacuously false whenever `kvPaddedWidth kvWidth ≤ numQueries`, since `deriveQueryColumns`
    deterministically opens all columns `0 .. paddedWidth - 1`.) -/
def BadKVQueryMiss {kvWidth : Nat}
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (extracted : ExtractedKVBlocks kvBlocks)
    (rowIndices : Array Nat)
    (hRows : ∀ b : Fin kvBlocks.size, rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = kvWidth)
    (alpha : GlE)
    (combinedRow : Array OnBytes.E)
    (qCols : Array Nat) : Prop :=
  (∃ c : Fin (KVProve.kvPaddedWidth kvWidth),
    onBytesEToGlE (combinedRow.getD c.val OnBytes.zeroE) ≠
      foldedExtractedCol extracted rowIndices hRows kvWidth hWidth alpha c) ∧
  (∀ q : Fin qCols.size, ∀ hc : qCols[q] < KVProve.kvPaddedWidth kvWidth,
    onBytesEToGlE (combinedRow.getD qCols[q] OnBytes.zeroE) =
      foldedExtractedCol extracted rowIndices hRows kvWidth hWidth alpha ⟨qCols[q], hc⟩)

/-- **Schwartz–Zippel Folding Error Bound (`kvFold_badAlpha_card_le`):**
    For `B = kvBlocks.size` past blocks (at Turn `t`, `B = t - 1`), at most `B - 1` (`= t - 2`)
    values of `alpha : GlE` satisfy `BadKVFoldAlpha`, giving folding error `(B - 1) / |GlE|`. -/
theorem kvFold_badAlpha_card_le {kvWidth : Nat}
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (extracted : ExtractedKVBlocks kvBlocks)
    (rowIndices : Array Nat)
    (hRows : ∀ b : Fin kvBlocks.size, rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = kvWidth)
    (rVec : Fin (KVProve.kvColVars kvWidth) → GlE)
    (claimedEvals : Array OnBytes.E) :
    Nat.card { alpha : GlE //
      BadKVFoldAlpha kvBlocks extracted rowIndices hRows hWidth rVec claimedEvals alpha } ≤
      kvBlocks.size - 1 := by
  let diff : Fin kvBlocks.size → GlE := fun b =>
    onBytesEToGlE (claimedEvals.getD b.val OnBytes.zeroE) -
      evalMLEGlE ((extracted b).rowArr ⟨rowIndices.getD b.val 0, hRows b⟩)
        (fun i => rVec ⟨i.val, by rw [← hWidth b]; exact i.isLt⟩)
  by_cases hne : diff ≠ 0
  · have hpow := Alg.count_powers_le diff hne 0
    simp only [Nat.add_zero] at hpow
    refine le_trans (Alg.count_mono fun alpha hbad => ?_) hpow
    have hsum := sub_eq_zero.mpr hbad.2
    rw [← Finset.sum_sub_distrib] at hsum
    simpa [diff, mul_sub] using hsum
  · rw [Alg.count_eq_zero]
    · exact Nat.zero_le _
    · intro alpha hbad
      rcases hbad.1 with ⟨b, hb⟩
      have h0 : diff b = 0 := by
        have hfun : diff = 0 := not_not.mp hne
        exact congrFun hfun b
      exact hb (sub_eq_zero.mp h0)

/-- **Johnson-Radius RS Row-Folding Proximity Bound (`kvFold_rsRows_badCount_le`):**
    Direct instantiation of FlashProve's `Cb.BCHKS46RowsAt GlF GlE` for folding two tables
    of Reed–Solomon codewords `(u₀, u₁ : R → Fin n → GlE)` of length `n` and degree bound `k`
    at Johnson radius `e` (`n * k < (n - e)^2`): the number of exceptional folding challenges
    `z : GlE` is at most `Cb.bchksBound n k e`. -/
theorem kvFold_rsRows_badCount_le
    (hBCHKS : Cb.BCHKS46RowsAt GlF GlE)
    (n k e : ℕ) (x : Fin n → GlF) (hx : Function.Injective x)
    (hk : 0 < k) (he : 0 < e) (hJ : n * k < (n - e) ^ 2)
    (R : Type) [Finite R] (u₀ u₁ : R → Fin n → GlE) :
    (Prob.cnt (fun z : GlE =>
      ∃ A : Finset (Fin n),
        n ≤ A.card + e ∧
        (∀ a, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (fun j => u₀ a j + z * u₁ a j) A) ∧
        ¬ ((∀ a, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (u₀ a) A) ∧
           ∀ a, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (u₁ a) A)) : ℝ) ≤
      Cb.bchksBound n k e :=
  hBCHKS n k e x hx hk he hJ R u₀ u₁

/-- Explicit per-opening error bound combining:
    - Schwartz–Zippel folding error `(numPastBlocks - 1) / |GlE|` (`= (t - 2) / |GlE|`),
    - Johnson-radius RS row-folding proximity error `Cb.bchksBound n k e / |GlE|`,
    - Query-sampling miss error `((n - e) / n) ^ numQueries` (or `0` when all columns are opened),
    - Merkle collision error `εMerkle`. -/
noncomputable def kvFoldErrorBound
    (numPastBlocks n k e numQueries : ℕ) (εMerkle : ℝ) : ℝ :=
  ((numPastBlocks - 1 : ℕ) : ℝ) / (Fintype.card GlE : ℝ) +
  Cb.bchksBound n k e / (Fintype.card GlE : ℝ) +
  ((n - e : ℕ) : ℝ) ^ numQueries / (n : ℝ) ^ numQueries +
  εMerkle

/-! ## 4. Main Soundness Theorems for Folded Past-KV Openings -/

private theorem verifyFoldedKVOpening_spec
    (fsTr : KVProve.Transcript) (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (proof : KVProve.FoldedKVOpeningProof)
    (fsTr' : KVProve.Transcript)
    (hNonEmpty : 0 < kvBlocks.size)
    (hver : KVProve.verifyFoldedKVOpening fsTr kvBlocks r numQueries proof = some fsTr') :
    let kvWidth := (kvBlocks.getD 0 default).kvWidth
    let paddedWidth := KVProve.kvPaddedWidth kvWidth
    let (alpha, tr1) :=
      KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
    let tr2 := tr1.absorbBytes "kv.combined" (KVProve.eArrayToBytes proof.combinedRow)
    let (qCols, _) := KVProve.deriveQueryColumns tr2 paddedWidth numQueries
    proof.rowIndices.size = kvBlocks.size ∧
    proof.claimedEvals.size = kvBlocks.size ∧
    proof.combinedRow.size = paddedWidth ∧
    r.size = KVProve.kvColVars kvWidth ∧
    (KVProve.evalMLE proof.combinedRow r == KVProve.foldPowersE alpha proof.claimedEvals) = true ∧
    proof.colOpenings.size = qCols.size ∧
    ∀ q : Fin qCols.size,
      let expectedCol := qCols[q]
      let op := proof.colOpenings.getD q.val default
      op.colIdx = expectedCol ∧
      (∀ b : Fin kvBlocks.size,
        let blk := kvBlocks[b]
        let colVals := op.blockCols.getD b.val #[]
        let salt := op.blockSalts.getD b.val ByteArray.empty
        let path := op.merklePaths.getD b.val default
        colVals.size = blk.committedRows ∧
        path.index = expectedCol ∧
        KVProve.MerkleTree.verifyPath blk.merkleRoot
          (KVProve.kvColumnLeafHash expectedCol salt colVals) path = true) ∧
      (proof.combinedRow.getD expectedCol OnBytes.zeroE ==
        KVProve.foldPowersE alpha
          (Array.ofFn (n := kvBlocks.size) fun ⟨b, _⟩ =>
            (op.blockCols.getD b #[]).getD (proof.rowIndices.getD b 0) OnBytes.zeroE)) = true := by
  unfold KVProve.verifyFoldedKVOpening at hver
  have hne0 : (kvBlocks.size == 0) = false := beq_false_of_ne (Nat.ne_of_gt hNonEmpty)
  simp only [hne0, Bool.false_eq_true, ↓reduceIte] at hver
  set numBlocks := kvBlocks.size
  set kvWidth := (kvBlocks.getD 0 default).kvWidth
  set paddedWidth := KVProve.kvPaddedWidth kvWidth
  by_cases hSz : (proof.rowIndices.size != numBlocks || proof.claimedEvals.size != numBlocks ||
      proof.combinedRow.size != paddedWidth || r.size != KVProve.kvColVars kvWidth) = true
  · rw [if_pos hSz] at hver; cases hver
  · rw [if_neg hSz] at hver
    simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at hSz
    rcases hSz with ⟨⟨⟨hRowSz, hEvalSz⟩, hCombSz⟩, hRSz⟩
    set metaOk := (List.range numBlocks).all fun b =>
      let blk := kvBlocks.getD b default
      let rIdx := proof.rowIndices.getD b 0
      blk.kvWidth == kvWidth && rIdx < blk.committedRows
    by_cases hMeta : (!metaOk) = true
    · rw [if_pos hMeta] at hver; cases hver
    · rw [if_neg hMeta] at hver
      set st1 := KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
      set alpha := st1.1
      set tr1 := st1.2
      set tr2 := tr1.absorbBytes "kv.combined" (KVProve.eArrayToBytes proof.combinedRow)
      by_cases hEval : (KVProve.evalMLE proof.combinedRow r != KVProve.foldPowersE alpha proof.claimedEvals) = true
      · rw [if_pos hEval] at hver; cases hver
      · rw [if_neg hEval] at hver
        simp only [bne_iff_ne, ne_eq, not_not] at hEval
        set qc := KVProve.deriveQueryColumns tr2 paddedWidth numQueries
        set qCols := qc.1
        set tr3 := qc.2
        by_cases hOpSzB : (proof.colOpenings.size != qCols.size) = true
        · rw [if_pos hOpSzB] at hver; cases hver
        · rw [if_neg hOpSzB] at hver
          simp only [bne_iff_ne, ne_eq, not_not] at hOpSzB
          set openingsOk := (List.range qCols.size).all fun q =>
            let expectedCol := qCols.getD q 0
            let op := proof.colOpenings.getD q default
            if op.colIdx != expectedCol ||
               op.blockCols.size != numBlocks ||
               op.blockSalts.size != numBlocks ||
               op.merklePaths.size != numBlocks then
              false
            else
              let merkleOk := (List.range numBlocks).all fun b =>
                let blk := kvBlocks.getD b default
                let colVals := op.blockCols.getD b #[]
                let salt := op.blockSalts.getD b ByteArray.empty
                let path := op.merklePaths.getD b default
                colVals.size == blk.committedRows &&
                path.index == expectedCol &&
                KVProve.MerkleTree.verifyPath blk.merkleRoot
                  (KVProve.kvColumnLeafHash expectedCol salt colVals) path
              if !merkleOk then
                false
              else
                let colAtRows := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
                  let colVals := op.blockCols.getD b #[]
                  let rIdx := proof.rowIndices.getD b 0
                  colVals.getD rIdx OnBytes.zeroE
                let expectedFold := KVProve.foldPowersE alpha colAtRows
                proof.combinedRow.getD expectedCol OnBytes.zeroE == expectedFold
          by_cases hOpen : openingsOk = true
          · refine ⟨hRowSz, hEvalSz, hCombSz, hRSz, beq_iff_eq.mpr hEval, hOpSzB, fun q => ?_⟩
            have hqOk := List.all_eq_true.mp hOpen q.val (List.mem_range.mpr q.isLt)
            dsimp only at hqOk
            have hgetCol : qCols.getD q.val 0 = qCols[q] := dif_pos q.isLt
            rw [hgetCol] at hqOk
            set op := proof.colOpenings.getD q.val default
            by_cases hOpM : (op.colIdx != qCols[q] || op.blockCols.size != numBlocks ||
                op.blockSalts.size != numBlocks || op.merklePaths.size != numBlocks) = true
            · rw [if_pos hOpM] at hqOk; cases hqOk
            · rw [if_neg hOpM] at hqOk
              simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at hOpM
              set merkleOk := (List.range numBlocks).all fun b =>
                let blk := kvBlocks.getD b default
                let colVals := op.blockCols.getD b #[]
                let salt := op.blockSalts.getD b ByteArray.empty
                let path := op.merklePaths.getD b default
                colVals.size == blk.committedRows &&
                path.index == qCols[q] &&
                KVProve.MerkleTree.verifyPath blk.merkleRoot
                  (KVProve.kvColumnLeafHash qCols[q] salt colVals) path
              by_cases hMk : (!merkleOk) = true
              · rw [if_pos hMk] at hqOk; cases hqOk
              · rw [if_neg hMk] at hqOk
                simp only [Bool.not_eq_true', Bool.not_eq_false] at hMk
                refine ⟨hOpM.1.1.1, fun b => ?_, hqOk⟩
                have hbOk := List.all_eq_true.mp hMk b.val (List.mem_range.mpr b.isLt)
                dsimp only at hbOk
                have hgetBlk : kvBlocks.getD b.val default = kvBlocks[b] := by
                  simp [Array.getD, b.isLt]
                rw [hgetBlk] at hbOk
                simp only [Bool.and_eq_true, beq_iff_eq] at hbOk
                exact ⟨hbOk.1.1, hbOk.1.2, hbOk.2⟩
          · rw [if_neg hOpen] at hver; cases hver

/-- **Merkle Binding on Queried Columns (`kvFold_colAgreement_of_merkle`):**
    Outside a Merkle hash collision (`¬ Ev.HashEvent tr`), if `KVProve.verifyFoldedKVOpening`
    accepts and both `extracted` and `proof.colOpenings` are recorded in ROM trace `tr`, then
    at every queried column `c ∈ qCols`, `proof.combinedRow[c]` equals `foldedExtractedCol`
    at the derived folding challenge `alpha`. -/
theorem kvFold_colAgreement_of_merkle
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (hNoCol : ¬ Ev.HashEvent romTr)
    (fsTr : KVProve.Transcript) (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (proof : KVProve.FoldedKVOpeningProof)
    (fsTr' : KVProve.Transcript)
    (hver : KVProve.verifyFoldedKVOpening fsTr kvBlocks r numQueries proof = some fsTr')
    (extracted : ExtractedKVBlocks kvBlocks)
    (hComm : ExtractedKVBlocks.CommittedIn V romTr kvBlocks extracted)
    (hRec : FoldedOpeningRecordedIn V romTr kvBlocks proof)
    (hNonEmpty : 0 < kvBlocks.size) :
    let kvWidth := (kvBlocks.getD 0 default).kvWidth
    let paddedWidth := KVProve.kvPaddedWidth kvWidth
    let (alpha, tr1) :=
      KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
    let tr2 := tr1.absorbBytes "kv.combined" (KVProve.eArrayToBytes proof.combinedRow)
    let (qCols, _) := KVProve.deriveQueryColumns tr2 paddedWidth numQueries
    ∀ (hRows : ∀ b : Fin kvBlocks.size, proof.rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
      (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = kvWidth)
      (q : Fin qCols.size) (hc : qCols[q] < paddedWidth),
      onBytesEToGlE (proof.combinedRow.getD qCols[q] OnBytes.zeroE) =
        foldedExtractedCol extracted proof.rowIndices hRows kvWidth hWidth
          (onBytesEToGlE alpha) ⟨qCols[q], hc⟩ := by
  have hSpec := verifyFoldedKVOpening_spec fsTr kvBlocks r numQueries proof fsTr' hNonEmpty hver
  dsimp only at hSpec ⊢
  rcases hSpec with ⟨_, _, _, _, _, hOpSz, hOpenings⟩
  intro hRows hWidth q hc
  obtain ⟨hColIdx, hMerkles, hFoldEq⟩ := hOpenings q
  have hqOp : q.val < proof.colOpenings.size := by rw [hOpSz]; exact q.isLt
  let qOp : Fin proof.colOpenings.size := ⟨q.val, hqOp⟩
  have hopGet : proof.colOpenings.getD q.val default = proof.colOpenings[qOp] := dif_pos hqOp
  set alpha := (KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals).1
  set colAtRows : Array OnBytes.E :=
    Array.ofFn (n := kvBlocks.size) fun ⟨b, _⟩ =>
      ((proof.colOpenings.getD q.val default).blockCols.getD b #[]).getD
        (proof.rowIndices.getD b 0) OnBytes.zeroE
  have hReadFold := OnBytes.Slice.readE_of_beq _ _ hFoldEq
  dsimp only [onBytesEToGlE]
  rw [hReadFold]
  have hFP := readE_foldPowersE alpha colAtRows
  dsimp only [onBytesEToGlE] at hFP
  rw [hFP]
  unfold foldedExtractedCol
  have hColAtSz : colAtRows.size = kvBlocks.size := Array.size_ofFn
  symm
  refine Finset.sum_equiv (finCongr hColAtSz).symm (fun _ => by simp) fun b _ => ?_
  symm
  dsimp only [finCongr_symm, finCongr_apply, Fin.val_cast]
  congr 1
  have hblt : b.val < colAtRows.size := by rw [hColAtSz]; exact b.isLt
  have hcolAt : colAtRows[b.val]'hblt =
      ((proof.colOpenings.getD q.val default).blockCols.getD b.val #[]).getD
        (proof.rowIndices.getD b.val 0) OnBytes.zeroE := by
    simp [colAtRows]
  change OnBytes.Slice.readE (colAtRows[b.val]'hblt) = _
  rw [hcolAt]
  obtain ⟨_, hPathIdx, hVerPath⟩ := hMerkles b
  have hRecQB := hRec qOp b
  dsimp only at hRecQB
  rw [← hopGet] at hRecQB
  rcases hRecQB with ⟨hPathDepth, hPathRec⟩
  let cB : Fin (KVProve.kvPaddedWidth kvBlocks[b].kvWidth) :=
    ⟨(KVProve.deriveQueryColumns
        ((KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals).2.absorbBytes
          "kv.combined" (KVProve.eArrayToBytes proof.combinedRow))
        (KVProve.kvPaddedWidth (kvBlocks.getD 0 default).kvWidth) numQueries).1[q],
      by rw [hWidth b]; exact hc⟩
  obtain ⟨pathC, hPathCIdx, hPathCDepth, hVerPathC, hPathCRec⟩ := hComm b cB
  rw [hColIdx] at hPathRec
  have hPreEq := kvProveMerkle_binding V romTr hNoCol kvBlocks[b].merkleRoot
    _ _ _ _ _ _
    (by rw [hPathDepth, hPathCDepth])
    (by rw [hPathIdx, hPathCIdx, hPathDepth, hPathCDepth])
    hVerPath hVerPathC hPathRec hPathCRec
  have hColEq : (proof.colOpenings.getD q.val default).blockCols.getD b.val #[] =
      (extracted b).colVec cB := (Prod.mk.inj (Prod.mk.inj hPreEq).2).2
  rw [hColEq]
  unfold ExtractedKVBlock.colVec
  rw [Array.getD, dif_pos (by rw [Array.size_ofFn]; exact hRows b)]
  simp [Array.getElem_ofFn, cB]

private theorem evalMLEGlE_cast {v₁ v₂ : ℕ} (h : v₁ = v₂) (arr : Array OnBytes.E)
    (r₁ : Fin v₁ → GlE) (r₂ : Fin v₂ → GlE)
    (hr : ∀ (i : Fin v₂) (hi : i.val < v₁), r₁ ⟨i.val, hi⟩ = r₂ i) :
    evalMLEGlE arr r₁ = evalMLEGlE arr r₂ := by
  subst h
  congr 1; funext i; exact hr i i.isLt

/-- **Main Novel Theorem (`kvFold_sound` — Cross-Turn Folded KV Binding Soundness):**
    If `KVProve.verifyFoldedKVOpening` accepts Turn `t`'s folded opening against `kvBlocks`
    at column challenge `r`, both the extracted past KV blocks and the proof's Merkle paths
    are recorded in ROM trace `romTr`, and execution avoids the three explicit negligible bad
    events:
    1. Merkle hash collision (`¬ Ev.HashEvent romTr`),
    2. RS proximity / query-column miss (`¬ BadKVQueryMiss`),
    3. Folding challenge collision (`¬ BadKVFoldAlpha`, cardinality `≤ kvBlocks.size - 1`),
    then for **every** past block `b : Fin kvBlocks.size`, `proof.claimedEvals[b]` equals
    the exact mathematical MLE evaluation `evalMLEGlE` of the extracted past KV row
    `(extracted b).rowArr (proof.rowIndices[b])` at `r`. -/
theorem kvFold_sound
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (fsTr : KVProve.Transcript) (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (proof : KVProve.FoldedKVOpeningProof)
    (fsTr' : KVProve.Transcript)
    (hver : KVProve.verifyFoldedKVOpening fsTr kvBlocks r numQueries proof = some fsTr')
    (extracted : ExtractedKVBlocks kvBlocks)
    (hComm : ExtractedKVBlocks.CommittedIn V romTr kvBlocks extracted)
    (hRec : FoldedOpeningRecordedIn V romTr kvBlocks proof)
    (hNonEmpty : 0 < kvBlocks.size)
    (hNoCol : ¬ Ev.HashEvent romTr)
    (hRows : ∀ b : Fin kvBlocks.size, proof.rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = (kvBlocks.getD 0 default).kvWidth)
    (hNoQueryMiss :
      let kvWidth := (kvBlocks.getD 0 default).kvWidth
      let paddedWidth := KVProve.kvPaddedWidth kvWidth
      let (alpha, tr1) :=
        KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
      let tr2 := tr1.absorbBytes "kv.combined" (KVProve.eArrayToBytes proof.combinedRow)
      let (qCols, _) := KVProve.deriveQueryColumns tr2 paddedWidth numQueries
      ¬ BadKVQueryMiss kvBlocks extracted proof.rowIndices hRows hWidth
          (onBytesEToGlE alpha) proof.combinedRow qCols)
    (hNoBadAlpha :
      let kvWidth := (kvBlocks.getD 0 default).kvWidth
      let (alpha, _) :=
        KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
      let rVec : Fin (KVProve.kvColVars kvWidth) → GlE :=
        fun i => OnBytes.Slice.readV r i.val
      ¬ BadKVFoldAlpha kvBlocks extracted proof.rowIndices hRows hWidth
          rVec proof.claimedEvals (onBytesEToGlE alpha)) :
    ∀ b : Fin kvBlocks.size,
      onBytesEToGlE (proof.claimedEvals.getD b.val OnBytes.zeroE) =
        evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
          (fun (i : Fin (KVProve.kvColVars kvBlocks[b].kvWidth)) => OnBytes.Slice.readV r i.val) := by
  have hSpec := verifyFoldedKVOpening_spec fsTr kvBlocks r numQueries proof fsTr' hNonEmpty hver
  have hColAgr := kvFold_colAgreement_of_merkle V romTr hNoCol fsTr kvBlocks r numQueries proof fsTr'
    hver extracted hComm hRec hNonEmpty
  dsimp only at hSpec hColAgr hNoQueryMiss hNoBadAlpha
  rcases hSpec with ⟨_, hEvalSz, hCombSz, hRSz, hEvalEq, _, _⟩
  set kvWidth := (kvBlocks.getD 0 default).kvWidth
  set alpha := (KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals).1
  set rVec : Fin (KVProve.kvColVars kvWidth) → GlE := fun i => OnBytes.Slice.readV r i.val
  -- 1. All columns of combinedRow agree with foldedExtractedCol
  have hAllCols : ∀ c : Fin (KVProve.kvPaddedWidth kvWidth),
      onBytesEToGlE (proof.combinedRow.getD c.val OnBytes.zeroE) =
        foldedExtractedCol extracted proof.rowIndices hRows kvWidth hWidth (onBytesEToGlE alpha) c := by
    by_contra hnot
    push Not at hnot
    exact hNoQueryMiss ⟨hnot, hColAgr hRows hWidth⟩
  -- 2. Folded evaluation equation over GlE
  have hFoldEval :
      (∑ b : Fin kvBlocks.size,
          (onBytesEToGlE alpha) ^ b.val * onBytesEToGlE (proof.claimedEvals.getD b.val OnBytes.zeroE)) =
        (∑ b : Fin kvBlocks.size,
          (onBytesEToGlE alpha) ^ b.val *
            evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
              (fun i => rVec ⟨i.val, by rw [← hWidth b]; exact i.isLt⟩)) := by
    have hEqE := OnBytes.Slice.readE_of_beq _ _ hEvalEq
    change onBytesEToGlE (KVProve.evalMLE proof.combinedRow r) =
      onBytesEToGlE (KVProve.foldPowersE alpha proof.claimedEvals) at hEqE
    have hCombSz' : proof.combinedRow.size = 2 ^ KVProve.kvColVars kvWidth := hCombSz
    rw [readE_evalMLE proof.combinedRow r hCombSz' hRSz, readE_foldPowersE] at hEqE
    have hClaimSum :
        ∑ b : Fin proof.claimedEvals.size,
          (onBytesEToGlE alpha) ^ b.val * onBytesEToGlE proof.claimedEvals[b] =
        ∑ b : Fin kvBlocks.size,
          (onBytesEToGlE alpha) ^ b.val * onBytesEToGlE (proof.claimedEvals.getD b.val OnBytes.zeroE) := by
      refine Finset.sum_equiv (finCongr hEvalSz) (fun _ => by simp) fun b _ => ?_
      simp [Array.getD, b.isLt]
    rw [hClaimSum] at hEqE
    rw [← hEqE]
    unfold evalMLEGlE
    have hterm : ∀ x : Fin (KVProve.kvColVars kvWidth) → Bool,
        OnBytes.Slice.readV proof.combinedRow (bitsToNat x) * eqPoly x rVec =
        ∑ b : Fin kvBlocks.size,
          (onBytesEToGlE alpha) ^ b.val *
            (OnBytes.Slice.readV ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
              (bitsToNat x) * eqPoly x rVec) := by
      intro x
      have hxlt : bitsToNat x < KVProve.kvPaddedWidth kvWidth := by
        unfold KVProve.kvPaddedWidth bitsToNat
        have hlt : ∀ (n : ℕ) (y : Fin n → Bool), (∑ i : Fin n, if y i then 2 ^ i.val else 0) < 2 ^ n := by
          intro n
          induction n with
          | zero => intro y; simp
          | succ n ih =>
            intro y
            rw [Fin.sum_univ_succ]
            have hmul : ∑ i : Fin n, (if y i.succ then 2 ^ (i.val + 1) else 0) =
                2 * ∑ i : Fin n, (if y i.succ then 2 ^ i.val else 0) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => ?_
              cases y i.succ <;> simp [pow_succ, Nat.mul_comm]
            have h1 := ih (fun i => y i.succ)
            have hp : 2 ^ (n + 1) = 2 * 2 ^ n := by rw [pow_succ, Nat.mul_comm]
            rw [hp]
            simp only [Fin.val_zero, pow_zero, Fin.val_succ, hmul]
            cases y 0 <;> simp <;> omega
        exact hlt _ x
      have hcol := hAllCols ⟨bitsToNat x, hxlt⟩
      change OnBytes.Slice.readV proof.combinedRow (bitsToNat x) = _ at hcol
      rw [hcol]
      unfold foldedExtractedCol
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun b _ => ?_
      have hrowRead : OnBytes.Slice.readV
          ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩) (bitsToNat x) =
          onBytesEToGlE ((extracted b).rows ⟨proof.rowIndices.getD b.val 0, hRows b⟩
            ⟨bitsToNat x, by rw [hWidth b]; exact hxlt⟩) := by
        have hltb : bitsToNat x < KVProve.kvPaddedWidth kvBlocks[b].kvWidth := by
          rw [hWidth b]; exact hxlt
        have hltb' : bitsToNat x < ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩).size := by
          rw [ExtractedKVBlock.rowArr, Array.size_ofFn]; exact hltb
        unfold OnBytes.Slice.readV
        rw [Array.getD, dif_pos hltb']
        simp [ExtractedKVBlock.rowArr]
      rw [hrowRead]
      ring
    calc ∑ x : Fin (KVProve.kvColVars kvWidth) → Bool,
            OnBytes.Slice.readV proof.combinedRow (bitsToNat x) * eqPoly x rVec
        = ∑ x : Fin (KVProve.kvColVars kvWidth) → Bool,
            ∑ b : Fin kvBlocks.size,
              (onBytesEToGlE alpha) ^ b.val *
                (OnBytes.Slice.readV ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
                  (bitsToNat x) * eqPoly x rVec) :=
          Finset.sum_congr rfl fun x _ => hterm x
      _ = ∑ b : Fin kvBlocks.size,
            ∑ x : Fin (KVProve.kvColVars kvWidth) → Bool,
              (onBytesEToGlE alpha) ^ b.val *
                (OnBytes.Slice.readV ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
                  (bitsToNat x) * eqPoly x rVec) :=
          Finset.sum_comm
      _ = ∑ b : Fin kvBlocks.size,
            (onBytesEToGlE alpha) ^ b.val *
              evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
                (fun i => rVec ⟨i.val, by rw [← hWidth b]; exact i.isLt⟩) := by
          refine Finset.sum_congr rfl fun b _ => ?_
          rw [← Finset.mul_sum]
          apply congrArg ((onBytesEToGlE alpha) ^ b.val * ·)
          have hw : KVProve.kvColVars kvWidth = KVProve.kvColVars kvBlocks[b].kvWidth := by
            rw [hWidth b]
          change evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩) rVec = _
          exact evalMLEGlE_cast hw _ rVec _ (fun _ _ => rfl)
  -- 3. Combine with ¬ BadKVFoldAlpha
  intro b
  by_contra hne
  exact hNoBadAlpha ⟨⟨b, hne⟩, hFoldEval⟩

/-- **Full-Column Corollary (`kvFold_sound_fullColumns`):**
    When `kvPaddedWidth kvWidth ≤ numQueries` (e.g., tiny synthetic models where
    `deriveQueryColumns` deterministically opens every column `0 .. paddedWidth - 1`),
    `BadKVQueryMiss` is discharged automatically — soundness depends ONLY on
    `¬ Ev.HashEvent romTr` and `¬ BadKVFoldAlpha` (at most `kvBlocks.size - 1` bad `α`). -/
theorem kvFold_sound_fullColumns
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (fsTr : KVProve.Transcript) (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (proof : KVProve.FoldedKVOpeningProof)
    (fsTr' : KVProve.Transcript)
    (hver : KVProve.verifyFoldedKVOpening fsTr kvBlocks r numQueries proof = some fsTr')
    (extracted : ExtractedKVBlocks kvBlocks)
    (hComm : ExtractedKVBlocks.CommittedIn V romTr kvBlocks extracted)
    (hRec : FoldedOpeningRecordedIn V romTr kvBlocks proof)
    (hNonEmpty : 0 < kvBlocks.size)
    (hFull : KVProve.kvPaddedWidth (kvBlocks.getD 0 default).kvWidth ≤ numQueries)
    (hNoCol : ¬ Ev.HashEvent romTr)
    (hRows : ∀ b : Fin kvBlocks.size, proof.rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = (kvBlocks.getD 0 default).kvWidth)
    (hNoBadAlpha :
      let kvWidth := (kvBlocks.getD 0 default).kvWidth
      let (alpha, _) :=
        KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
      let rVec : Fin (KVProve.kvColVars kvWidth) → GlE :=
        fun i => OnBytes.Slice.readV r i.val
      ¬ BadKVFoldAlpha kvBlocks extracted proof.rowIndices hRows hWidth
          rVec proof.claimedEvals (onBytesEToGlE alpha)) :
    ∀ b : Fin kvBlocks.size,
      onBytesEToGlE (proof.claimedEvals.getD b.val OnBytes.zeroE) =
        evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
          (fun (i : Fin (KVProve.kvColVars kvBlocks[b].kvWidth)) => OnBytes.Slice.readV r i.val) := by
  refine kvFold_sound V romTr fsTr kvBlocks r numQueries proof fsTr' hver extracted hComm hRec
    hNonEmpty hNoCol hRows hWidth ?_ hNoBadAlpha
  dsimp only
  intro hmiss
  rcases hmiss with ⟨⟨c, hcne⟩, hall⟩
  set qCols := (KVProve.deriveQueryColumns
      ((KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals).2.absorbBytes
        "kv.combined" (KVProve.eArrayToBytes proof.combinedRow))
      (KVProve.kvPaddedWidth (kvBlocks.getD 0 default).kvWidth) numQueries).1
  have hqdef : qCols =
      Array.ofFn (n := KVProve.kvPaddedWidth (kvBlocks.getD 0 default).kvWidth) fun ⟨j, _⟩ => j := by
    dsimp only [qCols]
    unfold KVProve.deriveQueryColumns
    rw [if_pos hFull]
  have hclt : c.val < qCols.size := by rw [hqdef, Array.size_ofFn]; exact c.isLt
  have hqval : qCols[c.val]'hclt = c.val := by
    simp [hqdef]
  have hcEq := hall ⟨c.val, hclt⟩ (by change qCols[c.val]'hclt < _; rw [hqval]; exact c.isLt)
  change onBytesEToGlE (proof.combinedRow.getD (qCols[c.val]'hclt) OnBytes.zeroE) =
    foldedExtractedCol extracted proof.rowIndices hRows _ hWidth _ ⟨qCols[c.val]'hclt, _⟩ at hcEq
  simp only [hqval] at hcEq
  exact hcne hcEq

private theorem bchksBound_nonneg (n k e : ℕ) : 0 ≤ Cb.bchksBound n k e := by
  unfold Cb.bchksBound
  have hm : (0 : ℝ) ≤ Cb.bchksM n k e + 1 / 2 := by
    have h3 : (3 : ℝ) ≤ Cb.bchksM n k e := le_max_right _ _
    linarith
  positivity

/-- **Probabilistic Error Bound (`kvFold_sound_probBound`):**
    Over any measure space `(Ω, μ)` (modeling the ROM / Fiat–Shamir randomness), if the
    bad-event probabilities are bounded by the Schwartz–Zippel folding error
    `(numPastBlocks - 1) / |GlE|`, Johnson-radius RS proximity error `bchksBound / |GlE|`,
    query-miss error `((n - e)/n)^numQueries`, and Merkle collision error `εMerkle`, then
    the total probability of a cheating folded KV opening is at most
    `ENNReal.ofReal (kvFoldErrorBound numPastBlocks n k e numQueries εMerkle)`. -/
theorem kvFold_sound_probBound
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (numPastBlocks n k e numQueries : ℕ) (εMerkle : ℝ)
    (hεM : 0 ≤ εMerkle)
    (BadMerkle BadRS BadQuery BadAlpha CheatEvent : Set Ω)
    (hSub : CheatEvent ⊆ BadMerkle ∪ BadRS ∪ BadQuery ∪ BadAlpha)
    (hMerkle : μ BadMerkle ≤ ENNReal.ofReal εMerkle)
    (hRS : μ BadRS ≤ ENNReal.ofReal (Cb.bchksBound n k e / (Fintype.card GlE : ℝ)))
    (hQuery : μ BadQuery ≤ ENNReal.ofReal (((n - e : ℕ) : ℝ) ^ numQueries / (n : ℝ) ^ numQueries))
    (hAlpha : μ BadAlpha ≤ ENNReal.ofReal (((numPastBlocks - 1 : ℕ) : ℝ) / (Fintype.card GlE : ℝ))) :
    μ CheatEvent ≤ ENNReal.ofReal (kvFoldErrorBound numPastBlocks n k e numQueries εMerkle) := by
  have h1 : 0 ≤ ((numPastBlocks - 1 : ℕ) : ℝ) / (Fintype.card GlE : ℝ) := by positivity
  have h2 : 0 ≤ Cb.bchksBound n k e / (Fintype.card GlE : ℝ) :=
    div_nonneg (bchksBound_nonneg n k e) (Nat.cast_nonneg _)
  have h3 : 0 ≤ ((n - e : ℕ) : ℝ) ^ numQueries / (n : ℝ) ^ numQueries := by positivity
  calc μ CheatEvent
      ≤ μ (BadMerkle ∪ BadRS ∪ BadQuery ∪ BadAlpha) := MeasureTheory.measure_mono hSub
    _ ≤ μ (BadMerkle ∪ BadRS ∪ BadQuery) + μ BadAlpha := MeasureTheory.measure_union_le _ _
    _ ≤ (μ (BadMerkle ∪ BadRS) + μ BadQuery) + μ BadAlpha :=
        add_le_add (MeasureTheory.measure_union_le _ _) le_rfl
    _ ≤ ((μ BadMerkle + μ BadRS) + μ BadQuery) + μ BadAlpha :=
        add_le_add (add_le_add (MeasureTheory.measure_union_le _ _) le_rfl) le_rfl
    _ ≤ ((ENNReal.ofReal εMerkle +
          ENNReal.ofReal (Cb.bchksBound n k e / (Fintype.card GlE : ℝ))) +
          ENNReal.ofReal (((n - e : ℕ) : ℝ) ^ numQueries / (n : ℝ) ^ numQueries)) +
          ENNReal.ofReal (((numPastBlocks - 1 : ℕ) : ℝ) / (Fintype.card GlE : ℝ)) :=
        add_le_add (add_le_add (add_le_add hMerkle hRS) hQuery) hAlpha
    _ = ENNReal.ofReal (kvFoldErrorBound numPastBlocks n k e numQueries εMerkle) := by
        unfold kvFoldErrorBound
        rw [← ENNReal.ofReal_add hεM h2,
            ← ENNReal.ofReal_add (add_nonneg hεM h2) h3,
            ← ENNReal.ofReal_add (add_nonneg (add_nonneg hεM h2) h3) h1]
        congr 1
        ring

end KVProve.Soundness
