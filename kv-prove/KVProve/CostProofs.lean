import KVProve.CostModel
import KVProve.Prover

/-!
# Extrinsic Code ↔ `CostModel` Soundness Theorems (`KVProve/CostProofs.lean`)

Machine-checked extrinsic Lean 4 theorems (zero Mathlib, zero `sorry`, standard axioms only)
directly linking the executable Milestone 3b prover functions (`MerkleTree.openCol`,
`proveSumcheck`, `commitKVBlock`, `proveFoldedKVOpening`, `commitWeights`,
`proveWeightOpening`, `proveWeightRowOpening`, `proveBatchMatMul`, `proveLogUp`,
`proveFits16LogUp`, `proveRMSNormChunk`, `proveLayerTurn`, `proveTurn`) to the exact
algebraic formulas in `KVProve/CostModel.lean` (`m3bBaselineTurnCost`).

Strictly obeys the Milestone 3.06 Ground-Truth Rule: the Milestone 3b prover is proved
as-is with zero modifications.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Arithmetic & Fold Helper Lemmas -/

theorem kvColVars_eq_log2Ceil (n : Nat) : kvColVars n = log2Ceil n := rfl

theorem dimVars_eq_log2Ceil (n : Nat) : dimVars n = log2Ceil n := rfl

theorem log2_two_pow (d : Nat) : Nat.log2 (2 ^ d) = d := by
  have hpos : 2 ^ d ≠ 0 := Nat.ne_of_gt (Nat.two_pow_pos d)
  have hle : d ≤ Nat.log2 (2 ^ d) := (Nat.le_log2 hpos).mpr (Nat.le_refl _)
  have hlt : Nat.log2 (2 ^ d) < d + 1 := (Nat.log2_lt hpos).mpr (by
    rw [Nat.pow_succ]
    have := Nat.two_pow_pos d
    omega)
  omega

theorem log2Ceil_two_pow (d : Nat) : log2Ceil (2 ^ d) = d := by
  unfold log2Ceil
  cases d with
  | zero => simp
  | succ k =>
    have hge2 : 2 ≤ 2 ^ (k + 1) := by
      rw [Nat.pow_succ]
      have := Nat.two_pow_pos k
      omega
    have hnotle : ¬ (2 ^ (k + 1) ≤ 1) := by omega
    rw [if_neg hnotle]
    have hne : 2 ^ (k + 1) - 1 ≠ 0 := by omega
    have hlow : 2 ^ k ≤ 2 ^ (k + 1) - 1 := by
      rw [Nat.pow_succ]
      have := Nat.two_pow_pos k
      omega
    have hhigh : 2 ^ (k + 1) - 1 < 2 ^ (k + 1) := by omega
    have h1 : k ≤ Nat.log2 (2 ^ (k + 1) - 1) := (Nat.le_log2 hne).mpr hlow
    have h2 : Nat.log2 (2 ^ (k + 1) - 1) < k + 1 := (Nat.log2_lt hne).mpr hhigh
    omega

private theorem list_foldl_add_shift {α : Type} (xs : List α) (f : α → Nat) (init : Nat) :
    xs.foldl (fun acc x => acc + f x) init = init + xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (init + f x), ih (f x)]
    omega

private theorem list_foldl_add_const {α : Type} (xs : List α) (f : α → Nat) (c : Nat)
    (hf : ∀ x ∈ xs, f x = c) :
    xs.foldl (fun acc x => acc + f x) 0 = xs.length * c := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, Nat.zero_add, List.length_cons]
    rw [list_foldl_add_shift]
    have hx : f x = c := hf x (List.Mem.head _)
    have hrest : rest.foldl (fun acc y => acc + f y) 0 = rest.length * c :=
      ih (fun y hy => hf y (List.Mem.tail _ hy))
    rw [hx, hrest, Nat.succ_mul]
    omega

private theorem array_foldl_add_const {α : Type} (xs : Array α) (f : α → Nat) (c : Nat)
    (hf : ∀ x ∈ xs.toList, f x = c) :
    xs.foldl (fun acc x => acc + f x) 0 = xs.size * c := by
  rw [← Array.foldl_toList]
  simpa [Array.length_toList] using list_foldl_add_const xs.toList f c hf

private theorem list_foldl_add_congr {α : Type} (xs : List α) (f g : α → Nat) (init : Nat)
    (h : ∀ x ∈ xs, f x = g x) :
    xs.foldl (fun acc x => acc + f x) init = xs.foldl (fun acc x => acc + g x) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.foldl_cons]
    rw [h x (List.Mem.head _)]
    exact ih _ (fun y hy => h y (List.Mem.tail _ hy))

private theorem list_foldl_map {α β γ : Type} (xs : List α) (g : α → β) (f : γ → β → γ) (init : γ) :
    (xs.map g).foldl f init = xs.foldl (fun acc a => f acc (g a)) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.foldl_cons]
    exact ih _

private theorem array_foldl_map {α β γ : Type} (xs : Array α) (g : α → β) (f : γ → β → γ) (init : γ) :
    (xs.map g).foldl f init = xs.foldl (fun acc a => f acc (g a)) init := by
  rw [← Array.foldl_toList, ← Array.foldl_toList, Array.toList_map]
  exact list_foldl_map xs.toList g f init

private theorem array_getD_eq {α : Type} (a : Array α) (i : Nat) (d : α) (h : i < a.size) :
    a.getD i d = a[i]'h := by
  simp [Array.getD, h]

private theorem list_foldl_add_mul_left {α : Type} (xs : List α) (k : Nat) (f : α → Nat) :
    xs.foldl (fun acc x => acc + k * f x) 0 = k * xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [list_foldl_add_shift rest (fun y => k * f y), list_foldl_add_shift rest f, ih, Nat.mul_add]

/-! ## 2. Merkle & Sumcheck Primitive Extrinsic Theorems -/

private theorem buildMerkleLevels_ne_nil' (d : Nat) (layer : Array ByteArray) :
    buildMerkleLevels d layer ≠ [] := by
  cases d <;> simp [buildMerkleLevels]

private theorem openMerkleLevels_build_length (d : Nat) (layer : Array ByteArray) (idx : Nat) :
    (openMerkleLevels idx (buildMerkleLevels d layer)).length = d := by
  induction d generalizing layer idx with
  | zero => simp [buildMerkleLevels, openMerkleLevels]
  | succ d ih =>
    have hne := buildMerkleLevels_ne_nil' d (merkleParentLayer layer)
    cases hrest : buildMerkleLevels d (merkleParentLayer layer) with
    | nil => exact absurd hrest hne
    | cons hd tl =>
      simp only [buildMerkleLevels, hrest, openMerkleLevels, List.length_cons]
      have hih := ih (merkleParentLayer layer) (idx / 2)
      rw [hrest] at hih
      omega

/-- **Extrinsic Theorem (`merkle_openCol_siblings_size`):**
    For any array of column payloads `cols` and any column index `colIdx`,
    `((MerkleTree.build cols).openCol colIdx).siblings.size = log2Ceil cols.size`. -/
theorem merkle_openCol_siblings_size (cols : Array ByteArray) (colIdx : Nat) :
    ((MerkleTree.build cols).openCol colIdx).siblings.size = log2Ceil cols.size := by
  unfold MerkleTree.build MerkleTree.openCol log2Ceil
  simp only [List.size_toArray]
  exact openMerkleLevels_build_length _ _ colIdx

/-- Exact byte size of a `MerklePath` produced by `MerkleTree.openCol`. -/
theorem merkle_openCol_bytes_eq (cols : Array ByteArray) (colIdx : Nat) :
    merklePathBytes ((MerkleTree.build cols).openCol colIdx) =
      concreteMerklePathBytes (log2Ceil cols.size) := by
  unfold merklePathBytes concreteMerklePathBytes
  rw [merkle_openCol_siblings_size]

/-- Exact BLAKE2b hash count of a `MerklePath` produced by `MerkleTree.openCol`. -/
theorem merkle_openCol_hashes_eq (cols : Array ByteArray) (colIdx : Nat) :
    1 + ((MerkleTree.build cols).openCol colIdx).siblings.size =
      concreteMerklePathHashes (log2Ceil cols.size) := by
  unfold concreteMerklePathHashes
  rw [merkle_openCol_siblings_size]

private theorem proveSumcheckRec_rounds_length (v : Nat) (tr : Transcript) (a b : Array E) :
    (proveSumcheckRec v tr a b).1.length = v := by
  induction v generalizing tr a b with
  | zero => rfl
  | succ v ih =>
    unfold proveSumcheckRec
    dsimp only
    rw [List.length_cons, ih]

/-- **Extrinsic Theorem (`proveSumcheck_rounds_size`):**
    For any power-of-two array `a` (`a.size = 2 ^ numVars`), `proveSumcheck tr a b`
    produces exactly `numVars` Sumcheck rounds. -/
theorem proveSumcheck_rounds_size (tr : Transcript) (a b : Array E) (numVars : Nat)
    (ha : a.size = 2 ^ numVars) :
    (proveSumcheck tr a b).1.rounds.size = numVars := by
  unfold proveSumcheck
  dsimp only
  rw [List.size_toArray, proveSumcheckRec_rounds_length, ha, log2_two_pow]

/-- Exact round count when proving Sumcheck over `padToPow2E xs`. -/
theorem proveSumcheck_padToPow2_rounds_size (tr : Transcript) (xs b : Array E) :
    (proveSumcheck tr (padToPow2E xs).2 b).1.rounds.size = log2Ceil xs.size := by
  apply proveSumcheck_rounds_size
  unfold padToPow2E log2Ceil
  simp

private theorem deriveQueryColumns_go_size (paddedWidth k : Nat) (t : Transcript) (acc : Array Nat) :
    (deriveQueryColumns.go paddedWidth k t acc).1.size = acc.size + k := by
  induction k generalizing t acc with
  | zero => simp [deriveQueryColumns.go]
  | succ k ih =>
    unfold deriveQueryColumns.go
    dsimp only
    rw [ih]
    simp only [Array.size_push]
    omega

/-- **Extrinsic Theorem (`deriveQueryColumns_size`):**
    `deriveQueryColumns` always produces `concreteQueryCount paddedWidth numQueries` column indices. -/
theorem deriveQueryColumns_size (tr : Transcript) (paddedWidth numQueries : Nat) :
    (deriveQueryColumns tr paddedWidth numQueries).1.size =
      concreteQueryCount paddedWidth numQueries := by
  unfold deriveQueryColumns concreteQueryCount
  split
  · next h =>
    simp [Nat.min_eq_left h]
  · next h =>
    have hlt : numQueries < paddedWidth := by omega
    rw [deriveQueryColumns_go_size]
    simp [Nat.min_eq_right (Nat.le_of_lt hlt)]

private theorem challengeNat_lt (tr : Transcript) (tag : String) (bound : Nat) (hpos : 0 < bound) :
    (tr.challengeNat tag bound).1 < bound := by
  unfold Transcript.challengeNat
  have hne : (bound == 0) = false := beq_false_of_ne (Nat.ne_of_gt hpos)
  simp only [hne, Bool.false_eq_true, ↓reduceIte]
  exact Nat.mod_lt _ hpos

private theorem deriveQueryColumns_go_mem_lt (paddedWidth k : Nat) (hpos : 0 < paddedWidth)
    (t : Transcript) (acc : Array Nat) (hacc : ∀ c ∈ acc.toList, c < paddedWidth) :
    ∀ c ∈ (deriveQueryColumns.go paddedWidth k t acc).1.toList, c < paddedWidth := by
  induction k generalizing t acc with
  | zero =>
    simpa [deriveQueryColumns.go] using hacc
  | succ k ih =>
    unfold deriveQueryColumns.go
    dsimp only
    apply ih
    intro c hc
    rw [Array.toList_push, List.mem_append, List.mem_singleton] at hc
    rcases hc with hc | rfl
    · exact hacc c hc
    · exact challengeNat_lt t "kv.qcol" paddedWidth hpos

/-- Every column index returned by `deriveQueryColumns` is strictly less than `paddedWidth`. -/
theorem deriveQueryColumns_mem_lt (tr : Transcript) (paddedWidth numQueries : Nat)
    (hpos : 0 < paddedWidth) :
    ∀ c ∈ (deriveQueryColumns tr paddedWidth numQueries).1.toList, c < paddedWidth := by
  unfold deriveQueryColumns
  split
  · intro c hc
    rw [Array.toList_ofFn] at hc
    rw [List.mem_ofFn] at hc
    rcases hc with ⟨⟨j, hj⟩, rfl⟩
    exact hj
  · apply deriveQueryColumns_go_mem_lt paddedWidth numQueries hpos tr #[]
    intro c hc
    simp at hc

/-! ## 3. `KVCommit` Extrinsic Theorems -/

/-- Well-formedness invariant satisfied by every warm `ProverKVBlock` produced by `commitKVBlock`. -/
structure ProverKVBlockWF (blk : ProverKVBlock) (kvWidth numRows : Nat) : Prop where
  paddedWidth_eq : blk.paddedWidth = 2 ^ log2Ceil kvWidth
  cols_size : blk.cols.size = 2 ^ log2Ceil kvWidth
  col_sizes : ∀ c, (hc : c < blk.cols.size) → (blk.cols[c]'hc).size = numRows
  salts_size : blk.colSalts.size = 2 ^ log2Ceil kvWidth
  openCol_siblings : ∀ colIdx, (blk.tree.openCol colIdx).siblings.size = log2Ceil kvWidth

/-- **Extrinsic Theorem (`commitKVBlock_wf`):**
    Every `ProverKVBlock` produced by `commitKVBlock` satisfies `ProverKVBlockWF`. -/
theorem commitKVBlock_wf (newBlocks : Array LayerKV) (turnIndex startPos kvWidth : Nat)
    (blindingRows : Nat) (turnSeed : ByteArray) :
    let (commit, pblk) := commitKVBlock newBlocks turnIndex startPos kvWidth blindingRows turnSeed
    ProverKVBlockWF pblk kvWidth commit.committedRows := by
  dsimp only [commitKVBlock]
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · simp [kvPaddedWidth, kvColVars_eq_log2Ceil]
  · intro c hc
    simp
  · simp [kvPaddedWidth, kvColVars_eq_log2Ceil]
  · intro colIdx
    rw [merkle_openCol_siblings_size]
    simp [kvPaddedWidth, kvColVars_eq_log2Ceil, log2Ceil_two_pow]

/-- **Extrinsic Theorem (`commitKVBlock_rows_eq_costModel`):**
    For any `Settings`, `chunkLen`, `blindingRows`, and `newBlocks` with `newBlocks.size = s.layers`
    and `tokenCount = chunkLen`, `(commitKVBlock ...).1.committedRows` equals `CostModel`'s exact
    `kvRowsCommitted` formula. -/
theorem commitKVBlock_rows_eq_costModel (s : Settings) (newBlocks : Array LayerKV)
    (turnIndex startPos chunkLen blindingRows pastBlocks exTableLen numQueries : Nat)
    (activeTableSizes : Array Nat) (turnSeed : ByteArray)
    (hLayers : newBlocks.size = s.layers)
    (hTok : ∀ (h : 0 < newBlocks.size), (newBlocks[0]'h).keys.size = chunkLen) :
    (commitKVBlock newBlocks turnIndex startPos s.keyValueWidth blindingRows turnSeed).1.committedRows =
      (m3bBaselineTurnCost s pastBlocks chunkLen exTableLen blindingRows numQueries
        activeTableSizes ProverConfig.m3bBaseline).kvRowsCommitted := by
  rw [m3bBaseline_kvRowsCommitted_eq]
  unfold commitKVBlock
  dsimp only
  split
  · next h =>
    rw [hLayers, hTok h]
  · next h =>
    have h0 : newBlocks.size = 0 := by omega
    rw [h0] at hLayers
    rw [← hLayers]
    simp

/-- **Extrinsic Theorem (`proveFoldedKVOpening_hashes_eq_costModel`):**
    For any array `pastBlocks` whose blocks all have width `kvWidth` and Merkle depth
    `log2Ceil kvWidth`, `foldedKVOpeningHashes (proveFoldedKVOpening ...)` equals
    `CostModel`'s exact `concreteFoldedKVOpenHashes kvWidth pastBlocks.size numQueries`. -/
theorem proveFoldedKVOpening_hashes_eq_costModel
    (tr : Transcript) (pastBlocks : Array ProverKVBlock)
    (rowIndices : Array Nat) (r : Array E) (kvWidth numQueries : Nat)
    (hPadded : ∀ b, (hb : b < pastBlocks.size) → (pastBlocks[b]'hb).paddedWidth = 2 ^ log2Ceil kvWidth)
    (hDepth : ∀ b, (hb : b < pastBlocks.size) →
      ∀ colIdx, ((pastBlocks[b]'hb).tree.openCol colIdx).siblings.size = log2Ceil kvWidth) :
    foldedKVOpeningHashes (proveFoldedKVOpening tr pastBlocks rowIndices r numQueries).1 =
      concreteFoldedKVOpenHashes kvWidth pastBlocks.size numQueries := by
  unfold proveFoldedKVOpening foldedKVOpeningHashes concreteFoldedKVOpenHashes
  by_cases h0 : pastBlocks.size = 0
  · simp [h0]
  · have hbeq : (pastBlocks.size == 0) = false := beq_false_of_ne h0
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
    have hpos : 0 < pastBlocks.size := Nat.pos_of_ne_zero h0
    have hpad0 : (pastBlocks.getD 0 default).paddedWidth = 2 ^ log2Ceil kvWidth := by
      simpa [Array.getD, hpos] using hPadded 0 hpos
    rw [hpad0]
    rw [array_foldl_map]
    have hInner : ∀ (trQ : Transcript) (colIdx : Nat),
        colIdx ∈ (deriveQueryColumns trQ (2 ^ log2Ceil kvWidth) numQueries).1.toList →
        (pastBlocks.map fun blk => blk.tree.openCol colIdx).foldl
          (fun a mp => a + 1 + mp.siblings.size) 0 =
        pastBlocks.size * concreteMerklePathHashes (log2Ceil kvWidth) := by
      intro _ colIdx _
      rw [← Array.foldl_toList, Array.toList_map]
      have hStep : (pastBlocks.toList.map fun blk => blk.tree.openCol colIdx).foldl
            (fun a mp => a + 1 + mp.siblings.size) 0 =
          (pastBlocks.toList.map fun blk => blk.tree.openCol colIdx).foldl
            (fun a mp => a + (1 + mp.siblings.size)) 0 := by
        have hEq : (fun a (mp : MerklePath) => a + 1 + mp.siblings.size) =
            (fun a (mp : MerklePath) => a + (1 + mp.siblings.size)) := by
          funext a mp; omega
        rw [hEq]
      rw [hStep, list_foldl_map]
      have hConst : pastBlocks.toList.foldl (fun acc blk => acc + (1 + (blk.tree.openCol colIdx).siblings.size)) 0 =
          pastBlocks.toList.length * concreteMerklePathHashes (log2Ceil kvWidth) := by
        apply list_foldl_add_const
        intro blk hblk
        rw [List.mem_iff_getElem] at hblk
        rcases hblk with ⟨i, hi, rfl⟩
        have hi' : i < pastBlocks.size := by simpa using hi
        simp only [Array.getElem_toList, concreteMerklePathHashes]
        rw [hDepth i hi' colIdx]
      simpa [Array.length_toList] using hConst
    rw [array_foldl_add_const _ _ (pastBlocks.size * concreteMerklePathHashes (log2Ceil kvWidth)) (hInner _)]
    rw [deriveQueryColumns_size, Nat.mul_assoc]

/-- **Extrinsic Theorem (`proveFoldedKVOpening_bytes_eq_costModel`):**
    For any uniform array `pastBlocks` whose blocks all satisfy `ProverKVBlockWF blk kvWidth blkRows`
    and `rowIndices.size = pastBlocks.size`, `foldedKVOpeningBytes (proveFoldedKVOpening ...)` equals
    `CostModel`'s exact uncompacted `extE24` formula
    `concreteFoldedKVOpenBytes kvWidth pastBlocks.size (pastBlocks.size * blkRows) numQueries .extE24`. -/
theorem proveFoldedKVOpening_bytes_eq_costModel
    (tr : Transcript) (pastBlocks : Array ProverKVBlock)
    (rowIndices : Array Nat) (r : Array E) (kvWidth blkRows numQueries : Nat)
    (hRowIdx : rowIndices.size = pastBlocks.size)
    (hWF : ∀ b, (hb : b < pastBlocks.size) → ProverKVBlockWF (pastBlocks[b]'hb) kvWidth blkRows) :
    foldedKVOpeningBytes (proveFoldedKVOpening tr pastBlocks rowIndices r numQueries).1 =
      concreteFoldedKVOpenBytes kvWidth pastBlocks.size (pastBlocks.size * blkRows) numQueries .extE24 := by
  unfold proveFoldedKVOpening foldedKVOpeningBytes concreteFoldedKVOpenBytes kvLeafElemBytes
  by_cases h0 : pastBlocks.size = 0
  · simp [h0]
  · have hbeq : (pastBlocks.size == 0) = false := beq_false_of_ne h0
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
    have hpos : 0 < pastBlocks.size := Nat.pos_of_ne_zero h0
    have hpad0 : (pastBlocks.getD 0 default).paddedWidth = 2 ^ log2Ceil kvWidth := by
      have hwf0 := hWF 0 hpos
      simpa [Array.getD, hpos] using hwf0.paddedWidth_eq
    rw [hpad0]
    simp only [hRowIdx, Array.size_ofFn]
    rw [array_foldl_map]
    generalize htrQ :
      ((absorbFoldedStatement tr (pastBlocks.map (·.commitment)) rowIndices r
          (Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
            evalMLE ((pastBlocks.getD b default).rows.getD (rowIndices.getD b 0) #[]) r)).2.absorbBytes
        "kv.combined" _) = trQ
    have hqLt : ∀ colIdx ∈ (deriveQueryColumns trQ (2 ^ log2Ceil kvWidth) numQueries).1.toList,
        colIdx < 2 ^ log2Ceil kvWidth :=
      deriveQueryColumns_mem_lt trQ (2 ^ log2Ceil kvWidth) numQueries (Nat.two_pow_pos _)
    have hOuter :
        (deriveQueryColumns trQ (2 ^ log2Ceil kvWidth) numQueries).1.foldl
          (fun acc colIdx =>
            acc + 8 +
              (pastBlocks.map fun blk => blk.cols.getD colIdx #[]).foldl (fun a c => a + 24 * c.size) 0 +
              32 * (pastBlocks.map fun blk => blk.colSalts.getD colIdx ByteArray.empty).size +
              (pastBlocks.map fun blk => blk.tree.openCol colIdx).foldl
                (fun a mp => a + merklePathBytes mp) 0) 0 =
        (deriveQueryColumns trQ (2 ^ log2Ceil kvWidth) numQueries).1.size *
          (8 + 24 * (pastBlocks.size * blkRows) + 32 * pastBlocks.size +
            pastBlocks.size * concreteMerklePathBytes (log2Ceil kvWidth)) := by
      have hReassoc :
          (fun acc colIdx =>
            acc + 8 +
              (pastBlocks.map fun blk => blk.cols.getD colIdx #[]).foldl (fun a c => a + 24 * c.size) 0 +
              32 * (pastBlocks.map fun blk => blk.colSalts.getD colIdx ByteArray.empty).size +
              (pastBlocks.map fun blk => blk.tree.openCol colIdx).foldl
                (fun a mp => a + merklePathBytes mp) 0) =
          (fun acc colIdx =>
            acc + (8 +
              (pastBlocks.map fun blk => blk.cols.getD colIdx #[]).foldl (fun a c => a + 24 * c.size) 0 +
              32 * (pastBlocks.map fun blk => blk.colSalts.getD colIdx ByteArray.empty).size +
              (pastBlocks.map fun blk => blk.tree.openCol colIdx).foldl
                (fun a mp => a + merklePathBytes mp) 0)) := by
        funext acc colIdx; omega
      rw [hReassoc]
      apply array_foldl_add_const
      intro colIdx hcol
      have hcolLt : colIdx < 2 ^ log2Ceil kvWidth := hqLt colIdx hcol
      have hColsSum :
          (pastBlocks.map fun blk => blk.cols.getD colIdx #[]).foldl (fun a c => a + 24 * c.size) 0 =
          24 * (pastBlocks.size * blkRows) := by
        rw [array_foldl_map]
        have hConst :
            pastBlocks.foldl (fun a blk => a + 24 * (blk.cols.getD colIdx #[]).size) 0 =
            pastBlocks.size * (24 * blkRows) := by
          apply array_foldl_add_const
          intro blk hblk
          rw [List.mem_iff_getElem] at hblk
          rcases hblk with ⟨i, hi, rfl⟩
          have hi' : i < pastBlocks.size := by simpa using hi
          have hwf := hWF i hi'
          have hclt : colIdx < (pastBlocks[i]'hi').cols.size := by rw [hwf.cols_size]; exact hcolLt
          simp only [Array.getElem_toList]
          rw [array_getD_eq _ _ _ hclt, hwf.col_sizes colIdx hclt]
        rw [hConst]
        rw [← Nat.mul_assoc, Nat.mul_comm pastBlocks.size 24, Nat.mul_assoc]
      have hSaltsSz : (pastBlocks.map fun blk => blk.colSalts.getD colIdx ByteArray.empty).size =
          pastBlocks.size := by simp
      have hPathsSum :
          (pastBlocks.map fun blk => blk.tree.openCol colIdx).foldl
            (fun a mp => a + merklePathBytes mp) 0 =
          pastBlocks.size * concreteMerklePathBytes (log2Ceil kvWidth) := by
        rw [array_foldl_map]
        apply array_foldl_add_const
        intro blk hblk
        rw [List.mem_iff_getElem] at hblk
        rcases hblk with ⟨i, hi, rfl⟩
        have hi' : i < pastBlocks.size := by simpa using hi
        have hwf := hWF i hi'
        simp only [Array.getElem_toList, merklePathBytes, concreteMerklePathBytes]
        rw [hwf.openCol_siblings colIdx]
      rw [hColsSum, hSaltsSz, hPathsSum]
    rw [hOuter, deriveQueryColumns_size]

/-! ## 4. `WeightCommit` Extrinsic Theorems -/

/-- Well-formedness invariant for a committed `ProverWeightMatrix` of shape `rows × cols`. -/
structure ProverWeightMatrixWF (pm : ProverWeightMatrix) (rows cols : Nat) : Prop where
  rows_eq : pm.rows = rows
  cols_eq : pm.cols = cols
  paddedRows_eq : pm.paddedRows = 2 ^ log2Ceil rows
  paddedCols_eq : pm.paddedCols = 2 ^ log2Ceil cols
  colMajor_size : pm.colMajor.size = 2 ^ log2Ceil cols
  colMajor_sizes : ∀ c, (hc : c < pm.colMajor.size) → (pm.colMajor[c]'hc).size = 2 ^ log2Ceil rows
  openCol_siblings : ∀ colIdx, (pm.tree.openCol colIdx).siblings.size = log2Ceil cols

/-- **Extrinsic Theorem (`commitSingleMatrix_wf`):**
    Every matrix produced by `commitSingleMatrix` satisfies `ProverWeightMatrixWF`. -/
theorem commitSingleMatrix_wf (matIdx rows cols : Nat) (mat : Matrix) (seed : ByteArray) :
    ProverWeightMatrixWF (commitSingleMatrix matIdx rows cols mat seed) rows cols := by
  unfold commitSingleMatrix
  refine ⟨rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
  · simp [dimPadded, dimVars_eq_log2Ceil]
  · intro c hc
    simp [dimPadded, dimVars_eq_log2Ceil]
  · intro colIdx
    rw [merkle_openCol_siblings_size]
    simp [dimPadded, dimVars_eq_log2Ceil, log2Ceil_two_pow]

/-- **Extrinsic Theorem (`proveWeightOpening_hashes_eq`):**
    For any `ProverWeights` with top-tree depth `topDepth` and well-formed matrix `matIdx` of
    shape `rows × cols`, `weightOpeningHashes (proveWeightOpening ...)` equals
    `CostModel.concreteWeightOpenHashes topDepth cols numQueries`. -/
theorem proveWeightOpening_hashes_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rows cols topDepth numQueries : Nat) (rRow rCol : Array E)
    (hTop : ∀ idx, (pw.topTree.openCol idx).siblings.size = topDepth)
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    weightOpeningHashes (proveWeightOpening tr pw matIdx rRow rCol numQueries).1 =
      concreteWeightOpenHashes topDepth cols numQueries := by
  unfold proveWeightOpening weightOpeningHashes concreteWeightOpenHashes concreteMerklePathHashes
  dsimp only
  rw [hTop, hPM.paddedCols_eq, array_foldl_map]
  have hReassoc :
      (fun acc colIdx => acc + 1 + ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size) =
      (fun acc colIdx => acc + (1 + ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size)) := by
    funext acc colIdx; omega
  rw [hReassoc]
  rw [array_foldl_add_const _ _ (1 + log2Ceil cols) (fun colIdx _ => by rw [hPM.openCol_siblings colIdx])]
  rw [deriveQueryColumns_size]

/-- **Extrinsic Theorem (`proveWeightOpening_bytes_eq`):**
    Exact byte-count equality for `weightOpeningBytes (proveWeightOpening ...)` matching
    `CostModel.concreteWeightOpenBytes topDepth rows cols numQueries`. -/
theorem proveWeightOpening_bytes_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rows cols topDepth numQueries : Nat) (rRow rCol : Array E)
    (hTop : ∀ idx, (pw.topTree.openCol idx).siblings.size = topDepth)
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    weightOpeningBytes (proveWeightOpening tr pw matIdx rRow rCol numQueries).1 =
      concreteWeightOpenBytes topDepth rows cols numQueries := by
  unfold proveWeightOpening weightOpeningBytes concreteWeightOpenBytes
  unfold merklePathBytes concreteMerklePathBytes
  dsimp only
  rw [hTop, hPM.paddedCols_eq, Array.size_ofFn, array_foldl_map]
  have hReassoc :
      (fun acc colIdx =>
        acc + 8 + 24 * ((pw.matrices.getD matIdx default).colMajor.getD colIdx #[]).size + 32 +
          (8 + 32 * ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size)) =
      (fun acc colIdx =>
        acc + (8 + 24 * ((pw.matrices.getD matIdx default).colMajor.getD colIdx #[]).size + 32 +
          (8 + 32 * ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size))) := by
    funext acc colIdx; omega
  rw [hReassoc]
  have hFold : ∀ (trQ : Transcript),
      (deriveQueryColumns trQ (2 ^ log2Ceil cols) numQueries).1.foldl
        (fun acc colIdx =>
          acc + (8 + 24 * ((pw.matrices.getD matIdx default).colMajor.getD colIdx #[]).size + 32 +
            (8 + 32 * ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size))) 0 =
      concreteQueryCount (2 ^ log2Ceil cols) numQueries *
        (8 + 24 * 2 ^ log2Ceil rows + 32 + (8 + 32 * log2Ceil cols)) := by
    intro trQ
    rw [array_foldl_add_const _ _ (8 + 24 * 2 ^ log2Ceil rows + 32 + (8 + 32 * log2Ceil cols))]
    · rw [deriveQueryColumns_size]
    · intro colIdx hcol
      have hqLt := deriveQueryColumns_mem_lt trQ (2 ^ log2Ceil cols) numQueries (Nat.two_pow_pos _) colIdx hcol
      have hclt : colIdx < (pw.matrices.getD matIdx default).colMajor.size := by
        rw [hPM.colMajor_size]; exact hqLt
      rw [array_getD_eq _ _ _ hclt, hPM.colMajor_sizes colIdx hclt, hPM.openCol_siblings colIdx]
  rw [hFold]

/-- **Extrinsic Theorem (`proveWeightRowOpening_hashes_eq`):**
    Exact Merkle hash count for `weightRowOpeningHashes (proveWeightRowOpening ...)`. -/
theorem proveWeightRowOpening_hashes_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rowIdx rows cols topDepth numQueries : Nat) (claimedRow : Array E)
    (hTop : ∀ idx, (pw.topTree.openCol idx).siblings.size = topDepth)
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    weightRowOpeningHashes (proveWeightRowOpening tr pw matIdx rowIdx claimedRow numQueries).1 =
      concreteWeightRowOpenHashes topDepth cols numQueries := by
  unfold proveWeightRowOpening weightRowOpeningHashes concreteWeightRowOpenHashes concreteMerklePathHashes
  dsimp only
  rw [hTop, hPM.paddedCols_eq, array_foldl_map]
  have hReassoc :
      (fun acc colIdx => acc + 1 + ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size) =
      (fun acc colIdx => acc + (1 + ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size)) := by
    funext acc colIdx; omega
  rw [hReassoc]
  rw [array_foldl_add_const _ _ (1 + log2Ceil cols) (fun colIdx _ => by rw [hPM.openCol_siblings colIdx])]
  rw [deriveQueryColumns_size]

/-- **Extrinsic Theorem (`proveWeightRowOpening_bytes_eq`):**
    Exact byte count for `weightRowOpeningBytes (proveWeightRowOpening ...)`. -/
theorem proveWeightRowOpening_bytes_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rowIdx rows cols topDepth numQueries : Nat) (claimedRow : Array E)
    (hTop : ∀ idx, (pw.topTree.openCol idx).siblings.size = topDepth)
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    weightRowOpeningBytes (proveWeightRowOpening tr pw matIdx rowIdx claimedRow numQueries).1 =
      concreteWeightRowOpenBytes topDepth rows cols numQueries := by
  unfold proveWeightRowOpening weightRowOpeningBytes concreteWeightRowOpenBytes
  unfold merklePathBytes concreteMerklePathBytes
  dsimp only
  rw [hTop, hPM.paddedCols_eq, array_foldl_map]
  have hReassoc :
      (fun acc colIdx =>
        acc + 8 + 24 * ((pw.matrices.getD matIdx default).colMajor.getD colIdx #[]).size + 32 +
          (8 + 32 * ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size)) =
      (fun acc colIdx =>
        acc + (8 + 24 * ((pw.matrices.getD matIdx default).colMajor.getD colIdx #[]).size + 32 +
          (8 + 32 * ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size))) := by
    funext acc colIdx; omega
  rw [hReassoc]
  have hFold : ∀ (trQ : Transcript),
      (deriveQueryColumns trQ (2 ^ log2Ceil cols) numQueries).1.foldl
        (fun acc colIdx =>
          acc + (8 + 24 * ((pw.matrices.getD matIdx default).colMajor.getD colIdx #[]).size + 32 +
            (8 + 32 * ((pw.matrices.getD matIdx default).tree.openCol colIdx).siblings.size))) 0 =
      concreteQueryCount (2 ^ log2Ceil cols) numQueries *
        (8 + 24 * 2 ^ log2Ceil rows + 32 + (8 + 32 * log2Ceil cols)) := by
    intro trQ
    rw [array_foldl_add_const _ _ (8 + 24 * 2 ^ log2Ceil rows + 32 + (8 + 32 * log2Ceil cols))]
    · rw [deriveQueryColumns_size]
    · intro colIdx hcol
      have hqLt := deriveQueryColumns_mem_lt trQ (2 ^ log2Ceil cols) numQueries (Nat.two_pow_pos _) colIdx hcol
      have hclt : colIdx < (pw.matrices.getD matIdx default).colMajor.size := by
        rw [hPM.colMajor_size]; exact hqLt
      rw [array_getD_eq _ _ _ hclt, hPM.colMajor_sizes colIdx hclt, hPM.openCol_siblings colIdx]
  rw [hFold]

/-- **Extrinsic Theorem (`proveBatchMatMul_rounds_eq`):**
    Exact Sumcheck round count for `proveBatchMatMul` matching `concreteBatchMatMulRounds`. -/
theorem proveBatchMatMul_rounds_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rows cols numQueries : Nat) (X Y : Array (Array E))
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    (proveBatchMatMul tr pw matIdx X Y numQueries).1.sumcheck.rounds.size =
      concreteBatchMatMulRounds rows := by
  unfold proveBatchMatMul concreteBatchMatMulRounds
  dsimp only
  apply proveSumcheck_rounds_size
  unfold foldMatrixRowsE
  rw [Array.size_ofFn, hPM.paddedRows_eq]

/-- **Extrinsic Theorem (`proveBatchMatMul_hashes_eq`):**
    Exact Merkle hash count for `proveBatchMatMul` matching `concreteWeightOpenHashes`. -/
theorem proveBatchMatMul_hashes_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rows cols topDepth numQueries : Nat) (X Y : Array (Array E))
    (hTop : ∀ idx, (pw.topTree.openCol idx).siblings.size = topDepth)
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    weightOpeningHashes (proveBatchMatMul tr pw matIdx X Y numQueries).1.weightOpening =
      concreteWeightOpenHashes topDepth cols numQueries := by
  unfold proveBatchMatMul
  dsimp only
  exact proveWeightOpening_hashes_eq _ pw matIdx rows cols topDepth numQueries _ _ hTop hPM

/-- **Extrinsic Theorem (`proveBatchMatMul_bytes_eq`):**
    Exact byte count for `proveBatchMatMul` matching `concreteBatchMatMulBytes`. -/
theorem proveBatchMatMul_bytes_eq (tr : Transcript) (pw : ProverWeights)
    (matIdx rows cols topDepth numQueries : Nat) (X Y : Array (Array E))
    (hTop : ∀ idx, (pw.topTree.openCol idx).siblings.size = topDepth)
    (hPM : ProverWeightMatrixWF (pw.matrices.getD matIdx default) rows cols) :
    batchMatMulBytes (proveBatchMatMul tr pw matIdx X Y numQueries).1 =
      concreteBatchMatMulBytes topDepth rows cols numQueries := by
  unfold batchMatMulBytes sumcheckProofBytes concreteBatchMatMulBytes
  rw [proveBatchMatMul_rounds_eq tr pw matIdx rows cols numQueries X Y hPM]
  unfold proveBatchMatMul
  dsimp only
  rw [proveWeightOpening_bytes_eq _ pw matIdx rows cols topDepth numQueries _ _ hTop hPM]

/-! ## 5. `LogUp` & `RMSNorm` Extrinsic Theorems -/

/-- Exact Sumcheck round count for `proveLogUp`. -/
theorem proveLogUp_rounds_eq (tr : Transcript) (tablePairs lookupPairs : Array (E × E)) :
    logupSumcheckRounds (proveLogUp tr tablePairs lookupPairs).1 =
      log2Ceil lookupPairs.size + log2Ceil tablePairs.size := by
  unfold proveLogUp logupSumcheckRounds buildLogUpLhsArrays buildLogUpRhsArrays
  dsimp only
  have h1 : ∀ (tr1 : Transcript) (f : Fin (2 ^ log2Ceil lookupPairs.size) → E) (b : Array E),
      (proveSumcheck tr1 (Array.ofFn f) b).1.rounds.size = log2Ceil lookupPairs.size := by
    intro tr1 f b
    apply proveSumcheck_rounds_size
    simp
  have h2 : ∀ (tr2 : Transcript) (f : Fin (2 ^ log2Ceil tablePairs.size) → E) (b : Array E),
      (proveSumcheck tr2 (Array.ofFn f) b).1.rounds.size = log2Ceil tablePairs.size := by
    intro tr2 f b
    apply proveSumcheck_rounds_size
    simp
  unfold log2Ceil at h1 h2 ⊢
  rw [h1, h2]

/-- Exact byte count for `proveLogUp`. -/
theorem proveLogUp_bytes_eq (tr : Transcript) (tablePairs lookupPairs : Array (E × E)) :
    logupProofBytes (proveLogUp tr tablePairs lookupPairs).1 =
      4 * tablePairs.size + 24 + 72 * (log2Ceil lookupPairs.size + log2Ceil tablePairs.size) := by
  unfold logupProofBytes sumcheckProofBytes
  have hR := proveLogUp_rounds_eq tr tablePairs lookupPairs
  unfold logupSumcheckRounds at hR
  have hM : (proveLogUp tr tablePairs lookupPairs).1.multiplicities.size = tablePairs.size := by
    unfold proveLogUp computeMultiplicities
    simp
  rw [hM]
  omega


/-! ### `Id.run` Loop-to-`List.foldl` Bridges -/

private theorem list_forIn_id_eq_foldl {α β : Type} (ls : List α) (init : β) (step : β → α → β) :
    (Id.run do
      let mut acc := init
      for x in ls do
        acc := step acc x
      return acc) = ls.foldl step init := by
  induction ls generalizing init with
  | nil => rfl
  | cons hd tl ih =>
    simpa [Id.run, List.forIn_cons, List.foldl_cons] using ih (step init hd)

private theorem list_forIn_id_pair_eq_foldl {α β γ : Type} (ls : List α) (a0 : β) (b0 : γ)
    (step : β → γ → α → β × γ) :
    (Id.run do
      let mut a := a0
      let mut b := b0
      for x in ls do
        let (a', b') := step a b x
        a := a'
        b := b'
      return (a, b)) = ls.foldl (fun p x => step p.1 p.2 x) (a0, b0) := by
  induction ls generalizing a0 b0 with
  | nil => rfl
  | cons hd tl ih =>
    simpa [Id.run, List.forIn_cons, List.foldl_cons] using ih (step a0 b0 hd).1 (step a0 b0 hd).2

private theorem array_foldl_push_add {α : Type} (arr : Array α) (x : α) (f : α → Nat) :
    (arr.push x).foldl (fun acc y => acc + f y) 0 =
      arr.foldl (fun acc y => acc + f y) 0 + f x := by
  rw [← Array.foldl_toList, ← Array.foldl_toList, Array.toList_push, List.foldl_append]
  rfl

/-- Exact `Fits16LogUpProof` Sumcheck rounds matching `concreteFits16Rounds`. -/
theorem proveFits16LogUp_rounds_eq (tr : Transcript) (values : Array Int) :
    logupSumcheckRounds (proveFits16LogUp tr values).1.logup =
      concreteFits16Rounds values.size := by
  unfold proveFits16LogUp concreteFits16Rounds
  dsimp only
  rw [proveLogUp_rounds_eq]
  have hTab : byteRangeTableE.size = 256 := by unfold byteRangeTableE; simp
  have hLog256 : log2Ceil 256 = 8 := by decide
  let stepFn : Array (E × E) → Nat → Array (E × E) := fun arr i =>
    let hiE := intToE ((values.map fun x => (x + 32768) / 256).getD i 0)
    let loE := intToE ((values.map fun x => (x + 32768) % 256).getD i 0)
    (arr.push (hiE, hiE)).push (loE, loE)
  have hFoldSz : ∀ (ls : List Nat) (init : Array (E × E)),
      (ls.foldl stepFn init).size = init.size + 2 * ls.length := by
    intro ls
    induction ls with
    | nil => intro init; simp
    | cons hd tl ih =>
      intro init
      simp only [List.foldl_cons, List.length_cons]
      rw [ih (stepFn init hd)]
      simp only [stepFn, Array.size_push]
      omega
  have hLimbs :
      (Id.run do
        let mut arr : Array (E × E) := #[]
        for i in List.range values.size do
          let hiE := intToE ((values.map fun x => (x + 32768) / 256).getD i 0)
          let loE := intToE ((values.map fun x => (x + 32768) % 256).getD i 0)
          arr := arr.push (hiE, hiE)
          arr := arr.push (loE, loE)
        return arr).size = 2 * values.size := by
    have hEq := list_forIn_id_eq_foldl (List.range values.size) #[] stepFn
    change (Id.run do
      let mut acc : Array (E × E) := #[]
      for x in List.range values.size do
        acc := stepFn acc x
      return acc).size = 2 * values.size
    rw [hEq, hFoldSz]
    simp [List.length_range]
  rw [hTab, hLog256, hLimbs]

/-- Exact `Fits16LogUpProof` bytes matching `concreteFits16Bytes`. -/
theorem proveFits16LogUp_bytes_eq (tr : Transcript) (values : Array Int) :
    16 * (proveFits16LogUp tr values).1.limbsHi.size +
      logupProofBytes (proveFits16LogUp tr values).1.logup =
    concreteFits16Bytes values.size := by
  have hR := proveFits16LogUp_rounds_eq tr values
  unfold concreteFits16Bytes concreteFits16Rounds at *
  unfold proveFits16LogUp logupProofBytes sumcheckProofBytes at *
  dsimp only at *
  have hHi : (values.map fun x => (x + 32768) / 256).size = values.size := by simp
  have hM : ∀ (lp : Array (E × E)), (proveLogUp tr byteRangeTableE lp).1.multiplicities.size = 256 := by
    intro lp
    unfold proveLogUp computeMultiplicities byteRangeTableE
    simp
  unfold logupSumcheckRounds at hR
  rw [hHi, hM]
  omega

/-- Helper: flattening an `m × d` matrix produces `m * d` integers. -/
private theorem flattenMatrix_size (mat : Matrix) (d : Nat)
    (hRow : ∀ i, (hi : i < mat.size) → (mat[i]'hi).size = d) :
    (flattenMatrix mat).size = mat.size * d := by
  unfold flattenMatrix
  rw [← Array.foldl_toList]
  have hGen : ∀ (ls : List IntegerVector) (init : Array Int),
      (∀ r ∈ ls, r.size = d) →
      (ls.foldl (fun acc row => acc ++ row) init).size = init.size + ls.length * d := by
    intro ls
    induction ls with
    | nil => intro init _; simp
    | cons hd tl ih =>
      intro init hall
      simp only [List.foldl_cons, List.length_cons]
      rw [ih (init ++ hd) (fun r hr => hall r (List.Mem.tail _ hr))]
      rw [Array.size_append, hall hd (List.Mem.head _), Nat.succ_mul]
      omega
  have hall : ∀ r ∈ mat.toList, r.size = d := by
    intro r hr
    rw [List.mem_iff_getElem] at hr
    rcases hr with ⟨i, hi, rfl⟩
    exact hRow i (by simpa using hi)
  simpa [Array.length_toList] using hGen mat.toList #[] hall

/-- Helper: `zipMatrices a b` produces `a.size * d` pairs when every row of `a` has size `d`. -/
private theorem zipMatrices_size (a b : Matrix) (d : Nat)
    (hRow : ∀ u, u < a.size → (a.entry u).size = d) :
    (zipMatrices a b).size = a.size * d := by
  unfold zipMatrices
  have hInner : ∀ (ra rb : IntegerVector) (ks : List Nat) (init : Array (Int × Int)),
      (forIn (m := Id) ks init fun k r => do
        pure PUnit.unit
        pure (ForInStep.yield (r.push (ra.entry k, rb.entry k)))).run.size =
      init.size + ks.length := by
    intro ra rb ks
    induction ks with
    | nil => intro init; rfl
    | cons k tl ih =>
      intro init
      simp only [List.forIn_cons, Id.run_bind, List.length_cons]
      rw [ih (init.push (ra.entry k, rb.entry k)), Array.size_push]
      omega
  have hOuter : ∀ (us : List Nat) (init : Array (Int × Int)),
      (∀ u ∈ us, u < a.size) →
      (forIn (m := Id) us init fun u r => do
        let r ← forIn (m := Id) (List.range (a.entry u).size) r fun k r => do
          pure PUnit.unit
          pure (ForInStep.yield (r.push ((a.entry u).entry k, (b.entry u).entry k)))
        pure PUnit.unit
        pure (ForInStep.yield r)).run.size =
      init.size + us.length * d := by
    intro us
    induction us with
    | nil => intro init _; simp
    | cons u tl ih =>
      intro init hall
      simp only [List.forIn_cons, Id.run_bind, List.length_cons]
      have hStep := ih (forIn (m := Id) (List.range (a.entry u).size) init fun k r => do
        pure PUnit.unit
        pure (ForInStep.yield (r.push ((a.entry u).entry k, (b.entry u).entry k)))).run
        (fun x hx => hall x (List.Mem.tail _ hx))
      rw [hInner (a.entry u) (b.entry u) (List.range (a.entry u).size) init,
        List.length_range] at hStep
      have hArith : init.size + (a.entry u).size + tl.length * d = init.size + (tl.length + 1) * d := by
        rw [hRow u (hall u (List.Mem.head _)), Nat.add_mul, Nat.one_mul]; omega
      exact hStep.trans hArith
  simpa [Id.run, List.length_range] using
    hOuter (List.range a.size) #[] (fun u hu => List.mem_range.mp hu)

/-- **Extrinsic Theorem (`proveRMSNormChunk_rounds_eq`):**
    Exact Sumcheck round count for `proveRMSNormChunk` equals
    `concreteRMSNormDetRounds m d + log2Ceil clampProof.activeTable.size`. -/
theorem proveRMSNormChunk_rounds_eq (tr : Transcript) (xIn : Matrix) (norms : Array Norm)
    (m d : Nat) (hXSize : xIn.size = m) (hNSize : norms.size = m)
    (hXRow : ∀ u, u < m → (xIn.entry u).size = d)
    (hQRow : ∀ u, (hu : u < norms.size) → (norms[u]'hu).quotient.size = d) :
    let pf := (proveRMSNormChunk tr xIn norms).1
    rmsNormRounds pf = concreteRMSNormDetRounds m d + log2Ceil pf.clampProof.activeTable.size := by
  dsimp only [rmsNormRounds, concreteRMSNormDetRounds]
  -- 1. sqSumchecks rounds = m * log2Ceil d
  let sqStep : Array SumcheckProof → Transcript → Nat → Array SumcheckProof × Transcript :=
    fun scs t u =>
      let (_, xPad) := padToPow2E ((xIn.entry u).map intToE)
      let t1 := t.absorbBytes "norm.row" (eArrayToBytes xPad)
      let (sc, _, _, t2) := proveSumcheck t1 xPad xPad
      (scs.push sc, t2)
  have hSqFold : ∀ (us : List Nat) (init : Array SumcheckProof) (t0 : Transcript),
      (∀ u ∈ us, u < m) →
      (us.foldl (fun p u => sqStep p.1 p.2 u) (init, t0)).1.foldl (fun acc sc => acc + sc.rounds.size) 0 =
        init.foldl (fun acc sc => acc + sc.rounds.size) 0 + us.length * log2Ceil d := by
    intro us
    induction us with
    | nil => intro init t0 _; simp
    | cons u tl ih =>
      intro init t0 hall
      simp only [List.foldl_cons, List.length_cons]
      rw [ih _ _ (fun x hx => hall x (List.Mem.tail _ hx))]
      rw [array_foldl_push_add]
      have hRound :
          (proveSumcheck (t0.absorbBytes "norm.row" (eArrayToBytes (padToPow2E ((xIn.entry u).map intToE)).2))
            (padToPow2E ((xIn.entry u).map intToE)).2 (padToPow2E ((xIn.entry u).map intToE)).2).1.rounds.size =
          log2Ceil d := by
        rw [proveSumcheck_padToPow2_rounds_size]
        simp [hXRow u (hall u (List.Mem.head _))]
      rw [hRound, Nat.succ_mul]
      omega
  have hSqEq :
      (Id.run do
        let mut scs : Array SumcheckProof := #[]
        let mut t := tr
        for u in List.range xIn.size do
          let (_, xPad) := padToPow2E ((xIn.entry u).map intToE)
          let t1 := t.absorbBytes "norm.row" (eArrayToBytes xPad)
          let (sc, _, _, t2) := proveSumcheck t1 xPad xPad
          scs := scs.push sc
          t := t2
        return (scs, t)) = (List.range xIn.size).foldl (fun p u => sqStep p.1 p.2 u) (#[], tr) :=
    list_forIn_id_pair_eq_foldl (List.range xIn.size) #[] tr sqStep
  have hSq :
      (Id.run do
        let mut scs : Array SumcheckProof := #[]
        let mut t := tr
        for u in List.range xIn.size do
          let (_, xPad) := padToPow2E ((xIn.entry u).map intToE)
          let t1 := t.absorbBytes "norm.row" (eArrayToBytes xPad)
          let (sc, _, _, t2) := proveSumcheck t1 xPad xPad
          scs := scs.push sc
          t := t2
        return (scs, t)).1.foldl (fun acc sc => acc + sc.rounds.size) 0 = m * log2Ceil d := by
    rw [hSqEq, hSqFold _ _ _ (fun u hu => by rw [List.mem_range, hXSize] at hu; exact hu)]
    simp [List.length_range, hXSize]
  -- 2. fits16 rounds = concreteFits16Rounds (m * d)
  have hFlat : (flattenMatrix (norms.map (·.quotient))).size = m * d := by
    have h := flattenMatrix_size (norms.map (·.quotient)) d (fun i hi => by
      have hi' : i < norms.size := by simpa using hi
      simpa using hQRow i hi')
    simpa [hNSize] using h
  have hF16 : ∀ t1, logupSumcheckRounds (proveFits16LogUp t1 (flattenMatrix (norms.map (·.quotient)))).1.logup =
      concreteFits16Rounds (m * d) := by
    intro t1
    rw [proveFits16LogUp_rounds_eq, hFlat]
  -- 3. clamp rounds = log2Ceil (m * d) + log2Ceil activeTable.size
  have hZip : (zipMatrices (norms.map (·.quotient)) (norms.map (·.out))).size = m * d := by
    have h := zipMatrices_size (norms.map (·.quotient)) (norms.map (·.out)) d (fun u hu => by
      have hu' : u < norms.size := by simpa using hu
      have hEnt : (norms.map (·.quotient)).entry u = (norms[u]'hu').quotient := by
        unfold Array.entry
        simp [hu']
      rw [hEnt]
      exact hQRow u hu')
    simpa [hNSize] using h
  have hClamp : ∀ t2,
      logupSumcheckRounds (proveClampLogUp t2 (zipMatrices (norms.map (·.quotient)) (norms.map (·.out)))).1.logup =
      log2Ceil (m * d) +
        log2Ceil (proveClampLogUp t2 (zipMatrices (norms.map (·.quotient)) (norms.map (·.out)))).1.activeTable.size := by
    intro t2
    unfold proveClampLogUp
    dsimp only
    rw [proveLogUp_rounds_eq]
    simp [intPairsToE, hZip]
  unfold proveRMSNormChunk
  rcases hSqPair : (Id.run do
    let mut scs : Array SumcheckProof := #[]
    let mut t := tr
    for u in List.range xIn.size do
      let (_, xPad) := padToPow2E ((xIn.entry u).map intToE)
      let t1 := t.absorbBytes "norm.row" (eArrayToBytes xPad)
      let (sc, _, _, t2) := proveSumcheck t1 xPad xPad
      scs := scs.push sc
      t := t2
    return (scs, t)) with ⟨sqSCs, tr1⟩
  have hSq' : sqSCs.foldl (fun acc sc => acc + sc.rounds.size) 0 = m * log2Ceil d := by
    rw [← hSq]; rw [hSqPair]
  dsimp only
  rw [hSq', hF16 tr1, hClamp _]
  omega

/-! ## 6. Offline Weight Commitment (`commitWeights`) Well-Formedness -/

/-- Well-formedness invariant for the entire offline `ProverWeights` store of a dense model `s`. -/
structure ProverWeightsWF (pw : ProverWeights) (s : Settings) : Prop where
  topTree_siblings : ∀ idx, (pw.topTree.openCol idx).siblings.size = log2Ceil (2 + 7 * s.layers)
  emb_wf : ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .embedding) default)
    s.vocabulary s.width
  wq_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wq l) default)
      s.width s.queryWidth
  wk_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wk l) default)
      s.width s.keyValueWidth
  wv_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wv l) default)
      s.width s.keyValueWidth
  wo_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wo l) default)
      s.queryWidth s.width
  wGate_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wGate l) default)
      s.width s.hidden
  wUp_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wUp l) default)
      s.width s.hidden
  wDown_wf : ∀ l, l < s.layers →
    ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .wDown l) default)
      s.hidden s.width
  head_wf : ProverWeightMatrixWF (pw.matrices.getD (weightMatrixIndex s.layers .head) default)
    s.width s.vocabulary

private theorem array_getD_push_lt {α : Type} [Inhabited α] (a : Array α) (x : α) (i : Nat)
    (hi : i < a.size) :
    (a.push x).getD i default = a.getD i default := by
  have hi2 : i < (a.push x).size := by simp; omega
  rw [array_getD_eq _ _ _ hi2, array_getD_eq _ _ _ hi, Array.getElem_push_lt hi]

private theorem array_getD_push_eq {α : Type} [Inhabited α] (a : Array α) (x : α) :
    (a.push x).getD a.size default = x := by
  have hlt : a.size < (a.push x).size := by simp
  rw [array_getD_eq _ _ _ hlt, Array.getElem_push_eq]

private theorem push7_getD_lt {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α)
    (i : Nat) (hi : i < a.size) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD i default =
      a.getD i default := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ hi]

private theorem push7_getD_0 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 0) default = x0 := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push]; omega)]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  exact array_getD_push_eq a x0

private theorem push7_getD_1 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 1) default = x1 := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  simpa [Array.size_push] using array_getD_push_eq (a.push x0) x1

private theorem push7_getD_2 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 2) default = x2 := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  simpa [Array.size_push] using array_getD_push_eq ((a.push x0).push x1) x2

private theorem push7_getD_3 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 3) default = x3 := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  simpa [Array.size_push] using array_getD_push_eq (((a.push x0).push x1).push x2) x3

private theorem push7_getD_4 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 4) default = x4 := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  simpa [Array.size_push] using array_getD_push_eq ((((a.push x0).push x1).push x2).push x3) x4

private theorem push7_getD_5 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 5) default = x5 := by
  rw [array_getD_push_lt _ _ _ (by simp [Array.size_push])]
  simpa [Array.size_push] using array_getD_push_eq (((((a.push x0).push x1).push x2).push x3).push x4) x5

private theorem push7_getD_6 {α : Type} [Inhabited α] (a : Array α) (x0 x1 x2 x3 x4 x5 x6 : α) :
    (((((((a.push x0).push x1).push x2).push x3).push x4).push x5).push x6).getD (a.size + 6) default = x6 := by
  simpa [Array.size_push] using array_getD_push_eq ((((((a.push x0).push x1).push x2).push x3).push x4).push x5) x6

/-- **Extrinsic Theorem (`commitWeights_wf`):**
    `commitWeights s w seed` always produces a `ProverWeights` store satisfying `ProverWeightsWF pw s`. -/
theorem commitWeights_wf (s : Settings) (w : Weights) (seed : ByteArray) :
    ProverWeightsWF (commitWeights s w seed).2 s := by
  unfold commitWeights
  dsimp only
  let pushLayer (arr : Array ProverWeightMatrix) (l : Nat) : Array ProverWeightMatrix :=
    let lw := w.perLayer.entry l
    ((((((arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wq l) s.width s.queryWidth lw.query seed))
      |>.push (commitSingleMatrix (weightMatrixIndex s.layers .wk l) s.width s.keyValueWidth lw.key seed))
      |>.push (commitSingleMatrix (weightMatrixIndex s.layers .wv l) s.width s.keyValueWidth lw.value seed))
      |>.push (commitSingleMatrix (weightMatrixIndex s.layers .wo l) s.queryWidth s.width lw.output seed))
      |>.push (commitSingleMatrix (weightMatrixIndex s.layers .wGate l) s.width s.hidden lw.shared.gate seed))
      |>.push (commitSingleMatrix (weightMatrixIndex s.layers .wUp l) s.width s.hidden lw.shared.up seed))
      |>.push (commitSingleMatrix (weightMatrixIndex s.layers .wDown l) s.hidden s.width lw.shared.down seed)
  let embMat := commitSingleMatrix (weightMatrixIndex s.layers .embedding) s.vocabulary s.width w.embedding seed
  let headMat := commitSingleMatrix (weightMatrixIndex s.layers .head) s.width s.vocabulary w.head seed
  have hPushSz : ∀ arr l, (pushLayer arr l).size = arr.size + 7 := by
    intro arr l; simp [pushLayer, Array.size_push]
  have hFoldSz : ∀ n, ((List.range n).foldl pushLayer #[embMat]).size = 1 + 7 * n := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, hPushSz, ih]
      omega
  have hFoldPrefix : ∀ n (i : Nat), i < 1 + 7 * n →
      ((List.range (n + 1)).foldl pushLayer #[embMat]).getD i default =
        ((List.range n).foldl pushLayer #[embMat]).getD i default := by
    intro n i hi
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact push7_getD_lt _ _ _ _ _ _ _ _ i (by rw [hFoldSz n]; exact hi)
  have hFoldMono : ∀ n1 n2 (i : Nat), n1 ≤ n2 → i < 1 + 7 * n1 →
      ((List.range n2).foldl pushLayer #[embMat]).getD i default =
        ((List.range n1).foldl pushLayer #[embMat]).getD i default := by
    intro n1 n2 i hle hi
    induction n2 with
    | zero =>
      have : n1 = 0 := by omega
      subst this; rfl
    | succ k ih =>
      by_cases heq : n1 = k + 1
      · subst heq; rfl
      · have hle' : n1 ≤ k := by omega
        rw [hFoldPrefix k i (by omega), ih hle']
  have hMatsEq :
      (Id.run do
        let mut arr : Array ProverWeightMatrix := #[]
        arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .embedding)
          s.vocabulary s.width w.embedding seed)
        for l in List.range s.layers do
          let lw := w.perLayer.entry l
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wq l)
            s.width s.queryWidth lw.query seed)
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wk l)
            s.width s.keyValueWidth lw.key seed)
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wv l)
            s.width s.keyValueWidth lw.value seed)
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wo l)
            s.queryWidth s.width lw.output seed)
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wGate l)
            s.width s.hidden lw.shared.gate seed)
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wUp l)
            s.width s.hidden lw.shared.up seed)
          arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wDown l)
            s.hidden s.width lw.shared.down seed)
        arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .head)
          s.width s.vocabulary w.head seed)
        return arr) =
      ((List.range s.layers).foldl pushLayer #[embMat]).push headMat := by
    have hLoop := list_forIn_id_eq_foldl (List.range s.layers) #[embMat] pushLayer
    exact congrArg (·.push headMat) hLoop
  rw [hMatsEq]
  have hPreSz : ((List.range s.layers).foldl pushLayer #[embMat]).size = 1 + 7 * s.layers :=
    hFoldSz s.layers
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro idx
    rw [merkle_openCol_siblings_size]
    simp only [Array.size_map, Array.size_push, hPreSz]
    congr 1; omega
  · unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat 0 (by rw [hPreSz]; omega)]
    rw [hFoldMono 0 s.layers 0 (Nat.zero_le _) (by omega)]
    simpa [embMat] using commitSingleMatrix_wf (weightMatrixIndex s.layers .embedding) s.vocabulary s.width w.embedding seed
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 0) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 0) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_0]
    exact commitSingleMatrix_wf _ _ _ _ _
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 1) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 1) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_1]
    exact commitSingleMatrix_wf _ _ _ _ _
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 2) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 2) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_2]
    exact commitSingleMatrix_wf _ _ _ _ _
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 3) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 3) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_3]
    exact commitSingleMatrix_wf _ _ _ _ _
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 4) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 4) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_4]
    exact commitSingleMatrix_wf _ _ _ _ _
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 5) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 5) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_5]
    exact commitSingleMatrix_wf _ _ _ _ _
  · intro l hl
    unfold weightMatrixIndex
    rw [array_getD_push_lt ((List.range s.layers).foldl pushLayer #[embMat]) headMat (1 + 7 * l + 6) (by rw [hPreSz]; omega)]
    rw [hFoldMono (l + 1) s.layers (1 + 7 * l + 6) (by omega) (by omega)]
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hFoldSz l, push7_getD_6]
    exact commitSingleMatrix_wf _ _ _ _ _
  · unfold weightMatrixIndex
    rw [← hPreSz, array_getD_push_eq]
    exact commitSingleMatrix_wf _ _ _ _ _

/-! ## 7. `firstLayersChunk` & `proveLayerTurn` Structural Lemmas -/

private theorem firstLayersChunk_shapes (s : Settings) (t : Tables) (w : Weights)
    (pastKV : KVCache) (embNew : Matrix) (n : Nat) :
    let (lyrs, blks) := firstLayersChunk s t w pastKV embNew n
    lyrs.size = n ∧ blks.size = n ∧ (streamAbove embNew lyrs).size = embNew.size ∧
      (∀ l, (hl : l < lyrs.size) → (lyrs[l]'hl).input.size = embNew.size) ∧
      (∀ l, (hl : l < blks.size) → (blks[l]'hl).keys.size = embNew.size) := by
  induction n with
  | zero =>
    simp [firstLayersChunk, streamAbove]
  | succ k ih =>
    rcases hPrev : firstLayersChunk s t w pastKV embNew k with ⟨below, belowKV⟩
    rw [hPrev] at ih
    rcases ih with ⟨hLSz, hBSz, hStream, hInSz, hKeySz⟩
    unfold firstLayersChunk
    rw [hPrev]
    dsimp only
    unfold layerChunk attentionChunk
    dsimp only
    refine ⟨by simp [hLSz], by simp [hBSz], ?_, ?_, ?_⟩
    · unfold streamAbove
      rw [Array.back?_push]
      dsimp only
      simp only [Array.size_map, tabulate, Array.size_ofFn]
      exact hStream
    · intro l hl
      simp only [Array.size_push, hLSz] at hl
      by_cases hlt : l < k
      · have hlt' : l < below.size := by omega
        rw [Array.getElem_push_lt hlt']
        exact hInSz l hlt'
      · have heq : l = below.size := by omega
        subst heq
        rw [Array.getElem_push_eq]
        exact hStream
    · intro l hl
      simp only [Array.size_push, hBSz] at hl
      by_cases hlt : l < k
      · have hlt' : l < belowKV.size := by omega
        rw [Array.getElem_push_lt hlt']
        exact hKeySz l hlt'
      · have heq : l = belowKV.size := by omega
        subst heq
        rw [Array.getElem_push_eq]
        simp [tabulate, hStream]

/-- Helper: `maxTokInBlock` over a uniform array of `pastBlocks` (each with `tokenCount = m`)
    equals `if pastBlocks.size == 0 then 0 else m`. -/
private theorem maxTokInBlock_uniform (pastBlocks : Array ProverKVBlock) (m : Nat)
    (hTok : ∀ b, (hb : b < pastBlocks.size) → (pastBlocks[b]'hb).commitment.tokenCount = m) :
    pastBlocks.foldl (fun mx blk => max mx blk.commitment.tokenCount) 0 =
      if pastBlocks.size == 0 then 0 else m := by
  rw [← Array.foldl_toList]
  have hGen : ∀ (ls : List ProverKVBlock) (init : Nat),
      (∀ blk ∈ ls, blk.commitment.tokenCount = m) →
      ls.foldl (fun mx blk => max mx blk.commitment.tokenCount) init =
        if ls.isEmpty then init else max init m := by
    intro ls
    induction ls with
    | nil => intro init _; simp
    | cons hd tl ih =>
      intro init hall
      simp only [List.foldl_cons, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
      rw [hall hd (List.Mem.head _)]
      rw [ih (max init m) (fun b hb => hall b (List.Mem.tail _ hb))]
      cases tl <;> simp [Nat.max_assoc]
  have hall : ∀ blk ∈ pastBlocks.toList, blk.commitment.tokenCount = m := by
    intro blk hblk
    rw [List.mem_iff_getElem] at hblk
    rcases hblk with ⟨i, hi, rfl⟩
    exact hTok i (by simpa using hi)
  rw [hGen pastBlocks.toList 0 hall]
  cases hSz : pastBlocks.size with
  | zero =>
    have hEmp : pastBlocks.toList.isEmpty = true := by
      cases hL : pastBlocks.toList with
      | nil => rfl
      | cons _ _ =>
        have : pastBlocks.toList.length = pastBlocks.size := Array.length_toList
        rw [hL, hSz] at this; simp at this
    simp [hEmp]
  | succ k =>
    have hEmp : pastBlocks.toList.isEmpty = false := by
      cases hL : pastBlocks.toList with
      | nil =>
        have : pastBlocks.toList.length = pastBlocks.size := Array.length_toList
        rw [hL, hSz] at this; simp at this
      | cons _ _ => rfl
    simp [hEmp]

/-- Factored helper for the cross-turn key-score triple loop in `proveLayerTurn`. -/
private theorem proveLayerTurn_crossScore_spec
    (s : Settings) (pastBlocks : Array ProverKVBlock) (l m numQueries : Nat)
    (query : Matrix) (tr6 : Transcript)
    (hPadded : ∀ b, (hb : b < pastBlocks.size) →
      (pastBlocks[b]'hb).paddedWidth = 2 ^ log2Ceil s.keyValueWidth)
    (hDepth : ∀ b, (hb : b < pastBlocks.size) →
      ∀ colIdx, ((pastBlocks[b]'hb).tree.openCol colIdx).siblings.size = log2Ceil s.keyValueWidth)
    (hTok : ∀ b, (hb : b < pastBlocks.size) → (pastBlocks[b]'hb).commitment.tokenCount = m) :
    let res := Id.run do
      if pastBlocks.size == 0 then return (#[], tr6)
      let mut proofs : Array CrossScoreStepProof := #[]
      let mut t := tr6
      for u in List.range m do
        for h in List.range s.queryHeads do
          let qPad := embedQueryForKVHead s (query.entry u) h
          for step in List.range (pastBlocks.foldl (fun mx blk => max mx blk.commitment.tokenCount) 0) do
            let rowIndices := pastBlocks.map fun blk =>
              let tok := min step (blk.commitment.tokenCount - 1)
              kvBlockRowIndex blk.commitment.tokenCount l false tok
            let claimedScores := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
              let blk := pastBlocks.getD b default
              let kRow := blk.rows.getD (rowIndices.getD b 0) #[]
              innerProdE qPad kRow
            let t1 := t.absorbBytes "layer.score.meta"
              (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
               u64ToLEBytes h.toUInt64 ++ u64ToLEBytes step.toUInt64)
            let (gamma, t2) := t1.challengeE "layer.score.gamma"
            let kComb := Array.ofFn (n := kvPaddedWidth s.keyValueWidth) fun ⟨c, _⟩ =>
              let entries := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
                let blk := pastBlocks.getD b default
                (blk.rows.getD (rowIndices.getD b 0) #[]).getD c zeroE
              foldPowersE gamma entries
            let (sc, r, _, t3) := proveSumcheck t2 qPad kComb
            let (kvOpen, t4) := proveFoldedKVOpening t3 pastBlocks rowIndices r numQueries
            proofs := proofs.push
              { layer := l, queryPos := u, head := h,
                claimedScores := claimedScores, sumcheck := sc, kvOpening := kvOpen }
            t := t4
      return (proofs, t)
    let crossScoreCount :=
      if pastBlocks.size == 0 then 0 else m * s.queryHeads * (if pastBlocks.size == 0 then 0 else m)
    res.1.size = crossScoreCount ∧
    (∀ idx, (hidx : idx < res.1.size) → (res.1[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) ∧
    res.1.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 =
      crossScoreCount * concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
  by_cases h0 : pastBlocks.size = 0
  · simp [h0, Id.run, pure]
  · have hbeq : (pastBlocks.size == 0) = false := beq_false_of_ne h0
    have hMaxTok : pastBlocks.foldl (fun mx blk => max mx blk.commitment.tokenCount) 0 = m := by
      rw [maxTokInBlock_uniform pastBlocks m hTok]; simp [hbeq]
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte, hMaxTok]
    let stepFn (u h step : Nat) (p : Array CrossScoreStepProof × Transcript) :
        Array CrossScoreStepProof × Transcript :=
      let qPad := embedQueryForKVHead s (query.entry u) h
      let rowIndices := pastBlocks.map fun blk =>
        let tok := min step (blk.commitment.tokenCount - 1)
        kvBlockRowIndex blk.commitment.tokenCount l false tok
      let claimedScores := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
        let blk := pastBlocks.getD b default
        let kRow := blk.rows.getD (rowIndices.getD b 0) #[]
        innerProdE qPad kRow
      let t1 := p.2.absorbBytes "layer.score.meta"
        (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
         u64ToLEBytes h.toUInt64 ++ u64ToLEBytes step.toUInt64)
      let (gamma, t2) := t1.challengeE "layer.score.gamma"
      let kComb := Array.ofFn (n := kvPaddedWidth s.keyValueWidth) fun ⟨c, _⟩ =>
        let entries := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
          let blk := pastBlocks.getD b default
          (blk.rows.getD (rowIndices.getD b 0) #[]).getD c zeroE
        foldPowersE gamma entries
      let (sc, rPt, _, t3) := proveSumcheck t2 qPad kComb
      let (kvOpen, t4) := proveFoldedKVOpening t3 pastBlocks rowIndices rPt numQueries
      (p.1.push { layer := l, queryPos := u, head := h,
                  claimedScores := claimedScores, sumcheck := sc, kvOpening := kvOpen }, t4)
    have hOne : ∀ u h step (init : Array CrossScoreStepProof) (t0 : Transcript),
        (∀ idx, (hidx : idx < init.size) → (init[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) →
        let r := stepFn u h step (init, t0)
        r.1.size = init.size + 1 ∧
        (∀ idx, (hidx : idx < r.1.size) → (r.1[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) ∧
        r.1.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 =
          init.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
            concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
      intro u h step init t0 hinit
      dsimp only [stepFn]
      refine ⟨by simp, ?_, ?_⟩
      · intro idx hidx
        simp only [Array.size_push] at hidx
        by_cases hlt : idx < init.size
        · rw [Array.getElem_push_lt hlt]; exact hinit idx hlt
        · have heq : idx = init.size := by omega
          subst heq; rw [Array.getElem_push_eq]
          unfold proveFoldedKVOpening; simp [hbeq]
      · rw [array_foldl_push_add]
        congr 1
        exact proveFoldedKVOpening_hashes_eq_costModel _ pastBlocks _ _ s.keyValueWidth numQueries
          hPadded hDepth
    have hStepLoop : ∀ (u h : Nat) (steps : List Nat) (init : Array CrossScoreStepProof) (t0 : Transcript),
        (∀ idx, (hidx : idx < init.size) → (init[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) →
        let r := (forIn (m := Id) steps (MProd.mk init t0) fun step p => do
          pure PUnit.unit
          let q := stepFn u h step (p.1, p.2)
          pure (ForInStep.yield (MProd.mk q.1 q.2))).run
        r.1.size = init.size + steps.length ∧
        (∀ idx, (hidx : idx < r.1.size) → (r.1[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) ∧
        r.1.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 =
          init.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
            steps.length * concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
      intro u h steps
      induction steps with
      | nil => intro init t0 hinit; exact ⟨by simp [Id.run_pure], hinit, by simp [Id.run_pure]⟩
      | cons step tl ih =>
        intro init t0 hinit
        simp only [List.forIn_cons, Id.run_bind, List.length_cons]
        have h1 := hOne u h step init t0 hinit
        have h2 := ih (stepFn u h step (init, t0)).1 (stepFn u h step (init, t0)).2 h1.2.1
        refine ⟨?_, h2.2.1, ?_⟩
        · rw [h2.1, h1.1]; omega
        · rw [h2.2.2, h1.2.2, Nat.succ_mul]; omega
    have hHeadLoop : ∀ (u : Nat) (hs : List Nat) (init : Array CrossScoreStepProof) (t0 : Transcript),
        (∀ idx, (hidx : idx < init.size) → (init[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) →
        let r := (forIn (m := Id) hs (MProd.mk init t0) fun h p => do
          let p' ← forIn (m := Id) (List.range m) p fun step p => do
            pure PUnit.unit
            let q := stepFn u h step (p.1, p.2)
            pure (ForInStep.yield (MProd.mk q.1 q.2))
          pure PUnit.unit
          pure (ForInStep.yield p')).run
        r.1.size = init.size + hs.length * m ∧
        (∀ idx, (hidx : idx < r.1.size) → (r.1[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) ∧
        r.1.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 =
          init.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
            (hs.length * m) * concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
      intro u hs
      induction hs with
      | nil => intro init t0 hinit; exact ⟨by simp [Id.run_pure], hinit, by simp [Id.run_pure]⟩
      | cons h tl ih =>
        intro init t0 hinit
        simp only [List.forIn_cons, Id.run_bind, List.length_cons]
        have h1 := hStepLoop u h (List.range m) init t0 hinit
        rw [List.length_range] at h1
        let p1 := (forIn (m := Id) (List.range m) (MProd.mk init t0) fun step p => do
          pure PUnit.unit
          let q := stepFn u h step (p.1, p.2)
          pure (ForInStep.yield (MProd.mk q.1 q.2))).run
        have h2 := ih p1.1 p1.2 h1.2.1
        refine ⟨?_, h2.2.1, ?_⟩
        · exact h2.1.trans (by rw [h1.1, Nat.succ_mul]; omega)
        · exact h2.2.2.trans (by rw [h1.2.2, Nat.succ_mul, Nat.add_mul]; omega)
    have hULoop : ∀ (us : List Nat) (init : Array CrossScoreStepProof) (t0 : Transcript),
        (∀ idx, (hidx : idx < init.size) → (init[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) →
        let r := (forIn (m := Id) us (MProd.mk init t0) fun u p => do
          let p' ← forIn (m := Id) (List.range s.queryHeads) p fun h p => do
            let p'' ← forIn (m := Id) (List.range m) p fun step p => do
              pure PUnit.unit
              let q := stepFn u h step (p.1, p.2)
              pure (ForInStep.yield (MProd.mk q.1 q.2))
            pure PUnit.unit
            pure (ForInStep.yield p'')
          pure PUnit.unit
          pure (ForInStep.yield p')).run
        r.1.size = init.size + us.length * s.queryHeads * m ∧
        (∀ idx, (hidx : idx < r.1.size) → (r.1[idx]'hidx).kvOpening.rowIndices.size = pastBlocks.size) ∧
        r.1.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 =
          init.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
            (us.length * s.queryHeads * m) * concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
      intro us
      induction us with
      | nil => intro init t0 hinit; exact ⟨by simp [Id.run_pure], hinit, by simp [Id.run_pure]⟩
      | cons u tl ih =>
        intro init t0 hinit
        simp only [List.forIn_cons, Id.run_bind, List.length_cons]
        have h1 := hHeadLoop u (List.range s.queryHeads) init t0 hinit
        rw [List.length_range] at h1
        let p1 := (forIn (m := Id) (List.range s.queryHeads) (MProd.mk init t0) fun h p => do
          let p' ← forIn (m := Id) (List.range m) p fun step p => do
            pure PUnit.unit
            let q := stepFn u h step (p.1, p.2)
            pure (ForInStep.yield (MProd.mk q.1 q.2))
          pure PUnit.unit
          pure (ForInStep.yield p')).run
        have h2 := ih p1.1 p1.2 h1.2.1
        refine ⟨?_, h2.2.1, ?_⟩
        · exact h2.1.trans (by rw [h1.1, Nat.succ_mul, Nat.add_mul]; omega)
        · exact h2.2.2.trans (by rw [h1.2.2, Nat.succ_mul, Nat.add_mul, Nat.add_mul]; omega)
    have hRes := hULoop (List.range m) #[] tr6 (fun idx hidx => by simp at hidx)
    rw [List.length_range, Array.foldl_empty, Array.size_empty, Nat.zero_add, Nat.zero_add] at hRes
    exact hRes

/-- Factored helper for the cross-turn value-row loop in `proveLayerTurn`. -/
private theorem proveLayerTurn_crossVal_hashes
    (s : Settings) (pastBlocks : Array ProverKVBlock) (l m numQueries : Nat)
    (heads : Array (Array HeadWitness)) (tr7 : Transcript)
    (hPadded : ∀ b, (hb : b < pastBlocks.size) →
      (pastBlocks[b]'hb).paddedWidth = 2 ^ log2Ceil s.keyValueWidth)
    (hDepth : ∀ b, (hb : b < pastBlocks.size) →
      ∀ colIdx, ((pastBlocks[b]'hb).tree.openCol colIdx).siblings.size = log2Ceil s.keyValueWidth)
    (hTok : ∀ b, (hb : b < pastBlocks.size) → (pastBlocks[b]'hb).commitment.tokenCount = m) :
    (Id.run do
      if pastBlocks.size == 0 then return (#[], tr7)
      let mut t := tr7
      for u in List.range m do
        for h in List.range s.queryHeads do
          let hw := (heads.getD u #[]).getD h default
          t := t.absorbBytes "layer.valMix" (eArrayToBytes (hw.pastMixFull.map intToE))
      let (rValCol, t1) := challengeVecE t "layer.val.rCol" (kvColVars s.keyValueWidth)
      let mut vProofs : Array CrossValueRowStepProof := #[]
      let mut tc := t1
      for step in List.range (pastBlocks.foldl (fun mx blk => max mx blk.commitment.tokenCount) 0) do
        let rowIndices := pastBlocks.map fun blk =>
          let tok := min step (blk.commitment.tokenCount - 1)
          kvBlockRowIndex blk.commitment.tokenCount l true tok
        let (kvOpen, tc') := proveFoldedKVOpening tc pastBlocks rowIndices rValCol numQueries
        vProofs := vProofs.push { step := step, kvOpening := kvOpen }
        tc := tc'
      return (vProofs, tc)).1.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 =
    (if pastBlocks.size == 0 then 0 else (if pastBlocks.size == 0 then 0 else m)) *
      concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
  by_cases h0 : pastBlocks.size = 0
  · simp [h0, Id.run, pure]
  · have hbeq : (pastBlocks.size == 0) = false := beq_false_of_ne h0
    have hMaxTok : pastBlocks.foldl (fun mx blk => max mx blk.commitment.tokenCount) 0 = m := by
      rw [maxTokInBlock_uniform pastBlocks m hTok]; simp [hbeq]
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte, hMaxTok]
    have hVLoop : ∀ (rValCol : Array E) (steps : List Nat) (tc0 : Transcript) (init : Array CrossValueRowStepProof),
        (forIn (m := Id) steps (MProd.mk tc0 init) fun step r => do
          let rowIndices := pastBlocks.map fun blk =>
            let tok := min step (blk.commitment.tokenCount - 1)
            kvBlockRowIndex blk.commitment.tokenCount l true tok
          let (kvOpen, tc') := proveFoldedKVOpening r.1 pastBlocks rowIndices rValCol numQueries
          pure PUnit.unit
          pure (ForInStep.yield (MProd.mk tc' (r.2.push { step := step, kvOpening := kvOpen })))).run.2.foldl
            (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 =
        init.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 +
          steps.length * concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
      intro rValCol steps
      induction steps with
      | nil => intro tc0 init; simp [Id.run_pure]
      | cons step tl ih =>
        intro tc0 init
        simp only [List.forIn_cons, Id.run_bind, List.length_cons]
        let rowIdx := pastBlocks.map fun blk =>
          let tok := min step (blk.commitment.tokenCount - 1)
          kvBlockRowIndex blk.commitment.tokenCount l true tok
        let res := proveFoldedKVOpening tc0 pastBlocks rowIdx rValCol numQueries
        rw [ih res.2 (init.push { step := step, kvOpening := res.1 }), array_foldl_push_add]
        have hOne : foldedKVOpeningHashes res.1 =
            concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries :=
          proveFoldedKVOpening_hashes_eq_costModel tc0 pastBlocks rowIdx rValCol s.keyValueWidth numQueries
            hPadded hDepth
        rw [hOne, Nat.succ_mul]; omega
    let tAfter := (forIn (m := Id) (List.range m) tr7 fun u r => do
      let r' ← forIn (m := Id) (List.range s.queryHeads) r fun h r => do
        pure PUnit.unit
        pure (ForInStep.yield (r.absorbBytes "layer.valMix"
          (eArrayToBytes (((heads.getD u #[]).getD h default).pastMixFull.map intToE))))
      pure PUnit.unit
      pure (ForInStep.yield r')).run
    let ch := challengeVecE tAfter "layer.val.rCol" (kvColVars s.keyValueWidth)
    have hRes := hVLoop ch.1 (List.range m) ch.2 #[]
    rw [List.length_range, Array.foldl_empty, Nat.zero_add] at hRes
    exact hRes

/-- **Extrinsic Theorem (`proveLayerTurn_structural_hashes`):**
    Exact past-KV Merkle hash count, total Merkle hash count, and `crossScoreProofs` shape
    for one layer produced by `proveLayerTurn`. -/
theorem proveLayerTurn_structural_hashes
    (s : Settings) (tables : Tables) (w : Weights) (pw : ProverWeights)
    (st : SessionState) (pastKV : KVCache) (pastBlocks : Array ProverKVBlock)
    (l m numQueries : Nat) (lyr : Layer) (tr : Transcript)
    (lp : LayerTurnProof) (trOut : Transcript)
    (hProveL : proveLayerTurn s tables w pw st pastKV pastBlocks l lyr numQueries tr = (lp, trOut))
    (hl : l < s.layers)
    (hIn : lyr.input.size = m)
    (hPW : ProverWeightsWF pw s)
    (hPadded : ∀ b, (hb : b < pastBlocks.size) →
      (pastBlocks[b]'hb).paddedWidth = 2 ^ log2Ceil s.keyValueWidth)
    (hDepth : ∀ b, (hb : b < pastBlocks.size) →
      ∀ colIdx, ((pastBlocks[b]'hb).tree.openCol colIdx).siblings.size = log2Ceil s.keyValueWidth)
    (hTok : ∀ b, (hb : b < pastBlocks.size) → (pastBlocks[b]'hb).commitment.tokenCount = m) :
    let topDepth := log2Ceil (2 + 7 * s.layers)
    let P := pastBlocks.size
    let maxTok := if P == 0 then 0 else m
    let crossScoreCount := if P == 0 then 0 else m * s.queryHeads * maxTok
    let crossValCount := if P == 0 then 0 else maxTok
    let oneKVOpenH := concreteFoldedKVOpenHashes s.keyValueWidth P numQueries
    let layerMatMulH :=
      concreteWeightOpenHashes topDepth s.queryWidth numQueries +
      concreteWeightOpenHashes topDepth s.keyValueWidth numQueries +
      concreteWeightOpenHashes topDepth s.keyValueWidth numQueries +
      concreteWeightOpenHashes topDepth s.width numQueries +
      concreteWeightOpenHashes topDepth s.hidden numQueries +
      concreteWeightOpenHashes topDepth s.hidden numQueries +
      concreteWeightOpenHashes topDepth s.width numQueries
    lp.crossScoreProofs.size = crossScoreCount ∧
    (∀ idx, (hidx : idx < lp.crossScoreProofs.size) →
      (lp.crossScoreProofs[idx]'hidx).kvOpening.rowIndices.size = P) ∧
    lp.crossScoreProofs.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 =
      crossScoreCount * oneKVOpenH ∧
    lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 =
      crossValCount * oneKVOpenH ∧
    (weightOpeningHashes lp.wqProof.weightOpening +
     weightOpeningHashes lp.wkProof.weightOpening +
     weightOpeningHashes lp.wvProof.weightOpening +
     lp.crossScoreProofs.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
     lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 +
     weightOpeningHashes lp.woProof.weightOpening +
     weightOpeningHashes lp.wGateProof.weightOpening +
     weightOpeningHashes lp.wUpProof.weightOpening +
     weightOpeningHashes lp.wDownProof.weightOpening) =
    layerMatMulH + (crossScoreCount + crossValCount) * oneKVOpenH := by
  subst hIn
  unfold proveLayerTurn at hProveL
  try extract_lets at hProveL
  split at hProveL; rename_i attnNormProof tr1 _
  try extract_lets at hProveL
  split at hProveL; rename_i wqProof tr2 hwq
  split at hProveL; rename_i wkProof tr3 hwk
  split at hProveL; rename_i wvProof tr4 hwv
  try extract_lets at hProveL
  split at hProveL; rename_i qkvFits16Proof tr5 _
  try extract_lets at hProveL
  split at hProveL; rename_i qkvClampProof tr6 _
  try extract_lets at hProveL
  split at hProveL; rename_i crossScoreProofs tr7 hcs
  split at hProveL; rename_i crossValRowProofs tr8 hcv
  try extract_lets at hProveL
  split at hProveL; rename_i exLogUp tr9 _
  try extract_lets at hProveL
  split at hProveL; rename_i woProof tr10 hwo
  try extract_lets at hProveL
  split at hProveL; rename_i ffnNormProof tr11 _
  try extract_lets at hProveL
  split at hProveL; rename_i wGateProof tr12 hwGate
  split at hProveL; rename_i wUpProof tr13 hwUp
  try extract_lets at hProveL
  split at hProveL; rename_i ffnF16Vals siluPairs gatedMat _
  split at hProveL; rename_i ffnFits16Proof tr14 _
  split at hProveL; rename_i siluLogUp tr15 _
  try extract_lets at hProveL
  split at hProveL; rename_i wDownProof tr16 hwDown
  try extract_lets at hProveL
  injection hProveL with hLPEq _
  subst hLPEq
  have hSc := proveLayerTurn_crossScore_spec s pastBlocks l lyr.input.size numQueries
    (lyr.attention.projected.map (·.query)) tr6 hPadded hDepth hTok
  rw [hcs] at hSc
  have hVl : crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 =
      (if pastBlocks.size == 0 then 0 else (if pastBlocks.size == 0 then 0 else lyr.input.size)) *
        concreteFoldedKVOpenHashes s.keyValueWidth pastBlocks.size numQueries := by
    rw [show crossValRowProofs = _ from (congrArg Prod.fst hcv).symm]
    exact proveLayerTurn_crossVal_hashes s pastBlocks l lyr.input.size numQueries _ tr7 hPadded hDepth hTok
  have hWq : weightOpeningHashes wqProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.queryWidth numQueries := by
    rw [show wqProof = _ from (congrArg Prod.fst hwq).symm]
    exact proveBatchMatMul_hashes_eq tr1 pw _ s.width s.queryWidth _ numQueries _ _
      hPW.topTree_siblings (hPW.wq_wf l hl)
  have hWk : weightOpeningHashes wkProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.keyValueWidth numQueries := by
    rw [show wkProof = _ from (congrArg Prod.fst hwk).symm]
    exact proveBatchMatMul_hashes_eq tr2 pw _ s.width s.keyValueWidth _ numQueries _ _
      hPW.topTree_siblings (hPW.wk_wf l hl)
  have hWv : weightOpeningHashes wvProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.keyValueWidth numQueries := by
    rw [show wvProof = _ from (congrArg Prod.fst hwv).symm]
    exact proveBatchMatMul_hashes_eq tr3 pw _ s.width s.keyValueWidth _ numQueries _ _
      hPW.topTree_siblings (hPW.wv_wf l hl)
  have hWo : weightOpeningHashes woProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.width numQueries := by
    rw [show woProof = _ from (congrArg Prod.fst hwo).symm]
    exact proveBatchMatMul_hashes_eq tr9 pw _ s.queryWidth s.width _ numQueries _ _
      hPW.topTree_siblings (hPW.wo_wf l hl)
  have hWGate : weightOpeningHashes wGateProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.hidden numQueries := by
    rw [show wGateProof = _ from (congrArg Prod.fst hwGate).symm]
    exact proveBatchMatMul_hashes_eq tr11 pw _ s.width s.hidden _ numQueries _ _
      hPW.topTree_siblings (hPW.wGate_wf l hl)
  have hWUp : weightOpeningHashes wUpProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.hidden numQueries := by
    rw [show wUpProof = _ from (congrArg Prod.fst hwUp).symm]
    exact proveBatchMatMul_hashes_eq tr12 pw _ s.width s.hidden _ numQueries _ _
      hPW.topTree_siblings (hPW.wUp_wf l hl)
  have hWDown : weightOpeningHashes wDownProof.weightOpening =
      concreteWeightOpenHashes (log2Ceil (2 + 7 * s.layers)) s.width numQueries := by
    rw [show wDownProof = _ from (congrArg Prod.fst hwDown).symm]
    exact proveBatchMatMul_hashes_eq tr15 pw _ s.hidden s.width _ numQueries _ _
      hPW.topTree_siblings (hPW.wDown_wf l hl)
  dsimp only at hSc ⊢
  refine ⟨hSc.1, hSc.2.1, hSc.2.2, hVl, ?_⟩
  rw [hWq, hWk, hWv, hSc.2.2, hVl, hWo, hWGate, hWUp, hWDown, Nat.add_mul]
  omega

/-! ## 8. Full `proveTurn` Structural Extrinsic Theorems -/

private theorem if_not_eq_some {α : Type} {c : Bool} {a : Option α} {v : α}
    (h : (if (!c) = true then none else a) = some v) : c = true ∧ a = some v := by
  cases c
  · simp at h
  · exact ⟨rfl, by simpa using h⟩

private theorem list_forIn_id_push_eq_foldl {α β γ : Type}
    (xs : List γ) (init : Array α) (tr0 : β) (step : γ → β → α × β) :
    (Id.run do
      let mut arr := init
      let mut tr := tr0
      for x in xs do
        let (v, tr') := step x tr
        arr := arr.push v
        tr := tr'
      return (arr, tr)) =
    xs.foldl (fun p x => let q := step x p.2; (p.1.push q.1, q.2)) (init, tr0) := by
  induction xs generalizing init tr0 with
  | nil => rfl
  | cons x tl ih =>
    simp only [List.foldl_cons]
    have hStep : (Id.run do
        let mut arr := init
        let mut tr := tr0
        for y in (x :: tl) do
          let (v, tr') := step y tr
          arr := arr.push v
          tr := tr'
        return (arr, tr)) =
      (Id.run do
        let mut arr := init.push (step x tr0).1
        let mut tr := (step x tr0).2
        for y in tl do
          let (v, tr') := step y tr
          arr := arr.push v
          tr := tr'
        return (arr, tr)) := by
      rcases h : step x tr0 with ⟨v, tr'⟩
      simp [h]
    rw [hStep]
    exact ih (init.push (step x tr0).1) (step x tr0).2

/-- **Extrinsic Theorem (`proveTurn_kvRowsCommitted_eq_costModel`):**
    Whenever `proveTurn` succeeds, `(measureTurnProof proof).kvRowsCommitted` equals
    `CostModel.m3bBaselineTurnCost.kvRowsCommitted` (`s.layers * 2 * turn.tokens.size + blindingRows`). -/
theorem proveTurn_kvRowsCommitted_eq_costModel
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverWeights)
    (ps : ProverState) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (blindingRows numQueries : Nat)
    (proof : TurnProof) (nextPS : ProverState) (counters : ExactCounters)
    (hProve : proveTurn s t w pw ps turn spans receipt? macKey blindingRows numQueries =
      some (proof, nextPS, counters)) :
    (measureTurnProof proof).kvRowsCommitted =
      (m3bBaselineTurnCost s ps.warmBlocks.size turn.tokens.size t.exponential.size
        blindingRows numQueries (measureActiveTableSizes proof)
        ProverConfig.m3bBaseline).kvRowsCommitted := by
  unfold proveTurn at hProve
  rcases if_not_eq_some hProve with ⟨_, hProve⟩
  try extract_lets at hProve
  split at hProve; rename_i chunkLayers newBlocks hFLC
  try extract_lets at hProve
  rcases if_not_eq_some hProve with ⟨_, hProve⟩
  try extract_lets at hProve
  split at hProve; rename_i newCommit newProverBlk hKV
  try extract_lets at hProve
  split at hProve; rename_i embOpenings tr1 _
  split at hProve; rename_i layerProofs tr2 _
  try extract_lets at hProve
  split at hProve; rename_i rNewKV tr2a _
  try extract_lets at hProve
  split at hProve; rename_i bindOps tr3 _
  split at hProve; rename_i finalNormProof tr4 _
  split at hProve; rename_i headProof tr5 _
  try extract_lets at hProve
  have hP : proof = _ := (congrArg Prod.fst (Option.some.inj hProve)).symm
  have hShapes := firstLayersChunk_shapes s t w ps.kv
    (turn.tokens.map fun tok => w.embedding.entry tok) s.layers
  rw [hFLC] at hShapes
  rcases hShapes with ⟨_, hBSz, _, _, hKeySz⟩
  have hRows := commitKVBlock_rows_eq_costModel s newBlocks
    ps.session.turnsVerified ps.session.totalTokens turn.tokens.size blindingRows
    ps.warmBlocks.size t.exponential.size numQueries (measureActiveTableSizes proof)
    (blake2bHash "KVProve/TurnSeed" (ps.baseSeed ++ u64ToLEBytes ps.session.turnsVerified.toUInt64))
    hBSz (fun h => by simpa using hKeySz 0 h)
  rw [hKV] at hRows
  unfold measureTurnProof
  dsimp only
  rw [hP]
  exact hRows

/-- **Extrinsic Theorem (`proveTurn_activePastKVBlocks_eq_costModel`):**
    Whenever `proveTurn` succeeds on a model with `0 < s.layers`, well-formed `ProverWeights`,
    and uniform past KV blocks (each with `tokenCount = turn.tokens.size`),
    `(measureTurnProof proof).activePastKVBlocks` equals `CostModel`'s exact `activePastKVBlocks`. -/
theorem proveTurn_activePastKVBlocks_eq_costModel
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverWeights)
    (ps : ProverState) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (blindingRows numQueries : Nat)
    (proof : TurnProof) (nextPS : ProverState) (counters : ExactCounters)
    (hLayers : 0 < s.layers)
    (hPW : ProverWeightsWF pw s)
    (hPadded : ∀ b, (hb : b < ps.warmBlocks.size) →
      (ps.warmBlocks[b]'hb).paddedWidth = 2 ^ log2Ceil s.keyValueWidth)
    (hDepth : ∀ b, (hb : b < ps.warmBlocks.size) →
      ∀ colIdx, ((ps.warmBlocks[b]'hb).tree.openCol colIdx).siblings.size = log2Ceil s.keyValueWidth)
    (hTok : ∀ b, (hb : b < ps.warmBlocks.size) →
      (ps.warmBlocks[b]'hb).commitment.tokenCount = turn.tokens.size)
    (hProve : proveTurn s t w pw ps turn spans receipt? macKey blindingRows numQueries =
      some (proof, nextPS, counters)) :
    (measureTurnProof proof).activePastKVBlocks =
      (m3bBaselineTurnCost s ps.warmBlocks.size turn.tokens.size t.exponential.size
        blindingRows numQueries (measureActiveTableSizes proof)
        ProverConfig.m3bBaseline).activePastKVBlocks := by
  rw [m3bBaseline_activePastKVBlocks_eq_pastBlocks]
  unfold proveTurn at hProve
  rcases if_not_eq_some hProve with ⟨hPreTrue, hProve⟩
  try extract_lets at hProve
  split at hProve; rename_i chunkLayers newBlocks hFLC
  try extract_lets at hProve
  rcases if_not_eq_some hProve with ⟨_, hProve⟩
  try extract_lets at hProve
  split at hProve; rename_i newCommit newProverBlk _
  try extract_lets at hProve
  split at hProve; rename_i embOpenings tr1 _
  split at hProve; rename_i layerProofs tr2 hLyr
  try extract_lets at hProve
  split at hProve; rename_i rNewKV tr2a _
  try extract_lets at hProve
  split at hProve; rename_i bindOps tr3 _
  split at hProve; rename_i finalNormProof tr4 _
  split at hProve; rename_i headProof tr5 _
  try extract_lets at hProve
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hPreTrue
  have hWF : wellFormed s t w = true := hPreTrue.1.1.1.1.1.1
  have hExtPos : 0 < turn.externalInput.size := hPreTrue.1.1.1.1.2
  have hMPos : 0 < turn.tokens.size := by
    unfold Turn.tokens; rw [Array.size_append]; omega
  have hQHeadsPos : 0 < s.queryHeads := by
    unfold wellFormed at hWF
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hWF
    exact hWF.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  have hP : proof = _ := (congrArg Prod.fst (Option.some.inj hProve)).symm
  subst hP
  unfold measureTurnProof
  dsimp only
  let embNew := turn.tokens.map fun tok => w.embedding.entry tok
  have hShapes := firstLayersChunk_shapes s t w ps.kv embNew s.layers
  rw [hFLC] at hShapes
  rcases hShapes with ⟨hLSz, _, _, hInSz, _⟩
  generalize hPL : proveLayerTurn s t w pw ps.session ps.kv ps.warmBlocks = f at hLyr
  let lyrFn : Nat → Transcript → LayerTurnProof × Transcript :=
    fun l tr => f l (chunkLayers.entry l) numQueries tr
  have hFoldSpec : ∀ (ls : List Nat) (init : Array LayerTurnProof) (tr0' : Transcript),
      (∀ l ∈ ls, l < s.layers) →
      (∀ idx, (hidx : idx < init.size) →
        (init[idx]'hidx).crossScoreProofs.size =
          (if ps.warmBlocks.size == 0 then 0 else turn.tokens.size * s.queryHeads * (if ps.warmBlocks.size == 0 then 0 else turn.tokens.size)) ∧
        (∀ j, (hj : j < (init[idx]'hidx).crossScoreProofs.size) →
          ((init[idx]'hidx).crossScoreProofs[j]'hj).kvOpening.rowIndices.size = ps.warmBlocks.size)) →
      let res := ls.foldl (fun p l => let q := lyrFn l p.2; (p.1.push q.1, q.2)) (init, tr0')
      res.1.size = init.size + ls.length ∧
      (∀ idx, (hidx : idx < res.1.size) →
        (res.1[idx]'hidx).crossScoreProofs.size =
          (if ps.warmBlocks.size == 0 then 0 else turn.tokens.size * s.queryHeads * (if ps.warmBlocks.size == 0 then 0 else turn.tokens.size)) ∧
        (∀ j, (hj : j < (res.1[idx]'hidx).crossScoreProofs.size) →
          ((res.1[idx]'hidx).crossScoreProofs[j]'hj).kvOpening.rowIndices.size = ps.warmBlocks.size)) := by
    intro ls
    induction ls with
    | nil => intro init tr0' _ hinit; exact ⟨by simp, hinit⟩
    | cons l tl ih =>
      intro init tr0' hall hinit
      simp only [List.foldl_cons, List.length_cons]
      have hl : l < s.layers := hall l (List.Mem.head _)
      have hLyrIn : (chunkLayers.entry l).input.size = turn.tokens.size := by
        have hlt : l < chunkLayers.size := by rw [hLSz]; exact hl
        dsimp only [Array.entry]
        rw [array_getD_eq chunkLayers l default hlt]
        simpa [embNew] using hInSz l hlt
      have hLP := proveLayerTurn_structural_hashes s t w pw ps.session ps.kv ps.warmBlocks
        l turn.tokens.size numQueries _ tr0' (lyrFn l tr0').1 (lyrFn l tr0').2
        (by rw [hPL]) hl hLyrIn hPW hPadded hDepth hTok
      have hInit' : ∀ idx, (hidx : idx < (init.push (lyrFn l tr0').1).size) →
          ((init.push (lyrFn l tr0').1)[idx]'hidx).crossScoreProofs.size =
            (if ps.warmBlocks.size == 0 then 0 else turn.tokens.size * s.queryHeads * (if ps.warmBlocks.size == 0 then 0 else turn.tokens.size)) ∧
          (∀ j, (hj : j < ((init.push (lyrFn l tr0').1)[idx]'hidx).crossScoreProofs.size) →
            (((init.push (lyrFn l tr0').1)[idx]'hidx).crossScoreProofs[j]'hj).kvOpening.rowIndices.size = ps.warmBlocks.size) := by
        intro idx hidx
        simp only [Array.size_push] at hidx
        by_cases hlt : idx < init.size
        · rw [Array.getElem_push_lt hlt]; exact hinit idx hlt
        · have heq : idx = init.size := by omega
          subst heq; rw [Array.getElem_push_eq]; exact ⟨hLP.1, hLP.2.1⟩
      have hRest := ih (init.push (lyrFn l tr0').1) (lyrFn l tr0').2
        (fun x hx => hall x (List.Mem.tail _ hx)) hInit'
      refine ⟨?_, hRest.2⟩
      rw [hRest.1]; simp only [Array.size_push]; omega
  have hLyrEq : (layerProofs, tr2) = (List.range s.layers).foldl (fun p l => let q := lyrFn l p.2; (p.1.push q.1, q.2)) (#[], tr1) := by
    rw [← hLyr]
    exact list_forIn_id_push_eq_foldl (List.range s.layers) #[] tr1 lyrFn
  have hF := hFoldSpec (List.range s.layers) #[] tr1
    (fun l hl => List.mem_range.mp hl) (fun idx hidx => by simp at hidx)
  rw [List.length_range, ← hLyrEq] at hF
  dsimp only at hF
  have hlps0 : 0 < layerProofs.size := by rw [hF.1]; simpa using hLayers
  rw [Array.getElem?_eq_getElem hlps0]
  dsimp only
  have h0Spec := hF.2 0 hlps0
  by_cases hP0 : ps.warmBlocks.size = 0
  · have hSc0 : (layerProofs[0]'hlps0).crossScoreProofs.size = 0 := by simpa [hP0] using h0Spec.1
    rw [Array.getElem?_eq_none (by omega), hP0]
  · have hbeq : (ps.warmBlocks.size == 0) = false := beq_false_of_ne hP0
    have hScPos : 0 < (layerProofs[0]'hlps0).crossScoreProofs.size := by
      rw [h0Spec.1]
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      exact Nat.mul_pos (Nat.mul_pos hMPos hQHeadsPos) hMPos
    rw [Array.getElem?_eq_getElem hScPos]
    exact h0Spec.2 0 hScPos

/-- Helper projecting the 2nd (`merkleHashes`) component out of `measureTurnProof`'s 4-tuple fold. -/
private theorem measureTurnProof_layerFold_hashes (lps : Array LayerTurnProof) (r0 h0 lg0 b0 : Nat) :
    (lps.foldl (fun (r, h, lg, b) lp =>
      let r1 :=
        rmsNormRounds lp.attnNorm +
        lp.wqProof.sumcheck.rounds.size + lp.wkProof.sumcheck.rounds.size +
        lp.wvProof.sumcheck.rounds.size +
        logupSumcheckRounds lp.qkvFits16Proof.logup + logupSumcheckRounds lp.qkvClampProof.logup +
        lp.crossScoreProofs.foldl (fun a sp => a + sp.sumcheck.rounds.size) 0 +
        logupSumcheckRounds lp.exLogUp +
        lp.woProof.sumcheck.rounds.size +
        rmsNormRounds lp.ffnNorm +
        lp.wGateProof.sumcheck.rounds.size + lp.wUpProof.sumcheck.rounds.size +
        logupSumcheckRounds lp.ffnFits16Proof.logup + logupSumcheckRounds lp.siluLogUp.logup +
        lp.wDownProof.sumcheck.rounds.size
      let h1 :=
        weightOpeningHashes lp.wqProof.weightOpening +
        weightOpeningHashes lp.wkProof.weightOpening +
        weightOpeningHashes lp.wvProof.weightOpening +
        lp.crossScoreProofs.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 +
        weightOpeningHashes lp.woProof.weightOpening +
        weightOpeningHashes lp.wGateProof.weightOpening +
        weightOpeningHashes lp.wUpProof.weightOpening +
        weightOpeningHashes lp.wDownProof.weightOpening
      let lg1 :=
        rmsNormLogupEntries lp.attnNorm +
        logupTotalLookups lp.qkvFits16Proof.logup + logupTotalLookups lp.qkvClampProof.logup +
        logupTotalLookups lp.exLogUp +
        rmsNormLogupEntries lp.ffnNorm +
        logupTotalLookups lp.ffnFits16Proof.logup + logupTotalLookups lp.siluLogUp.logup
      let b1 :=
        rmsNormBytes lp.attnNorm +
        batchMatMulBytes lp.wqProof + batchMatMulBytes lp.wkProof + batchMatMulBytes lp.wvProof +
        16 * lp.qkvFits16Proof.limbsHi.size + logupProofBytes lp.qkvFits16Proof.logup +
        16 * lp.qkvClampProof.activeTable.size + logupProofBytes lp.qkvClampProof.logup +
        lp.crossScoreProofs.foldl (fun a sp =>
          a + 24 * sp.claimedScores.size + sumcheckProofBytes sp.sumcheck +
            foldedKVOpeningBytes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningBytes vp.kvOpening) 0 +
        logupProofBytes lp.exLogUp +
        batchMatMulBytes lp.woProof +
        rmsNormBytes lp.ffnNorm +
        batchMatMulBytes lp.wGateProof + batchMatMulBytes lp.wUpProof +
        16 * lp.ffnFits16Proof.limbsHi.size + logupProofBytes lp.ffnFits16Proof.logup +
        16 * lp.siluLogUp.activeTable.size + logupProofBytes lp.siluLogUp.logup +
        batchMatMulBytes lp.wDownProof
      (r + r1, h + h1, lg + lg1, b + b1)) (r0, h0, lg0, b0)).2.1 =
    lps.foldl (fun h lp =>
      h + (weightOpeningHashes lp.wqProof.weightOpening +
        weightOpeningHashes lp.wkProof.weightOpening +
        weightOpeningHashes lp.wvProof.weightOpening +
        lp.crossScoreProofs.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 +
        weightOpeningHashes lp.woProof.weightOpening +
        weightOpeningHashes lp.wGateProof.weightOpening +
        weightOpeningHashes lp.wUpProof.weightOpening +
        weightOpeningHashes lp.wDownProof.weightOpening)) h0 := by
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  induction lps.toList generalizing r0 h0 lg0 b0 with
  | nil => rfl
  | cons lp tl ih =>
    simp only [List.foldl_cons]
    exact ih _ _ _ _

/-- **Extrinsic Theorem (`proveTurn_merkleHashes_eq_costModel`):**
    Whenever `proveTurn` succeeds with well-formed `ProverWeights` (e.g. from `commitWeights_wf`)
    and uniform past KV blocks (e.g. from `commitKVBlock_wf`), `(measureTurnProof proof).merkleHashes`
    equals `CostModel.m3bBaselineTurnCost.merkleHashes` **exactly** across all embedding openings,
    all `7 * L` per-layer MatMul openings, all cross-turn past-KV score & value openings, all
    `L * 2 * m` new-KV binding openings, and the final `W_head` opening. -/
theorem proveTurn_merkleHashes_eq_costModel
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverWeights)
    (ps : ProverState) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (blindingRows numQueries : Nat)
    (proof : TurnProof) (nextPS : ProverState) (counters : ExactCounters)
    (hPW : ProverWeightsWF pw s)
    (hPadded : ∀ b, (hb : b < ps.warmBlocks.size) →
      (ps.warmBlocks[b]'hb).paddedWidth = 2 ^ log2Ceil s.keyValueWidth)
    (hDepth : ∀ b, (hb : b < ps.warmBlocks.size) →
      ∀ colIdx, ((ps.warmBlocks[b]'hb).tree.openCol colIdx).siblings.size = log2Ceil s.keyValueWidth)
    (hTok : ∀ b, (hb : b < ps.warmBlocks.size) →
      (ps.warmBlocks[b]'hb).commitment.tokenCount = turn.tokens.size)
    (hProve : proveTurn s t w pw ps turn spans receipt? macKey blindingRows numQueries =
      some (proof, nextPS, counters)) :
    (measureTurnProof proof).merkleHashes =
      (m3bBaselineTurnCost s ps.warmBlocks.size turn.tokens.size t.exponential.size
        blindingRows numQueries (measureActiveTableSizes proof)
        ProverConfig.m3bBaseline).merkleHashes := by
  unfold proveTurn at hProve
  rcases if_not_eq_some hProve with ⟨_, hProve⟩
  try extract_lets at hProve
  split at hProve; rename_i chunkLayers newBlocks hFLC
  try extract_lets at hProve
  rcases if_not_eq_some hProve with ⟨_, hProve⟩
  try extract_lets at hProve
  split at hProve; rename_i newCommit newProverBlk hKV
  try extract_lets at hProve
  split at hProve; rename_i embOpenings tr1 hEmb
  split at hProve; rename_i layerProofs tr2 hLyr
  try extract_lets at hProve
  split at hProve; rename_i rNewKV tr2a _
  try extract_lets at hProve
  split at hProve; rename_i bindOps tr3 hBind
  split at hProve; rename_i finalNormProof tr4 _
  split at hProve; rename_i headProof tr5 hHD
  try extract_lets at hProve
  have hP : proof = _ := (congrArg Prod.fst (Option.some.inj hProve)).symm
  subst hP
  unfold measureTurnProof m3bBaselineTurnCost activePastKVBlocks
  dsimp only [ProverConfig.m3bBaseline]
  rw [measureTurnProof_layerFold_hashes]
  let m := turn.tokens.size
  let topDepth := log2Ceil (2 + 7 * s.layers)
  let embNew := turn.tokens.map fun tok => w.embedding.entry tok
  -- 1. Embedding openings
  let tr0 := (Transcript.init "KVProve.FullTurn.v1")
    |>.absorbBytes "session.weightRoot" pw.commitment.root
    |>.absorbBytes "session.prevSeal" ps.session.transcriptSeal
    |>.absorbBytes "turn.newKVRoot" newCommit.merkleRoot
    |>.absorbBytes "turn.tokens" (natArrayToBytes turn.tokens)
  let embFn : Nat → Transcript → WeightRowOpeningProof × Transcript :=
    fun u tr =>
      let tok := turn.tokens.getD u 0
      let rowE := (embNew.entry u).map intToE
      proveWeightRowOpening tr pw (weightMatrixIndex s.layers .embedding) tok rowE numQueries
  have hEmbFold : ∀ (us : List Nat) (init : Array WeightRowOpeningProof) (tr0' : Transcript),
      (us.foldl (fun p u => let q := embFn u p.2; (p.1.push q.1, q.2)) (init, tr0')).1.foldl
        (fun a op => a + weightRowOpeningHashes op) 0 =
      init.foldl (fun a op => a + weightRowOpeningHashes op) 0 +
        us.length * concreteWeightRowOpenHashes topDepth s.width numQueries := by
    intro us
    induction us with
    | nil => intro init tr0'; simp
    | cons u tl ih =>
      intro init tr0'
      simp only [List.foldl_cons, List.length_cons]
      rw [ih, array_foldl_push_add]
      rw [proveWeightRowOpening_hashes_eq tr0' pw _ _ s.vocabulary s.width topDepth numQueries _
        hPW.topTree_siblings hPW.emb_wf, Nat.succ_mul]
      omega
  have hEmbHashes : embOpenings.foldl (fun a op => a + weightRowOpeningHashes op) 0 =
      m * concreteWeightRowOpenHashes topDepth s.width numQueries := by
    have hEq' : (embOpenings, tr1) = (List.range m).foldl (fun p u => let q := embFn u p.2; (p.1.push q.1, q.2)) (#[], tr0) := by
      rw [← hEmb]
      exact list_forIn_id_push_eq_foldl (List.range m) #[] tr0 embFn
    have hF := hEmbFold (List.range m) #[] tr0
    rw [List.length_range, ← hEq'] at hF
    simpa using hF
  -- 2. Layer hashes
  have hShapes := firstLayersChunk_shapes s t w ps.kv embNew s.layers
  rw [hFLC] at hShapes
  rcases hShapes with ⟨hLSz, _, _, hInSz, _⟩
  let layerHashConst :=
    (concreteWeightOpenHashes topDepth s.queryWidth numQueries +
     concreteWeightOpenHashes topDepth s.keyValueWidth numQueries +
     concreteWeightOpenHashes topDepth s.keyValueWidth numQueries +
     concreteWeightOpenHashes topDepth s.width numQueries +
     concreteWeightOpenHashes topDepth s.hidden numQueries +
     concreteWeightOpenHashes topDepth s.hidden numQueries +
     concreteWeightOpenHashes topDepth s.width numQueries) +
    ((if ps.warmBlocks.size == 0 then 0 else m * s.queryHeads * (if ps.warmBlocks.size == 0 then 0 else m)) +
     (if ps.warmBlocks.size == 0 then 0 else (if ps.warmBlocks.size == 0 then 0 else m))) *
      concreteFoldedKVOpenHashes s.keyValueWidth ps.warmBlocks.size numQueries
  generalize hPL : proveLayerTurn s t w pw ps.session ps.kv ps.warmBlocks = f at hLyr
  let lyrFn : Nat → Transcript → LayerTurnProof × Transcript :=
    fun l tr => f l (chunkLayers.entry l) numQueries tr
  let lpHashFn (lp : LayerTurnProof) : Nat :=
    weightOpeningHashes lp.wqProof.weightOpening +
    weightOpeningHashes lp.wkProof.weightOpening +
    weightOpeningHashes lp.wvProof.weightOpening +
    lp.crossScoreProofs.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
    lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 +
    weightOpeningHashes lp.woProof.weightOpening +
    weightOpeningHashes lp.wGateProof.weightOpening +
    weightOpeningHashes lp.wUpProof.weightOpening +
    weightOpeningHashes lp.wDownProof.weightOpening
  have hLyrFold : ∀ (ls : List Nat) (init : Array LayerTurnProof) (tr0' : Transcript),
      (∀ l ∈ ls, l < s.layers) →
      (ls.foldl (fun p l => let q := lyrFn l p.2; (p.1.push q.1, q.2)) (init, tr0')).1.foldl (fun h lp => h + lpHashFn lp) 0 =
      init.foldl (fun h lp => h + lpHashFn lp) 0 + ls.length * layerHashConst := by
    intro ls
    induction ls with
    | nil => intro init tr0' _; simp
    | cons l tl ih =>
      intro init tr0' hall
      simp only [List.foldl_cons, List.length_cons]
      have hl : l < s.layers := hall l (List.Mem.head _)
      have hLyrIn : (chunkLayers.entry l).input.size = m := by
        have hlt : l < chunkLayers.size := by rw [hLSz]; exact hl
        dsimp only [Array.entry]
        rw [array_getD_eq chunkLayers l default hlt]
        simpa [embNew, m] using hInSz l hlt
      rw [ih _ _ (fun x hx => hall x (List.Mem.tail _ hx)), array_foldl_push_add]
      have hLP : lpHashFn (lyrFn l tr0').1 = layerHashConst :=
        (proveLayerTurn_structural_hashes s t w pw ps.session ps.kv ps.warmBlocks
          l m numQueries _ tr0' (lyrFn l tr0').1 (lyrFn l tr0').2
          (by rw [hPL]) hl hLyrIn hPW hPadded hDepth hTok).2.2.2.2
      change init.foldl (fun h lp => h + lpHashFn lp) 0 + lpHashFn (lyrFn l tr0').1 + tl.length * layerHashConst = _
      rw [hLP, Nat.succ_mul]
      omega
  have hLayerHashes : layerProofs.foldl (fun h lp => h + lpHashFn lp) 0 = s.layers * layerHashConst := by
    have hEq' : (layerProofs, tr2) = (List.range s.layers).foldl (fun p l => let q := lyrFn l p.2; (p.1.push q.1, q.2)) (#[], tr1) := by
      rw [← hLyr]
      exact list_forIn_id_push_eq_foldl (List.range s.layers) #[] tr1 lyrFn
    have hF := hLyrFold (List.range s.layers) #[] tr1 (fun l hl => List.mem_range.mp hl)
    rw [List.length_range, ← hEq'] at hF
    simpa using hF
  -- 3. New KV binding openings
  have hNewBlkWF := commitKVBlock_wf newBlocks ps.session.turnsVerified ps.session.totalTokens
    s.keyValueWidth blindingRows
    (blake2bHash "KVProve/TurnSeed" (ps.baseSeed ++ u64ToLEBytes ps.session.turnsVerified.toUInt64))
  rw [hKV] at hNewBlkWF
  dsimp only at hNewBlkWF
  let bindFn (rIdx : Nat) (tr : Transcript) : FoldedKVOpeningProof × Transcript :=
    proveFoldedKVOpening tr #[newProverBlk] #[rIdx] rNewKV numQueries
  have hBindFold : ∀ (rs : List Nat) (init : Array FoldedKVOpeningProof) (tr0' : Transcript),
      (rs.foldl (fun p rIdx => let q := bindFn rIdx p.2; (p.1.push q.1, q.2)) (init, tr0')).1.foldl
        (fun a op => a + foldedKVOpeningHashes op) 0 =
      init.foldl (fun a op => a + foldedKVOpeningHashes op) 0 +
        rs.length * concreteFoldedKVOpenHashes s.keyValueWidth 1 numQueries := by
    intro rs
    induction rs with
    | nil => intro init tr0'; simp
    | cons rIdx tl ih =>
      intro init tr0'
      simp only [List.foldl_cons, List.length_cons]
      rw [ih, array_foldl_push_add]
      have hOne : foldedKVOpeningHashes (bindFn rIdx tr0').1 =
          concreteFoldedKVOpenHashes s.keyValueWidth 1 numQueries := by
        apply proveFoldedKVOpening_hashes_eq_costModel
        · intro b hb
          have hb0 : b = 0 := by simp at hb; omega
          subst hb0; exact hNewBlkWF.paddedWidth_eq
        · intro b hb colIdx
          have hb0 : b = 0 := by simp at hb; omega
          subst hb0; exact hNewBlkWF.openCol_siblings colIdx
      rw [hOne, Nat.succ_mul]; omega
  have hBindHashes : bindOps.foldl (fun a op => a + foldedKVOpeningHashes op) 0 =
      (s.layers * 2 * m) * concreteFoldedKVOpenHashes s.keyValueWidth 1 numQueries := by
    have hEq' : (bindOps, tr3) = (List.range (s.layers * 2 * m)).foldl (fun p rIdx => let q := bindFn rIdx p.2; (p.1.push q.1, q.2)) (#[], tr2a) := by
      rw [← hBind]
      exact list_forIn_id_push_eq_foldl (List.range (s.layers * 2 * m)) #[] tr2a bindFn
    have hF := hBindFold (List.range (s.layers * 2 * m)) #[] tr2a
    rw [List.length_range, ← hEq'] at hF
    simpa using hF
  -- 4. Head MatMul opening
  have hHeadHash : weightOpeningHashes headProof.weightOpening =
      concreteWeightOpenHashes topDepth s.vocabulary numQueries := by
    rw [show headProof = _ from (congrArg Prod.fst hHD).symm]
    exact proveBatchMatMul_hashes_eq tr4 pw _ s.width s.vocabulary topDepth numQueries
      (matrixToE finalNormProof.out) _ hPW.topTree_siblings hPW.head_wf
  -- Combine all 4!
  rw [hEmbHashes, hLayerHashes, hBindHashes, hHeadHash]

end KVProve
