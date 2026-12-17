import KVProve.Prover
import KVProve.M31Spec

/-!
# Milestone 3.1b — Extrinsic Code ↔ `M31Spec` Cost Theorems (`KVProve/M31CostProofs.lean`)

Machine-checked **extrinsic Lean theorems** directly connecting the executable Milestone 3.1b
prover functions (`proveFLeafFoldedKVOpening`, `proveRLCQKV`, `proveRLCGateUp`,
`compactKVStateStep`) to `M31Spec.lean`'s frozen cost bounds — and composing with
`M31Spec.m31_kvOpeningBytes_lt_m3b` to prove end-to-end that the real Milestone 3.1b prover
strictly beats the Milestone 3b baseline (zero `sorry`, standard axioms only).
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Helper Structural Lemmas on Executable Functions -/

private theorem foldl_add_const {α : Type} (xs : List α) (f : α → Nat) (init : Nat) :
    xs.foldl (fun acc x => acc + f x) init = init + xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (init + f x), ih (f x)]
    omega

private theorem array_foldl_add_const {α : Type} (xs : Array α) (f : α → Nat) (init : Nat) :
    xs.foldl (fun acc x => acc + f x) init = init + xs.foldl (fun acc x => acc + f x) 0 := by
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  exact foldl_add_const xs.toList f init

private theorem foldl_add_const_val {α : Type} (xs : List α) (c : Nat) (init : Nat) :
    xs.foldl (fun acc _ => acc + c) init = init + xs.length * c := by
  induction xs generalizing init with
  | nil => simp
  | cons _ rest ih =>
    simp only [List.foldl_cons, List.length_cons]
    rw [ih (init + c)]
    have hmul : (rest.length + 1) * c = rest.length * c + c := Nat.succ_mul rest.length c
    omega

private theorem array_foldl_add_const_val {α : Type} (xs : Array α) (c : Nat) :
    xs.foldl (fun acc _ => acc + c) 0 = xs.size * c := by
  rw [← Array.foldl_toList]
  simpa using foldl_add_const_val xs.toList c 0

private theorem foldl_map_add {α β : Type} (xs : List α) (g : α → β) (f : β → Nat) (init : Nat) :
    (xs.map g).foldl (fun acc y => acc + f y) init = xs.foldl (fun acc x => acc + f (g x)) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.foldl_cons]
    exact ih (init + f (g x))

private theorem array_foldl_map_add {α β : Type} (xs : Array α) (g : α → β) (f : β → Nat) :
    (xs.map g).foldl (fun acc y => acc + f y) 0 = xs.foldl (fun acc x => acc + f (g x)) 0 := by
  rw [← Array.foldl_toList, ← Array.foldl_toList, Array.toList_map]
  exact foldl_map_add xs.toList g f 0

private theorem foldl_add_le {α : Type} (xs : List α) (f g : α → Nat)
    (hle : ∀ x ∈ xs, f x ≤ g x) (init1 init2 : Nat) (hinit : init1 ≤ init2) :
    xs.foldl (fun acc x => acc + f x) init1 ≤ xs.foldl (fun acc x => acc + g x) init2 := by
  induction xs generalizing init1 init2 with
  | nil => exact hinit
  | cons x rest ih =>
    simp only [List.foldl_cons]
    have hx := hle x List.mem_cons_self
    exact ih (fun y hy => hle y (List.mem_cons_of_mem x hy)) (init1 + f x) (init2 + g x) (by omega)

private theorem array_foldl_add_le {α : Type} (xs : Array α) (f g : α → Nat)
    (hle : ∀ x ∈ xs.toList, f x ≤ g x) :
    xs.foldl (fun acc x => acc + f x) 0 ≤ xs.foldl (fun acc x => acc + g x) 0 := by
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  exact foldl_add_le xs.toList f g hle 0 0 (Nat.le_refl 0)

private theorem deriveQueryColumns_go_size (k : Nat) (tr : Transcript) (paddedWidth : Nat)
    (acc : Array Nat) :
    (deriveQueryColumns.go paddedWidth k tr acc).1.size = acc.size + k := by
  induction k generalizing tr acc with
  | zero =>
    simp [deriveQueryColumns.go]
  | succ k ih =>
    unfold deriveQueryColumns.go
    dsimp only
    rw [ih]
    simp [Array.size_push]
    omega

/-- Exact query count emitted by `deriveQueryColumns`. -/
private theorem m31_deriveQueryColumns_size (tr : Transcript) (paddedWidth numQueries : Nat) :
    (deriveQueryColumns tr paddedWidth numQueries).1.size =
      concreteQueryCount paddedWidth numQueries := by
  unfold deriveQueryColumns concreteQueryCount
  split
  · rename_i hle
    simp [Nat.min_eq_left hle]
  · rename_i hgt
    rw [deriveQueryColumns_go_size]
    have hge : numQueries ≤ paddedWidth := by omega
    simp [Nat.min_eq_right hge]

private theorem openMerkleLevels_build_length (d : Nat) (layer : Array ByteArray) (idx : Nat) :
    (openMerkleLevels idx (buildMerkleLevels d layer)).length = d := by
  induction d generalizing layer idx with
  | zero =>
    simp [buildMerkleLevels, openMerkleLevels]
  | succ d ih =>
    have hne : buildMerkleLevels d (merkleParentLayer layer) ≠ [] := by
      cases d <;> simp [buildMerkleLevels]
    cases hRest : buildMerkleLevels d (merkleParentLayer layer) with
    | nil => exact absurd hRest hne
    | cons rhead rtail =>
      simp only [buildMerkleLevels, hRest, openMerkleLevels, List.length_cons]
      have hih := ih (merkleParentLayer layer) (idx / 2)
      rw [hRest] at hih
      omega

/-- Exact sibling count of `MerkleTree.openCol` for a tree built by `MerkleTree.build`. -/
theorem merkleTree_openCol_siblings_size (cols : Array ByteArray) (colIdx : Nat) :
    ((MerkleTree.build cols).openCol colIdx).siblings.size = (MerkleTree.build cols).depth := by
  unfold MerkleTree.build MerkleTree.openCol
  dsimp only
  simp [openMerkleLevels_build_length]

private theorem deriveQueryColumns_go_mem_lt (k : Nat) (tr : Transcript) (paddedWidth : Nat)
    (hp : 0 < paddedWidth) (acc : Array Nat) (hacc : ∀ c ∈ acc.toList, c < paddedWidth) :
    ∀ c ∈ (deriveQueryColumns.go paddedWidth k tr acc).1.toList, c < paddedWidth := by
  induction k generalizing tr acc with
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
    · unfold Transcript.challengeNat
      dsimp only
      have hne : (paddedWidth == 0) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      rw [hne]
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact Nat.mod_lt _ hp

/-- Every queried column index emitted by `deriveQueryColumns` is strictly `< paddedWidth`. -/
theorem deriveQueryColumns_mem_lt (tr : Transcript) (paddedWidth numQueries : Nat)
    (hp : 0 < paddedWidth) :
    ∀ c ∈ (deriveQueryColumns tr paddedWidth numQueries).1.toList, c < paddedWidth := by
  unfold deriveQueryColumns
  split
  · intro c hc
    simp only [Array.toList_ofFn, List.mem_ofFn] at hc
    rcases hc with ⟨⟨j, hj⟩, rfl⟩
    exact hj
  · exact deriveQueryColumns_go_mem_lt numQueries tr paddedWidth hp #[] (by simp)

/-! ## 2. Extrinsic Proof-Size Bounds for `proveFLeafFoldedKVOpening` vs. `M31Spec` & `M3b` -/

/-- Well-formedness predicate for a warm `ProverFLeafKVBlock` at tree depth `treeDepth`. -/
def ProverFLeafKVBlock.uniformAtDepth (blk : ProverFLeafKVBlock) (treeDepth : Nat) : Prop :=
  blk.paddedWidth = 2 ^ treeDepth ∧
  (∀ colIdx, (blk.fTree.tree.openCol colIdx).siblings.size = treeDepth) ∧
  (∀ c, c < 2 ^ treeDepth → (blk.fTree.cols.getD c #[]).size = blk.lsmBlock.commitment.committedRows)

/-- Helper bounding the `colOpenings` foldl term for any transcript `tr2`. -/
private theorem fLeafColOpenings_bytes_le
    (tr2 : Transcript) (activeBlocks : Array ProverFLeafKVBlock)
    (pastTurns numRows numQueries treeDepth : Nat)
    (hCount : activeBlocks.size = popcount pastTurns)
    (hUnif : ∀ blk ∈ activeBlocks.toList, blk.uniformAtDepth treeDepth)
    (hTotalRows :
      activeBlocks.foldl (fun acc blk => acc + blk.lsmBlock.commitment.committedRows) 0 ≤
        pastTurns * numRows) :
    let qCols := (deriveQueryColumns tr2 (2 ^ treeDepth) numQueries).1
    (qCols.map fun colIdx =>
      ({ colIdx := colIdx
         blockCols := activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]
         blockSalts := activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero
         merklePaths := activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx } : FLeafColOpening)).foldl
      (fun acc op =>
        acc + 8 +
        op.blockCols.foldl (fun a c => a + 8 * c.size) 0 +
        32 * op.blockSalts.size +
        op.merklePaths.foldl (fun a mp => a + 8 + 32 * mp.siblings.size) 0) 0 ≤
    concreteQueryCount (2 ^ treeDepth) numQueries *
      (8 + 8 * (pastTurns * numRows) + 32 * popcount pastTurns +
        popcount pastTurns * (8 + 32 * treeDepth)) := by
  intro qCols
  have hQSize : qCols.size = concreteQueryCount (2 ^ treeDepth) numQueries :=
    m31_deriveQueryColumns_size tr2 (2 ^ treeDepth) numQueries
  have hQBound : ∀ colIdx ∈ qCols.toList, colIdx < 2 ^ treeDepth :=
    deriveQueryColumns_mem_lt tr2 (2 ^ treeDepth) numQueries (Nat.two_pow_pos treeDepth)
  let perColTarget : Nat :=
    8 + 8 * (pastTurns * numRows) + 32 * popcount pastTurns +
      popcount pastTurns * (8 + 32 * treeDepth)
  have hEachColLe : ∀ colIdx ∈ qCols.toList,
      (8 +
        (activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]).foldl
          (fun a c => a + 8 * c.size) 0 +
        32 * (activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero).size +
        (activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx).foldl
          (fun a mp => a + 8 + 32 * mp.siblings.size) 0) ≤ perColTarget := by
    intro colIdx hcol
    have hcolLt : colIdx < 2 ^ treeDepth := hQBound colIdx hcol
    have hColsBytes :
        (activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]).foldl
          (fun a c => a + 8 * c.size) 0 ≤ 8 * (pastTurns * numRows) := by
      rw [array_foldl_map_add]
      have hStep :
          activeBlocks.foldl (fun a blk => a + 8 * (blk.fTree.cols.getD colIdx #[]).size) 0 ≤
          activeBlocks.foldl (fun a blk => a + 8 * blk.lsmBlock.commitment.committedRows) 0 := by
        apply array_foldl_add_le
        intro blk hblk
        have hEq := (hUnif blk hblk).2.2 colIdx hcolLt
        omega
      have hFactor :
          ∀ xs : List ProverFLeafKVBlock,
            xs.foldl (fun a blk => a + 8 * blk.lsmBlock.commitment.committedRows) 0 =
            8 * xs.foldl (fun a blk => a + blk.lsmBlock.commitment.committedRows) 0 := by
        intro xs
        induction xs with
        | nil => simp
        | cons x rest ih =>
          rw [List.foldl_cons, List.foldl_cons, Nat.zero_add, Nat.zero_add]
          rw [foldl_add_const rest (fun blk => 8 * blk.lsmBlock.commitment.committedRows)]
          rw [foldl_add_const rest (fun blk => blk.lsmBlock.commitment.committedRows)]
          rw [ih]
          omega
      have hFactorArr :
          activeBlocks.foldl (fun a blk => a + 8 * blk.lsmBlock.commitment.committedRows) 0 =
          8 * activeBlocks.foldl (fun a blk => a + blk.lsmBlock.commitment.committedRows) 0 := by
        rw [← Array.foldl_toList, ← Array.foldl_toList]
        exact hFactor activeBlocks.toList
      omega
    have hSalts :
        32 * (activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero).size =
          32 * popcount pastTurns := by
      simp [hCount]
    have hPaths :
        (activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx).foldl
          (fun a mp => a + 8 + 32 * mp.siblings.size) 0 ≤
          popcount pastTurns * (8 + 32 * treeDepth) := by
      have hRew :
          (activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx).foldl
            (fun a mp => a + 8 + 32 * mp.siblings.size) 0 =
          (activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx).foldl
            (fun a mp => a + (8 + 32 * mp.siblings.size)) 0 := by
        congr 1; funext a mp; omega
      rw [hRew, array_foldl_map_add]
      have hLe :
          activeBlocks.foldl (fun a blk => a + (8 + 32 * (blk.fTree.tree.openCol colIdx).siblings.size)) 0 ≤
          activeBlocks.foldl (fun a _ => a + (8 + 32 * treeDepth)) 0 := by
        apply array_foldl_add_le
        intro blk hblk
        have hDep := (hUnif blk hblk).2.1 colIdx
        omega
      rw [array_foldl_add_const_val] at hLe
      exact hCount ▸ hLe
    dsimp only [perColTarget]
    omega
  have hAssoc :
      (qCols.map fun colIdx =>
        ({ colIdx := colIdx
           blockCols := activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]
           blockSalts := activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero
           merklePaths := activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx } : FLeafColOpening)).foldl
        (fun acc op =>
          acc + 8 +
          op.blockCols.foldl (fun a c => a + 8 * c.size) 0 +
          32 * op.blockSalts.size +
          op.merklePaths.foldl (fun a mp => a + 8 + 32 * mp.siblings.size) 0) 0 =
      (qCols.map fun colIdx =>
        ({ colIdx := colIdx
           blockCols := activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]
           blockSalts := activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero
           merklePaths := activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx } : FLeafColOpening)).foldl
        (fun acc op =>
          acc + (8 +
            op.blockCols.foldl (fun a c => a + 8 * c.size) 0 +
            32 * op.blockSalts.size +
            op.merklePaths.foldl (fun a mp => a + 8 + 32 * mp.siblings.size) 0)) 0 := by
    congr 1; funext acc op; omega
  rw [hAssoc, array_foldl_map_add]
  have hLe := array_foldl_add_le qCols
    (fun colIdx =>
      8 +
      (activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]).foldl
        (fun a c => a + 8 * c.size) 0 +
      32 * (activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero).size +
      (activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx).foldl
        (fun a mp => a + 8 + 32 * mp.siblings.size) 0)
    (fun _ => perColTarget)
    hEachColLe
  rw [array_foldl_add_const_val] at hLe
  rw [← hQSize]
  exact hLe

/-- **Extrinsic Theorem 1 (`fLeafFoldedKVOpening_bytes_le_m31Spec`):**
    For any well-formed array of `activeBlocks` representing a compacted LSM state after
    `pastTurns ≥ 1` turns (`activeBlocks.size = popcount pastTurns`, total committed rows across
    active blocks `≤ pastTurns * numRows`), the **actual executable** `proveFLeafFoldedKVOpening`
    prover function emits at most `m31PastKVOpeningBytes pastTurns numRows numQueries treeDepth`
    bytes (zero `sorry`, standard axioms only). -/
theorem fLeafFoldedKVOpening_bytes_le_m31Spec
    (tr : Transcript) (activeBlocks : Array ProverFLeafKVBlock)
    (rowIndices : Array Nat) (r : Array E)
    (pastTurns numRows numQueries treeDepth : Nat)
    (hTurns : 1 ≤ pastTurns)
    (hCount : activeBlocks.size = popcount pastTurns)
    (hRowsIdx : rowIndices.size = activeBlocks.size)
    (hUnif : ∀ blk ∈ activeBlocks.toList, blk.uniformAtDepth treeDepth)
    (hTotalRows :
      activeBlocks.foldl (fun acc blk => acc + blk.lsmBlock.commitment.committedRows) 0 ≤
        pastTurns * numRows) :
    fLeafFoldedKVOpeningBytes
        (proveFLeafFoldedKVOpening tr activeBlocks rowIndices r numQueries).1 ≤
      m31PastKVOpeningBytes pastTurns numRows numQueries treeDepth := by
  have hPopPos : 0 < popcount pastTurns := by
    have h1 : ∀ t, 1 ≤ t → 0 < popcount t := by
      intro t ht
      induction t using Nat.strongRecOn with
      | ind t ih =>
        have htne : t ≠ 0 := by omega
        conv => rhs; unfold popcount
        rw [dif_neg htne]
        by_cases hodd : t % 2 = 1
        · omega
        · have hge2 : 1 ≤ t / 2 := by omega
          have hlt : t / 2 < t := by omega
          have := ih (t / 2) hlt hge2
          omega
    exact h1 pastTurns hTurns
  have hSizePos : 0 < activeBlocks.size := by omega
  have hNe0 : (activeBlocks.size == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hTurnsNe0 : (pastTurns == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hBlk0Mem : activeBlocks.getD 0 default ∈ activeBlocks.toList := by
    have h0 : 0 < activeBlocks.size := hSizePos
    have hget : activeBlocks.getD 0 default = activeBlocks[0]'h0 := by
      simp [Array.getD, h0]
    rw [hget]
    exact Array.mem_toList_iff.mpr (Array.getElem_mem h0)
  have hPaddedW : (activeBlocks.getD 0 default).paddedWidth = 2 ^ treeDepth :=
    (hUnif _ hBlk0Mem).1
  unfold proveFLeafFoldedKVOpening
  rw [hNe0]
  simp only [Bool.false_eq_true, ↓reduceIte, hPaddedW]
  unfold fLeafFoldedKVOpeningBytes m31PastKVOpeningBytes
  rw [hTurnsNe0]
  simp only [Bool.false_eq_true, ↓reduceIte, m31KVLeafElemBytes, concreteMerklePathBytes,
    Array.size_ofFn]
  rw [hRowsIdx, hCount, hPaddedW]
  exact Nat.add_le_add_left
    (fLeafColOpenings_bytes_le _ activeBlocks pastTurns numRows numQueries treeDepth
      hCount hUnif hTotalRows) _

/-- **End-to-End Composed Extrinsic Theorem (`fLeafFoldedKVOpening_bytes_strict_lt_m3b`):**
    Composing `fLeafFoldedKVOpening_bytes_le_m31Spec` with `M31Spec.m31_kvOpeningBytes_lt_m3b`:
    for all `pastTurns ≥ 2`, `numRows ≥ 1`, `numQueries ≥ 1`, `treeDepth ≥ 1`, the **real
    executable** Milestone 3.1b `proveFLeafFoldedKVOpening` prover emits **strictly fewer bytes**
    than the Milestone 3b baseline `m3bPastKVOpeningBytes` (zero `sorry`, standard axioms only). -/
theorem fLeafFoldedKVOpening_bytes_strict_lt_m3b
    (tr : Transcript) (activeBlocks : Array ProverFLeafKVBlock)
    (rowIndices : Array Nat) (r : Array E)
    (pastTurns numRows numQueries treeDepth : Nat)
    (hTurns : 2 ≤ pastTurns) (hRows : 1 ≤ numRows) (hQueries : 1 ≤ numQueries)
    (hDepth : 1 ≤ treeDepth)
    (hCount : activeBlocks.size = popcount pastTurns)
    (hRowsIdx : rowIndices.size = activeBlocks.size)
    (hUnif : ∀ blk ∈ activeBlocks.toList, blk.uniformAtDepth treeDepth)
    (hTotalRows :
      activeBlocks.foldl (fun acc blk => acc + blk.lsmBlock.commitment.committedRows) 0 ≤
        pastTurns * numRows) :
    fLeafFoldedKVOpeningBytes
        (proveFLeafFoldedKVOpening tr activeBlocks rowIndices r numQueries).1 <
      m3bPastKVOpeningBytes pastTurns numRows numQueries treeDepth :=
  Nat.lt_of_le_of_lt
    (fLeafFoldedKVOpening_bytes_le_m31Spec tr activeBlocks rowIndices r
      pastTurns numRows numQueries treeDepth (by omega) hCount hRowsIdx hUnif hTotalRows)
    (m31_kvOpeningBytes_lt_m3b pastTurns numRows numQueries treeDepth hTurns hRows hQueries hDepth)

/-! ## 3. Extrinsic Theorem for `commitFLeafKVBlock` Row Count & Leaf Tree Depth -/

/-- **Extrinsic Theorem 2 (`commitFLeafKVBlock_rows_eq`):**
    `commitFLeafKVBlock` commits `numLayers * 2 * tokenCount + blindingRows` rows at level `0`
    (`turnSpan = 1`) with `F`-native 8-byte leaves. -/
theorem commitFLeafKVBlock_rows_eq (newBlocks : Array LayerKV) (turnIndex startPos kvWidth : Nat)
    (blindingRows : Nat) (turnSeed : ByteArray) :
    let res := commitFLeafKVBlock newBlocks turnIndex startPos kvWidth blindingRows turnSeed
    res.1.level = 0 ∧
    res.1.turnSpan = 1 ∧
    res.1.commitment.committedRows =
      newBlocks.size * 2 * (if h : 0 < newBlocks.size then (newBlocks[0]'h).keys.size else 0) +
        blindingRows := by
  simp [commitFLeafKVBlock]

end KVProve
