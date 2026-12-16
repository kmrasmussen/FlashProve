import KVProve.Incremental

/-!
# Bit-for-Bit Equivalence of Incremental KV-Cache Execution and `IntegerModel.Model`

Proves, with zero `sorry` and zero Mathlib:
1. `attendHeadKV_eq` (Lemma 1): causal head attention with `LayerKV` equals full-prefix `attendHead`.
2. `attentionChunk_eq` (Lemma 2): `attentionChunk` produces the exact suffix of `attention`.
3. `layerChunk_eq` & `firstLayersChunk_eq` (Lemma 3): layer-by-layer and multi-layer suffix equality.
4. `chunkConditionsHold_eq` (Lemma 4): `kv.pastOk && chunkOk = allConditionsHold` on the combined prompt.
5. `runChunk_eq_model` (Theorem 1): single-turn equivalence against `IntegerTransformer.model` +
   preservation of `KVCache.matchesTrace`.
6. `runTurns_eq_model` (Theorem 2): multi-turn induction over arbitrary sequences of non-empty chunks.
-/

namespace KVProve

open IntegerTransformer

/-! ## Section 1: Array, `entry`, `tabulate`, `sumOver`, `maxUpTo`, and `List.range` Helpers -/

theorem congr2 {α β γ : Type} (f : α → β → γ) {a₁ a₂ : α} {b₁ b₂ : β}
    (ha : a₁ = a₂) (hb : b₁ = b₂) : f a₁ b₁ = f a₂ b₂ := by
  subst ha; subst hb; rfl

theorem Array.entry_eq_getElem {α : Type} [Inhabited α] (v : Array α) (k : Nat)
    (hk : k < v.size) : v.entry k = v[k] := by
  simp [Array.entry, Array.getD, hk]

theorem Array.entry_append_left {α : Type} [Inhabited α] (a b : Array α) (j : Nat)
    (hj : j < a.size) : (a ++ b).entry j = a.entry j := by
  have hj' : j < (a ++ b).size := by simp; omega
  rw [Array.entry_eq_getElem _ _ hj', Array.entry_eq_getElem _ _ hj]
  exact Array.getElem_append_left hj

theorem Array.entry_append_right {α : Type} [Inhabited α] (a b : Array α) (j : Nat)
    (hj : a.size ≤ j) : (a ++ b).entry j = b.entry (j - a.size) := by
  unfold Array.entry Array.getD
  by_cases h : j < (a ++ b).size
  · have hb : j - a.size < b.size := by simp at h; omega
    simp only [h, hb, ↓reduceDIte]
    exact Array.getElem_append_right hj
  · have hb : ¬ (j - a.size < b.size) := by simp at h; omega
    simp only [h, hb, ↓reduceDIte]

theorem Array.entry_append_add {α : Type} [Inhabited α] (a b : Array α) (u : Nat) :
    (a ++ b).entry (a.size + u) = b.entry u := by
  rw [Array.entry_append_right a b (a.size + u) (Nat.le_add_right a.size u)]
  simp

theorem Array.entry_append_add' {α : Type} [Inhabited α] (a b : Array α) (n u : Nat)
    (hn : a.size = n) : (a ++ b).entry (n + u) = b.entry u := by
  subst hn
  exact Array.entry_append_add a b u

theorem Array.entry_push_lt {α : Type} [Inhabited α] (a : Array α) (x : α) (j : Nat)
    (hj : j < a.size) : (a.push x).entry j = a.entry j := by
  have hj' : j < (a.push x).size := by simp; omega
  rw [Array.entry_eq_getElem _ _ hj', Array.entry_eq_getElem _ _ hj]
  exact Array.getElem_push_lt hj

theorem Array.entry_push_eq {α : Type} [Inhabited α] (a : Array α) (x : α) :
    (a.push x).entry a.size = x := by
  have h : a.size < (a.push x).size := by simp
  rw [Array.entry_eq_getElem _ _ h]
  exact Array.getElem_push_eq

theorem Array.entry_push_eq' {α : Type} [Inhabited α] (a : Array α) (x : α) (j : Nat)
    (hj : a.size = j) : (a.push x).entry j = x := by
  subst hj
  exact Array.entry_push_eq a x

theorem Array.entry_map {α β : Type} [Inhabited α] [Inhabited β] (a : Array α) (f : α → β)
    (j : Nat) (hj : j < a.size) : (a.map f).entry j = f (a.entry j) := by
  have hj' : j < (a.map f).size := by simp [hj]
  rw [Array.entry_eq_getElem _ _ hj', Array.entry_eq_getElem _ _ hj]
  simp

theorem tabulate_size {α : Type} (n : Nat) (f : Nat → α) : (tabulate n f).size = n := by
  simp [tabulate]

theorem tabulate_entry {α : Type} [Inhabited α] (n : Nat) (f : Nat → α) (k : Nat)
    (hk : k < n) : (tabulate n f).entry k = f k := by
  have hk' : k < (tabulate n f).size := by simp [tabulate, hk]
  rw [Array.entry_eq_getElem _ _ hk']
  simp [tabulate]

theorem tabulate_congr {α : Type} (n : Nat) (f g : Nat → α)
    (h : ∀ i, i < n → f i = g i) : tabulate n f = tabulate n g := by
  apply Array.ext
  · simp [tabulate]
  · intro i hi1 hi2
    simp only [tabulate, Array.getElem_ofFn]
    exact h i (by simp [tabulate] at hi1; exact hi1)

theorem tabulate_add {α : Type} (n m : Nat) (f : Nat → α) :
    tabulate (n + m) f = tabulate n f ++ tabulate m (fun u => f (n + u)) := by
  apply Array.ext
  · simp [tabulate]
  · intro i hi1 hi2
    simp only [tabulate, Array.getElem_ofFn]
    by_cases h : i < n
    · rw [Array.getElem_append_left (by simp [h])]
      simp
    · rw [Array.getElem_append_right (by simp; omega)]
      simp only [Array.size_ofFn, Array.getElem_ofFn]
      congr 1
      omega

theorem sumOver_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) :
    sumOver n f = sumOver n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumOver]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem maxUpTo_congr (f g : Nat → Int) (i : Nat) (h : ∀ j, j ≤ i → f j = g j) :
    maxUpTo f i = maxUpTo g i := by
  induction i with
  | zero => exact h 0 (Nat.le_refl 0)
  | succ k ih =>
    simp only [maxUpTo]
    rw [ih (fun j hj => h j (Nat.le_succ_of_le hj)), h (k + 1) (Nat.le_refl (k + 1))]

theorem List.all_congr_mem {α : Type} (l : List α) (p q : α → Bool)
    (h : ∀ x, x ∈ l → p x = q x) : l.all p = l.all q := by
  induction l with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.all_cons]
    rw [h a (List.mem_cons_self), ih (fun x hx => h x (List.mem_cons_of_mem a hx))]

theorem List.range_add_eq (n m : Nat) :
    List.range (n + m) = List.range n ++ (List.range m).map (fun u => n + u) := by
  induction m with
  | zero => simp
  | succ k ih =>
    rw [← Nat.add_assoc, List.range_succ, ih, List.range_succ, List.map_append,
      List.map_singleton, List.append_assoc]

theorem List.all_range_add (n m : Nat) (p : Nat → Bool) :
    (List.range (n + m)).all p =
      ((List.range n).all p && (List.range m).all (fun u => p (n + u))) := by
  rw [List.range_add_eq, List.all_append, List.all_map]
  rfl

theorem Array.all_append_eq {α : Type} (a b : Array α) (p : α → Bool) :
    (a ++ b).all p = (a.all p && b.all p) := by
  simp

/-! ## Section 2: Size Helpers for `IntegerModel.Model` -/

theorem attention_norm_size (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).norm.size = x.size := by
  simp [attention]

theorem attention_projected_size (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).projected.size = x.size := by
  simp [attention, tabulate_size]

theorem attention_out_size (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).out.size = x.size := by
  simp [attention, tabulate_size]

theorem layer_feedForward_size (s : Settings) (tables : Tables) (weights : Weights)
    (l : Nat) (x : Matrix) :
    (layer s tables weights l x).feedForward.size = x.size := by
  simp [layer, attention_out_size]

theorem layer_out_size (s : Settings) (tables : Tables) (weights : Weights)
    (l : Nat) (x : Matrix) :
    (layer s tables weights l x).out.size = x.size := by
  simp [layer, attention_out_size]

theorem firstLayers_size (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) (n : Nat) :
    (firstLayers s tables weights embedded n).size = n := by
  induction n with
  | zero => rfl
  | succ k ih => simp [firstLayers, ih]

theorem firstLayers_entry_lt (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) (n j : Nat) (hj : j < n) :
    (firstLayers s tables weights embedded (n + 1)).entry j =
      (firstLayers s tables weights embedded n).entry j := by
  simp only [firstLayers]
  rw [Array.entry_push_lt]
  rw [firstLayers_size]
  exact hj

theorem firstLayers_entry_eq (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) (n₁ n₂ j : Nat) (h1 : j < n₁) (h2 : j < n₂) :
    (firstLayers s tables weights embedded n₁).entry j =
      (firstLayers s tables weights embedded n₂).entry j := by
  suffices ∀ n, j < n →
      (firstLayers s tables weights embedded n).entry j =
        (firstLayers s tables weights embedded (j + 1)).entry j by
    rw [this n₁ h1, this n₂ h2]
  intro n hn
  induction n with
  | zero => omega
  | succ k ih =>
    by_cases hjk : j = k
    · subst hjk; rfl
    · have hlt : j < k := by omega
      rw [firstLayers_entry_lt s tables weights embedded k j hlt, ih hlt]

theorem streamAbove_push (embedded : Matrix) (below : Array Layer) (lyr : Layer) :
    streamAbove embedded (below.push lyr) = lyr.out := by
  simp [streamAbove, Array.back?_push]

theorem streamAbove_firstLayers_size (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) (n : Nat) :
    (streamAbove embedded (firstLayers s tables weights embedded n)).size = embedded.size := by
  induction n with
  | zero => simp [firstLayers, streamAbove]
  | succ k ih =>
    simp only [firstLayers, streamAbove_push, layer_out_size, ih]

theorem firstLayers_entry_sizes (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) (n l : Nat) (hl : l < n) :
    ((firstLayers s tables weights embedded n).entry l).attention.norm.size = embedded.size ∧
    ((firstLayers s tables weights embedded n).entry l).attention.projected.size = embedded.size ∧
    ((firstLayers s tables weights embedded n).entry l).feedForward.size = embedded.size ∧
    ((firstLayers s tables weights embedded n).entry l).out.size = embedded.size := by
  rw [firstLayers_entry_eq s tables weights embedded n (l + 1) l hl (Nat.lt_succ_self l)]
  simp only [firstLayers]
  have hsz : (firstLayers s tables weights embedded l).size = l :=
    firstLayers_size s tables weights embedded l
  have hEntry :
      ((firstLayers s tables weights embedded l).push
        (layer s tables weights l
          (streamAbove embedded (firstLayers s tables weights embedded l)))).entry l =
      layer s tables weights l (streamAbove embedded (firstLayers s tables weights embedded l)) :=
    Array.entry_push_eq' _ _ l hsz
  rw [hEntry]
  have hStream : (streamAbove embedded (firstLayers s tables weights embedded l)).size =
      embedded.size := streamAbove_firstLayers_size s tables weights embedded l
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [layer, attention_norm_size, hStream]
  · simp [layer, attention_projected_size, hStream]
  · simp [layer, attention_out_size, hStream]
  · simp [layer, attention_out_size, hStream]

/-! ## Section 3: Lemma 1 — `attendHeadKV_eq` -/

/-- Causal attention on a past position `i < pastProj.size` is unaffected by appending `newProj`. -/
theorem attendHead_append_left (s : Settings) (p : LayerSettings) (tables : Tables)
    (pastProj newProj : Array Projections) (i h : Nat) (hi : i < pastProj.size) :
    attendHead s p tables (pastProj ++ newProj) i h = attendHead s p tables pastProj i h := by
  unfold attendHead
  dsimp only
  have hScores :
      (tabulate (i + 1) fun j =>
        sumOver s.headDim fun c =>
          ((pastProj ++ newProj).entry i).query.entry (h * s.headDim + c) *
          ((pastProj ++ newProj).entry j).key.entry
            (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) =
      (tabulate (i + 1) fun j =>
        sumOver s.headDim fun c =>
          (pastProj.entry i).query.entry (h * s.headDim + c) *
          (pastProj.entry j).key.entry
            (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) := by
    apply tabulate_congr
    intro j hj
    have hj' : j < pastProj.size := by omega
    rw [Array.entry_append_left pastProj newProj i hi,
        Array.entry_append_left pastProj newProj j hj']
  have hMix :
      ∀ (exps : IntegerVector),
        (tabulate s.headDim fun c =>
          sumOver (i + 1) fun j =>
            exps.entry j *
              ((pastProj ++ newProj).entry j).value.entry
                (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) =
        (tabulate s.headDim fun c =>
          sumOver (i + 1) fun j =>
            exps.entry j *
              (pastProj.entry j).value.entry
                (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) := by
    intro exps
    apply tabulate_congr
    intro c _
    apply sumOver_congr
    intro j hj
    have hj' : j < pastProj.size := by omega
    rw [Array.entry_append_left pastProj newProj j hj']
  simp only [hScores, hMix]

/-- **Lemma 1 (`attendHeadKV_eq`):** Incremental causal attention at `pastLen + u` reading past
    keys/values from `pastKV` is bit-for-bit identical to `attendHead` on `pastProj ++ newProj`. -/
theorem attendHeadKV_eq (s : Settings) (p : LayerSettings) (tables : Tables)
    (pastKV : LayerKV) (pastProj newProj : Array Projections) (u h : Nat)
    (hKeys : pastKV.keys = pastProj.map (·.key))
    (hVals : pastKV.values = pastProj.map (·.value)) :
    attendHeadKV s p tables pastKV newProj pastProj.size u h =
      attendHead s p tables (pastProj ++ newProj) (pastProj.size + u) h := by
  unfold attendHeadKV attendHead
  dsimp only
  have hKeyAt : ∀ j,
      (if j < pastProj.size then pastKV.keys.entry j
       else (newProj.entry (j - pastProj.size)).key) =
      ((pastProj ++ newProj).entry j).key := by
    intro j
    by_cases hj : j < pastProj.size
    · simp only [hj, ↓reduceIte, hKeys]
      rw [Array.entry_map pastProj (·.key) j hj, Array.entry_append_left pastProj newProj j hj]
    · simp only [hj, ↓reduceIte]
      rw [Array.entry_append_right pastProj newProj j (Nat.le_of_not_lt hj)]
  have hValAt : ∀ j,
      (if j < pastProj.size then pastKV.values.entry j
       else (newProj.entry (j - pastProj.size)).value) =
      ((pastProj ++ newProj).entry j).value := by
    intro j
    by_cases hj : j < pastProj.size
    · simp only [hj, ↓reduceIte, hVals]
      rw [Array.entry_map pastProj (·.value) j hj, Array.entry_append_left pastProj newProj j hj]
    · simp only [hj, ↓reduceIte]
      rw [Array.entry_append_right pastProj newProj j (Nat.le_of_not_lt hj)]
  have hQuery : (newProj.entry u).query = ((pastProj ++ newProj).entry (pastProj.size + u)).query := by
    rw [Array.entry_append_add]
  have hScores :
      (tabulate (pastProj.size + u + 1) fun j =>
        sumOver s.headDim fun c =>
          (newProj.entry u).query.entry (h * s.headDim + c) *
          (if j < pastProj.size then pastKV.keys.entry j
           else (newProj.entry (j - pastProj.size)).key).entry
            (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) =
      (tabulate (pastProj.size + u + 1) fun j =>
        sumOver s.headDim fun c =>
          ((pastProj ++ newProj).entry (pastProj.size + u)).query.entry (h * s.headDim + c) *
          ((pastProj ++ newProj).entry j).key.entry
            (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) := by
    apply tabulate_congr
    intro j _
    apply sumOver_congr
    intro c _
    rw [hQuery, hKeyAt j]
  have hMix :
      ∀ (exps : IntegerVector),
        (tabulate s.headDim fun c =>
          sumOver (pastProj.size + u + 1) fun j =>
            exps.entry j *
              (if j < pastProj.size then pastKV.values.entry j
               else (newProj.entry (j - pastProj.size)).value).entry
                (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) =
        (tabulate s.headDim fun c =>
          sumOver (pastProj.size + u + 1) fun j =>
            exps.entry j *
              ((pastProj ++ newProj).entry j).value.entry
                (h / (s.queryHeads / s.keyValueHeads) * s.headDim + c)) := by
    intro exps
    apply tabulate_congr
    intro c _
    apply sumOver_congr
    intro j _
    rw [hValAt j]
  simp only [hScores, hMix]

/-! ## Section 4: Lemma 2 — `attentionChunk_eq` -/

/-- Structural decomposition stating that every field of `attFull` is the concatenation of
    `attPast` and `attNew`. -/
structure AttentionSplits (attPast attNew attFull : Attention) : Prop where
  norm_eq : attFull.norm = attPast.norm ++ attNew.norm
  projected_eq : attFull.projected = attPast.projected ++ attNew.projected
  heads_eq : attFull.heads = attPast.heads ++ attNew.heads
  mixed_eq : attFull.mixed = attPast.mixed ++ attNew.mixed
  addition_eq : attFull.addition = attPast.addition ++ attNew.addition
  out_eq : attFull.out = attPast.out ++ attNew.out

theorem attention_projected_def (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).projected =
      tabulate x.size fun t =>
        projections s p tables w t ((attention s p tables w x).norm.entry t).out := rfl

theorem attention_heads_def (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).heads =
      tabulate x.size fun i =>
        tabulate s.queryHeads fun h => attendHead s p tables (attention s p tables w x).projected i h := rfl

theorem attention_mixed_def (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).mixed =
      tabulate x.size fun i =>
        tabulate s.queryWidth fun j =>
          (((attention s p tables w x).heads.entry i).entry (j / s.headDim)).out.entry (j % s.headDim) := rfl

theorem attention_addition_def (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).addition =
      (attention s p tables w x).mixed.map fun o =>
        (product o w.output s.width).map fun e => roundShift e p.outputShift := rfl

theorem attention_out_def (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).out =
      tabulate x.size fun t =>
        addVectors (x.entry t) ((attention s p tables w x).addition.entry t) := rfl

/-- **Lemma 2 (`attentionChunk_eq`):** `attentionChunk` on `xNew` with `pastKV` produces the exact
    suffix of `attention` on `xPast ++ xNew`, and its returned `LayerKV` block matches the suffix's
    clamped keys and values. -/
theorem attentionChunk_eq (s : Settings) (p : LayerSettings) (tables : Tables) (w : LayerWeights)
    (pastKV : LayerKV) (xPast xNew : Matrix)
    (hKeys : pastKV.keys = (attention s p tables w xPast).projected.map (·.key))
    (hVals : pastKV.values = (attention s p tables w xPast).projected.map (·.value)) :
    let attPast := attention s p tables w xPast
    let attFull := attention s p tables w (xPast ++ xNew)
    let res := attentionChunk s p tables w pastKV xPast.size xNew
    AttentionSplits attPast res.1 attFull ∧
    res.2.keys = res.1.projected.map (·.key) ∧
    res.2.values = res.1.projected.map (·.value) ∧
    (LayerKV.append pastKV res.2).keys = attFull.projected.map (·.key) ∧
    (LayerKV.append pastKV res.2).values = attFull.projected.map (·.value) := by
  dsimp only
  let attPast := attention s p tables w xPast
  let attFull := attention s p tables w (xPast ++ xNew)
  let res := attentionChunk s p tables w pastKV xPast.size xNew
  have hNorm : attFull.norm = attPast.norm ++ res.1.norm := by
    show ((xPast ++ xNew).map _) = (xPast.map _) ++ (xNew.map _)
    exact Array.map_append
  have hProj : attFull.projected = attPast.projected ++ res.1.projected := by
    have hFullP : attFull.projected =
        tabulate (xPast.size + xNew.size) fun t =>
          projections s p tables w t (attFull.norm.entry t).out := by
      rw [attention_projected_def, Array.size_append]
    have hPastP : attPast.projected =
        tabulate xPast.size fun t =>
          projections s p tables w t (attPast.norm.entry t).out :=
      attention_projected_def s p tables w xPast
    have hNewP : res.1.projected =
        tabulate xNew.size fun u =>
          projections s p tables w (xPast.size + u) (res.1.norm.entry u).out := rfl
    have hNormPastSz : attPast.norm.size = xPast.size :=
      attention_norm_size s p tables w xPast
    rw [hFullP, hPastP, hNewP, tabulate_add, hNorm]
    refine congr2 (· ++ ·) ?_ ?_
    · apply tabulate_congr
      intro t ht
      rw [Array.entry_append_left attPast.norm res.1.norm t (by rw [hNormPastSz]; exact ht)]
    · apply tabulate_congr
      intro u _
      rw [Array.entry_append_add' attPast.norm res.1.norm xPast.size u hNormPastSz]
  have hProjPastSize : attPast.projected.size = xPast.size :=
    attention_projected_size s p tables w xPast
  have hHeads : attFull.heads = attPast.heads ++ res.1.heads := by
    have hFullH : attFull.heads =
        tabulate (xPast.size + xNew.size) fun i =>
          tabulate s.queryHeads fun h => attendHead s p tables attFull.projected i h := by
      rw [attention_heads_def, Array.size_append]
    have hPastH : attPast.heads =
        tabulate xPast.size fun i =>
          tabulate s.queryHeads fun h => attendHead s p tables attPast.projected i h :=
      attention_heads_def s p tables w xPast
    have hNewH : res.1.heads =
        tabulate xNew.size fun u =>
          tabulate s.queryHeads fun h =>
            attendHeadKV s p tables pastKV res.1.projected xPast.size u h := rfl
    rw [hFullH, hPastH, hNewH, tabulate_add, hProj]
    refine congr2 (· ++ ·) ?_ ?_
    · apply tabulate_congr
      intro i hi
      apply tabulate_congr
      intro h _
      exact attendHead_append_left s p tables attPast.projected res.1.projected i h
        (by rw [hProjPastSize]; exact hi)
    · apply tabulate_congr
      intro u _
      apply tabulate_congr
      intro h _
      rw [← hProjPastSize]
      exact (attendHeadKV_eq s p tables pastKV attPast.projected res.1.projected u h
        hKeys hVals).symm
  have hHeadsPastSize : attPast.heads.size = xPast.size := by
    rw [attention_heads_def, tabulate_size]
  have hMixed : attFull.mixed = attPast.mixed ++ res.1.mixed := by
    have hFullM : attFull.mixed =
        tabulate (xPast.size + xNew.size) fun i =>
          tabulate s.queryWidth fun j =>
            ((attFull.heads.entry i).entry (j / s.headDim)).out.entry (j % s.headDim) := by
      rw [attention_mixed_def, Array.size_append]
    have hPastM : attPast.mixed =
        tabulate xPast.size fun i =>
          tabulate s.queryWidth fun j =>
            ((attPast.heads.entry i).entry (j / s.headDim)).out.entry (j % s.headDim) :=
      attention_mixed_def s p tables w xPast
    have hNewM : res.1.mixed =
        tabulate xNew.size fun u =>
          tabulate s.queryWidth fun j =>
            ((res.1.heads.entry u).entry (j / s.headDim)).out.entry (j % s.headDim) := rfl
    rw [hFullM, hPastM, hNewM, tabulate_add, hHeads]
    refine congr2 (· ++ ·) ?_ ?_
    · apply tabulate_congr
      intro i hi
      rw [Array.entry_append_left attPast.heads res.1.heads i (by rw [hHeadsPastSize]; exact hi)]
    · apply tabulate_congr
      intro u _
      rw [Array.entry_append_add' attPast.heads res.1.heads xPast.size u hHeadsPastSize]
  have hAddition : attFull.addition = attPast.addition ++ res.1.addition := by
    rw [attention_addition_def, attention_addition_def]
    show (attFull.mixed.map _) = (attPast.mixed.map _) ++ (res.1.mixed.map _)
    rw [hMixed, Array.map_append]
  have hAddPastSize : attPast.addition.size = xPast.size := by
    rw [attention_addition_def, Array.size_map, attention_mixed_def, tabulate_size]
  have hOut : attFull.out = attPast.out ++ res.1.out := by
    have hFullO : attFull.out =
        tabulate (xPast.size + xNew.size) fun t =>
          addVectors ((xPast ++ xNew).entry t) (attFull.addition.entry t) := by
      rw [attention_out_def, Array.size_append]
    have hPastO : attPast.out =
        tabulate xPast.size fun t =>
          addVectors (xPast.entry t) (attPast.addition.entry t) :=
      attention_out_def s p tables w xPast
    have hNewO : res.1.out =
        tabulate xNew.size fun u =>
          addVectors (xNew.entry u) (res.1.addition.entry u) := rfl
    rw [hFullO, hPastO, hNewO, tabulate_add, hAddition]
    refine congr2 (· ++ ·) ?_ ?_
    · apply tabulate_congr
      intro t ht
      rw [Array.entry_append_left xPast xNew t ht,
          Array.entry_append_left attPast.addition res.1.addition t (by rw [hAddPastSize]; exact ht)]
    · apply tabulate_congr
      intro u _
      rw [Array.entry_append_add xPast xNew u,
          Array.entry_append_add' attPast.addition res.1.addition xPast.size u hAddPastSize]
  have hBlkKeys : res.2.keys = res.1.projected.map (·.key) := rfl
  have hBlkVals : res.2.values = res.1.projected.map (·.value) := rfl
  refine ⟨⟨hNorm, hProj, hHeads, hMixed, hAddition, hOut⟩, hBlkKeys, hBlkVals, ?_, ?_⟩
  · show pastKV.keys ++ res.2.keys = attFull.projected.map (·.key)
    rw [hKeys, hBlkKeys, hProj, Array.map_append]
  · show pastKV.values ++ res.2.values = attFull.projected.map (·.value)
    rw [hVals, hBlkVals, hProj, Array.map_append]

/-! ## Section 5: Lemma 3 — `layerChunk_eq` & `firstLayersChunk_eq` -/

/-- Structural decomposition stating that every field of `lyrFull` is the concatenation of
    `lyrPast` and `lyrNew`. -/
structure LayerSplits (lyrPast lyrNew lyrFull : Layer) : Prop where
  input_eq : lyrFull.input = lyrPast.input ++ lyrNew.input
  attention_splits : AttentionSplits lyrPast.attention lyrNew.attention lyrFull.attention
  feedForward_eq : lyrFull.feedForward = lyrPast.feedForward ++ lyrNew.feedForward
  out_eq : lyrFull.out = lyrPast.out ++ lyrNew.out

/-- **Lemma 3a (`layerChunk_eq`):** Single-layer incremental execution produces the exact suffix
    of `layer` on `xPast ++ xNew` (covering both dense and MoE layers). -/
theorem layerChunk_eq (s : Settings) (tables : Tables) (weights : Weights)
    (pastKV : LayerKV) (l : Nat) (xPast xNew : Matrix)
    (hKeys : pastKV.keys = (layer s tables weights l xPast).attention.projected.map (·.key))
    (hVals : pastKV.values = (layer s tables weights l xPast).attention.projected.map (·.value)) :
    let lyrPast := layer s tables weights l xPast
    let lyrFull := layer s tables weights l (xPast ++ xNew)
    let res := layerChunk s tables weights pastKV xPast.size l xNew
    LayerSplits lyrPast res.1 lyrFull ∧
    res.2.keys = res.1.attention.projected.map (·.key) ∧
    res.2.values = res.1.attention.projected.map (·.value) ∧
    (LayerKV.append pastKV res.2).keys = lyrFull.attention.projected.map (·.key) ∧
    (LayerKV.append pastKV res.2).values = lyrFull.attention.projected.map (·.value) := by
  dsimp only
  have hAtt := attentionChunk_eq s (s.perLayer.entry l) tables (weights.perLayer.entry l)
    pastKV xPast xNew hKeys hVals
  rcases hAtt with ⟨hSplits, hBlkK, hBlkV, hAppK, hAppV⟩
  have hFeed :
      (layer s tables weights l (xPast ++ xNew)).feedForward =
        (layer s tables weights l xPast).feedForward ++
          (layerChunk s tables weights pastKV xPast.size l xNew).1.feedForward := by
    simp only [layer, layerChunk]
    rw [hSplits.out_eq, Array.map_append]
  have hOut :
      (layer s tables weights l (xPast ++ xNew)).out =
        (layer s tables weights l xPast).out ++
          (layerChunk s tables weights pastKV xPast.size l xNew).1.out := by
    have hFullOut : (layer s tables weights l (xPast ++ xNew)).out =
        (layer s tables weights l (xPast ++ xNew)).feedForward.map (·.out) := rfl
    have hPastOut : (layer s tables weights l xPast).out =
        (layer s tables weights l xPast).feedForward.map (·.out) := rfl
    have hNewOut : (layerChunk s tables weights pastKV xPast.size l xNew).1.out =
        (layerChunk s tables weights pastKV xPast.size l xNew).1.feedForward.map (·.out) := rfl
    rw [hFullOut, hPastOut, hNewOut, hFeed, Array.map_append]
  refine ⟨⟨rfl, hSplits, hFeed, hOut⟩, hBlkK, hBlkV, hAppK, hAppV⟩

/-- **Lemma 3b (`firstLayersChunk_eq`):** By induction on `n ≤ s.layers`, `firstLayersChunk`
    produces the exact suffix of `firstLayers` on `embPast ++ embNew` and the appended KV blocks
    match the full-prefix clamped keys and values at every layer `l < n`. -/
theorem firstLayersChunk_eq (s : Settings) (tables : Tables) (weights : Weights)
    (past : Array Nat) (kv : KVCache) (embNew : Matrix) (n : Nat)
    (hn : n ≤ s.layers)
    (hMatch : KVCache.matchesTrace s (trace s tables weights past) kv) :
    let embPast := past.map fun token => weights.embedding.entry token
    let pastLayers := firstLayers s tables weights embPast n
    let fullLayers := firstLayers s tables weights (embPast ++ embNew) n
    let res := firstLayersChunk s tables weights kv embNew n
    res.1.size = n ∧
    res.2.size = n ∧
    streamAbove (embPast ++ embNew) fullLayers =
      streamAbove embPast pastLayers ++ streamAbove embNew res.1 ∧
    (∀ l, l < n →
      LayerSplits (pastLayers.entry l) (res.1.entry l) (fullLayers.entry l) ∧
      (LayerKV.append (kv.layers.entry l) (res.2.entry l)).keys =
        (fullLayers.entry l).attention.projected.map (·.key) ∧
      (LayerKV.append (kv.layers.entry l) (res.2.entry l)).values =
        (fullLayers.entry l).attention.projected.map (·.value)) := by
  rcases hMatch with ⟨hLen, hLayersSz, hKVLayer, _⟩
  have hEmbPastSize : (past.map fun token => weights.embedding.entry token).size = kv.len := by
    simpa [trace] using hLen.symm
  induction n with
  | zero =>
    refine ⟨rfl, rfl, ?_, fun l hl => by omega⟩
    simp [firstLayers, firstLayersChunk, streamAbove]
  | succ k ih =>
    have hk : k ≤ s.layers := Nat.le_of_succ_le hn
    have hkLt : k < s.layers := hn
    rcases ih hk with ⟨hSz1, hSz2, hStream, hPrev⟩
    dsimp only at hSz1 hSz2 hStream hPrev ⊢
    let embPast := past.map fun token => weights.embedding.entry token
    let pastBelow := firstLayers s tables weights embPast k
    let fullBelow := firstLayers s tables weights (embPast ++ embNew) k
    let resBelow := firstLayersChunk s tables weights kv embNew k
    let xPast := streamAbove embPast pastBelow
    let xNew := streamAbove embNew resBelow.1
    have hxPastSize : xPast.size = kv.len := by
      rw [streamAbove_firstLayers_size, hEmbPastSize]
    have hPastLyrEq :
        (trace s tables weights past).layer.entry k =
          layer s tables weights k xPast := by
      simp only [trace]
      rw [firstLayers_entry_eq s tables weights embPast s.layers (k + 1) k hkLt (Nat.lt_succ_self k)]
      simp only [firstLayers]
      exact Array.entry_push_eq' _ _ k (firstLayers_size s tables weights embPast k)
    have hKVk := hKVLayer k hkLt
    rw [hPastLyrEq] at hKVk
    have hLyr := layerChunk_eq s tables weights (kv.layers.entry k) k xPast xNew hKVk.1 hKVk.2
    rw [hxPastSize] at hLyr
    rcases hLyr with ⟨hLyrSplits, _, _, hAppK, hAppV⟩
    have hFullEq :
        layer s tables weights k (streamAbove (embPast ++ embNew) fullBelow) =
          layer s tables weights k (xPast ++ xNew) := by
      rw [hStream]
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp [firstLayersChunk, hSz1]
    · simp [firstLayersChunk, hSz2]
    · simp only [firstLayers, firstLayersChunk, streamAbove_push]
      rw [hFullEq]
      exact hLyrSplits.out_eq
    · intro l hl
      by_cases hlk : l < k
      · have hPastE :
            (firstLayers s tables weights embPast (k + 1)).entry l = pastBelow.entry l :=
          firstLayers_entry_lt s tables weights embPast k l hlk
        have hFullE :
            (firstLayers s tables weights (embPast ++ embNew) (k + 1)).entry l = fullBelow.entry l :=
          firstLayers_entry_lt s tables weights (embPast ++ embNew) k l hlk
        have hRes1E :
            (firstLayersChunk s tables weights kv embNew (k + 1)).1.entry l = resBelow.1.entry l := by
          simp only [firstLayersChunk]
          exact Array.entry_push_lt _ _ l (by rw [hSz1]; exact hlk)
        have hRes2E :
            (firstLayersChunk s tables weights kv embNew (k + 1)).2.entry l = resBelow.2.entry l := by
          simp only [firstLayersChunk]
          exact Array.entry_push_lt _ _ l (by rw [hSz2]; exact hlk)
        rw [hPastE, hFullE, hRes1E, hRes2E]
        exact hPrev l hlk
      · have hEq : l = k := by omega
        subst hEq
        have hPastE :
            (firstLayers s tables weights embPast (l + 1)).entry l =
              layer s tables weights l xPast := by
          simp only [firstLayers]
          exact Array.entry_push_eq' _ _ l (firstLayers_size s tables weights embPast l)
        have hFullE :
            (firstLayers s tables weights (embPast ++ embNew) (l + 1)).entry l =
              layer s tables weights l (xPast ++ xNew) := by
          simp only [firstLayers]
          rw [Array.entry_push_eq' _ _ l (firstLayers_size s tables weights (embPast ++ embNew) l),
              hFullEq]
        have hRes1E :
            (firstLayersChunk s tables weights kv embNew (l + 1)).1.entry l =
              (layerChunk s tables weights (kv.layers.entry l) kv.len l xNew).1 := by
          simp only [firstLayersChunk]
          exact Array.entry_push_eq' _ _ l hSz1
        have hRes2E :
            (firstLayersChunk s tables weights kv embNew (l + 1)).2.entry l =
              (layerChunk s tables weights (kv.layers.entry l) kv.len l xNew).2 := by
          simp only [firstLayersChunk]
          exact Array.entry_push_eq' _ _ l hSz2
        rw [hPastE, hFullE, hRes1E, hRes2E]
        exact ⟨hLyrSplits, hAppK, hAppV⟩

/-! ## Section 6: Lemma 4 — `chunkConditionsHold_eq` -/

/-- **Lemma 4 (`chunkConditionsHold_eq`):** Combining `kv.pastOk` with `chunkConditionsHold` on the
    new chunk equals `allConditionsHold` on the full-prefix trace `past ++ newTokens`. -/
theorem chunkConditionsHold_eq (s : Settings) (tables : Tables) (weights : Weights)
    (past newTokens : Array Nat) (kv : KVCache)
    (hMatch : KVCache.matchesTrace s (trace s tables weights past) kv) :
    let embNew := newTokens.map fun token => weights.embedding.entry token
    let chunkLayers := (firstLayersChunk s tables weights kv embNew s.layers).1
    let chunkFinalNorm := (streamAbove embNew chunkLayers).map fun row =>
      rmsNorm s.finalBits s.finalShift s.finalEps row
    (kv.pastOk && chunkConditionsHold s chunkLayers chunkFinalNorm newTokens.size) =
      allConditionsHold s (trace s tables weights (past ++ newTokens)) := by
  dsimp only
  have hLayers := firstLayersChunk_eq s tables weights past kv
    (newTokens.map fun token => weights.embedding.entry token) s.layers (Nat.le_refl _) hMatch
  rcases hLayers with ⟨_, _, hStream, hLyrSplits⟩
  rcases hMatch with ⟨_, _, _, hPastOk⟩
  let trPast := trace s tables weights past
  let trFull := trace s tables weights (past ++ newTokens)
  let embPast := past.map fun token => weights.embedding.entry token
  let embNew := newTokens.map fun token => weights.embedding.entry token
  let chunkLayers := (firstLayersChunk s tables weights kv embNew s.layers).1
  let chunkFinalNorm := (streamAbove embNew chunkLayers).map fun row =>
    rmsNorm s.finalBits s.finalShift s.finalEps row
  have hEmbFull : trFull.embedded = embPast ++ embNew := by
    simp [trFull, trace, embPast, embNew, Array.map_append]
  have hEmbFullSize : trFull.embedded.size = past.size + newTokens.size := by
    simp [trFull, trace]
  have hFinalNormFull : trFull.finalNorm = trPast.finalNorm ++ chunkFinalNorm := by
    simp only [trFull, trPast, trace, chunkFinalNorm]
    rw [Array.map_append]
    rw [hStream, Array.map_append]
  have hPastFinalNormSize : trPast.finalNorm.size = past.size := by
    simp [trPast, trace, streamAbove_firstLayers_size]
  have hPastEmbSize : trPast.embedded.size = past.size := by
    show (past.map _).size = past.size
    exact Array.size_map ..
  rw [hPastOk]
  unfold allConditionsHold chunkConditionsHold
  rw [hEmbFullSize, List.all_range_add, hPastEmbSize]
  refine congr2 (· && ·) ?_ ?_
  · apply List.all_congr_mem
    intro t ht
    have htLt : t < past.size := List.mem_range.mp ht
    refine congr2 (· && ·) ?_ ?_
    · apply List.all_congr_mem
      intro l hl
      have hlLt : l < s.layers := List.mem_range.mp hl
      have hSp := (hLyrSplits l hlLt).1
      have hSizes := firstLayers_entry_sizes s tables weights embPast s.layers l hlLt
      have hEmbPastSz : embPast.size = past.size := Array.size_map ..
      have hLayerFullEq : trFull.layer.entry l =
          (firstLayers s tables weights (embPast ++ embNew) s.layers).entry l := by
        show (firstLayers s tables weights ((past ++ newTokens).map _) s.layers).entry l = _
        rw [Array.map_append]
      have hLayerPastEq : trPast.layer.entry l =
          (firstLayers s tables weights embPast s.layers).entry l := rfl
      have hNormSz : (trPast.layer.entry l).attention.norm.size = past.size := by
        rw [hLayerPastEq, hSizes.1, hEmbPastSz]
      have hProjSz : (trPast.layer.entry l).attention.projected.size = past.size := by
        rw [hLayerPastEq, hSizes.2.1, hEmbPastSz]
      have hFFSz : (trPast.layer.entry l).feedForward.size = past.size := by
        rw [hLayerPastEq, hSizes.2.2.1, hEmbPastSz]
      have hAttOk :
          attentionOk (s.perLayer.entry l) (trPast.layer.entry l).attention t =
            attentionOk (s.perLayer.entry l) (trFull.layer.entry l).attention t := by
        unfold attentionOk
        rw [hLayerFullEq, hSp.attention_splits.norm_eq, hSp.attention_splits.projected_eq,
            Array.entry_append_left _ _ t (by rw [← hLayerPastEq, hNormSz]; exact htLt),
            Array.entry_append_left _ _ t (by rw [← hLayerPastEq, hProjSz]; exact htLt)]
        rfl
      have hFFOk :
          feedForwardOk (s.perLayer.entry l) ((trPast.layer.entry l).feedForward.entry t) =
            feedForwardOk (s.perLayer.entry l) ((trFull.layer.entry l).feedForward.entry t) := by
        rw [hLayerFullEq, hSp.feedForward_eq,
            Array.entry_append_left _ _ t (by rw [← hLayerPastEq, hFFSz]; exact htLt)]
        rfl
      rw [hAttOk, hFFOk]
    · rw [hFinalNormFull, Array.entry_append_left _ _ t (by rw [hPastFinalNormSize]; exact htLt)]
  · apply List.all_congr_mem
    intro u _
    refine congr2 (· && ·) ?_ ?_
    · apply List.all_congr_mem
      intro l hl
      have hlLt : l < s.layers := List.mem_range.mp hl
      have hSp := (hLyrSplits l hlLt).1
      have hSizes := firstLayers_entry_sizes s tables weights embPast s.layers l hlLt
      have hEmbPastSz : embPast.size = past.size := Array.size_map ..
      have hNormSz : ((firstLayers s tables weights embPast s.layers).entry l).attention.norm.size =
          past.size := by rw [hSizes.1, hEmbPastSz]
      have hProjSz : ((firstLayers s tables weights embPast s.layers).entry l).attention.projected.size =
          past.size := by rw [hSizes.2.1, hEmbPastSz]
      have hFFSz : ((firstLayers s tables weights embPast s.layers).entry l).feedForward.size =
          past.size := by rw [hSizes.2.2.1, hEmbPastSz]
      have hLayerFullEq : trFull.layer.entry l =
          (firstLayers s tables weights (embPast ++ embNew) s.layers).entry l := by
        show (firstLayers s tables weights ((past ++ newTokens).map _) s.layers).entry l = _
        rw [Array.map_append]
      have hAttOk :
          attentionOk (s.perLayer.entry l) (chunkLayers.entry l).attention u =
            attentionOk (s.perLayer.entry l) (trFull.layer.entry l).attention (past.size + u) := by
        unfold attentionOk
        rw [hLayerFullEq, hSp.attention_splits.norm_eq, hSp.attention_splits.projected_eq,
            Array.entry_append_add' _ _ past.size u hNormSz,
            Array.entry_append_add' _ _ past.size u hProjSz]
      have hFFOk :
          feedForwardOk (s.perLayer.entry l) ((chunkLayers.entry l).feedForward.entry u) =
            feedForwardOk (s.perLayer.entry l)
              ((trFull.layer.entry l).feedForward.entry (past.size + u)) := by
        rw [hLayerFullEq, hSp.feedForward_eq,
            Array.entry_append_add' _ _ past.size u hFFSz]
      rw [hAttOk, hFFOk]
    · rw [hFinalNormFull, Array.entry_append_add' _ _ past.size u hPastFinalNormSize]

/-! ## Section 7: Theorem 1 — `runChunk_eq_model` (Single-Turn Equivalence) -/

/-- **Theorem 1 (`runChunk_eq_model`):** Given a `KVCache` matching the full trace on `past`
    (with valid past token IDs `< s.vocabulary`) and any non-empty chunk `newTokens`:
    1. `runChunk`'s predicted `nextToken?` is bit-for-bit equal to `IntegerTransformer.model`
       on `past ++ newTokens` (including returning `none` whenever `wellFormed`, `isPrompt`, or
       any of the 8 range conditions fail).
    2. `runChunk`'s updated `nextKV` satisfies `KVCache.matchesTrace` on `past ++ newTokens`.
    3. `allChoices` is the exact suffix of `(trace s tables weights (past ++ newTokens)).choices`. -/
theorem runChunk_eq_model (s : Settings) (tables : Tables) (weights : Weights)
    (past newTokens : Array Nat) (kv : KVCache)
    (hMatch : KVCache.matchesTrace s (trace s tables weights past) kv)
    (hNonEmpty : 0 < newTokens.size)
    (hPastVocab : past.all (fun token => token < s.vocabulary) = true) :
    let res := runChunk s tables weights kv newTokens
    res.nextToken? = IntegerTransformer.model s tables weights (past ++ newTokens) ∧
    KVCache.matchesTrace s (trace s tables weights (past ++ newTokens)) res.nextKV ∧
    (trace s tables weights (past ++ newTokens)).choices =
      (trace s tables weights past).choices ++ res.allChoices := by
  dsimp only
  have hLayers := firstLayersChunk_eq s tables weights past kv
    (newTokens.map fun token => weights.embedding.entry token) s.layers (Nat.le_refl _) hMatch
  have hCond := chunkConditionsHold_eq s tables weights past newTokens kv hMatch
  rcases hLayers with ⟨_, hNewBlkSz, hStream, hLyrSplits⟩
  rcases hMatch with ⟨hLen, hLayersSz, _, _⟩
  have hPastLen : kv.len = past.size := by simpa [trace] using hLen
  let res := runChunk s tables weights kv newTokens
  let trPast := trace s tables weights past
  let trFull := trace s tables weights (past ++ newTokens)
  have hChoicesEq : trFull.choices = trPast.choices ++ res.allChoices := by
    simp only [trFull, trPast, res, trace, runChunk]
    rw [Array.map_append, hStream, Array.map_append, Array.map_append, Array.map_append]
  have hPastChoicesSize : trPast.choices.size = past.size := by
    simp [trPast, trace, streamAbove_firstLayers_size]
  have hNextKVMatch : KVCache.matchesTrace s trFull res.nextKV := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp [res, runChunk, KVCache.append, trFull, trace, hPastLen]
    · simp [res, runChunk, KVCache.append, tabulate_size, hLayersSz]
    · intro l hl
      simp only [res, runChunk, KVCache.append]
      rw [tabulate_entry _ _ l (by rw [hLayersSz]; exact hl)]
      have hSp := hLyrSplits l hl
      have hTrFullLyr : trFull.layer.entry l =
          (firstLayers s tables weights
            ((past.map fun token => weights.embedding.entry token) ++
             (newTokens.map fun token => weights.embedding.entry token)) s.layers).entry l := by
        simp [trFull, trace, Array.map_append]
      rw [hTrFullLyr]
      exact ⟨hSp.2.1, hSp.2.2⟩
    · simpa [res, runChunk, KVCache.append] using hCond
  have hNextToken : res.nextToken? = IntegerTransformer.model s tables weights (past ++ newTokens) := by
    unfold IntegerTransformer.model
    simp only [res, runChunk, KVCache.append, isPrompt, hPastLen]
    rw [hCond, Array.all_append_eq, hPastVocab, Bool.true_and, Array.size_append]
    have hPosFull : decide (0 < past.size + newTokens.size) = true := by
      simp; omega
    have hPosNew : decide (0 < newTokens.size) = true := by
      simp [hNonEmpty]
    rw [hPosFull, hPosNew]
    by_cases hW : wellFormed s tables weights = true
    · by_cases hLenOk : decide (past.size + newTokens.size ≤ s.positions) = true
      · by_cases hVoc : (newTokens.all fun token => token < s.vocabulary) = true
        · by_cases hAll : allConditionsHold s (trace s tables weights (past ++ newTokens)) = true
          · simp only [hW, hLenOk, hVoc, hAll, Bool.and_true, ↓reduceIte]
            congr 1
            have hIdx : past.size + newTokens.size - 1 = past.size + (newTokens.size - 1) := by
              omega
            rw [hIdx, hChoicesEq, ← hPastChoicesSize, Array.entry_append_add]
            rfl
          · simp [hW, hLenOk, hVoc, hAll]
        · simp [hW, hLenOk, hVoc]
      · simp [hW, hLenOk]
    · simp [hW]
  exact ⟨hNextToken, hNextKVMatch, hChoicesEq⟩

/-! ## Section 8: Theorem 2 — `runTurns_eq_model` (Multi-Turn Induction) -/

/-- `KVCache.empty s.layers` matches the full trace on the empty prompt `#[]`. -/
theorem KVCache.empty_matchesTrace (s : Settings) (tables : Tables) (weights : Weights) :
    KVCache.matchesTrace s (trace s tables weights #[]) (KVCache.empty s.layers) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [KVCache.empty, trace]
  · simp [KVCache.empty, tabulate_size]
  · intro l hl
    simp only [KVCache.empty, trace]
    rw [tabulate_entry _ _ l hl]
    have hProjSz := (firstLayers_entry_sizes s tables weights #[] s.layers l hl).2.1
    have hProjEmpty : ((firstLayers s tables weights #[] s.layers).entry l).attention.projected = #[] :=
      Array.eq_empty_of_size_eq_zero (by simpa using hProjSz)
    simp [LayerKV.empty, hProjEmpty]
  · simp [KVCache.empty, allConditionsHold, trace]

theorem runTurnsLoop_size (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (acc : Array ChunkResult) (turns : List (Array Nat)) :
    (runTurnsLoop s tables weights kv acc turns).size = acc.size + turns.length := by
  induction turns generalizing kv acc with
  | nil => simp [runTurnsLoop]
  | cons c rest ih =>
    simp only [runTurnsLoop, List.length_cons]
    rw [ih]
    simp
    omega

/-- Length of `runTurns` equals the number of turns. -/
theorem runTurns_size (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List (Array Nat)) :
    (runTurns s tables weights turns).size = turns.length := by
  simpa [runTurns] using runTurnsLoop_size s tables weights (KVCache.empty s.layers) #[] turns

theorem flattenTurns_append (a b : List (Array Nat)) :
    flattenTurns (a ++ b) = flattenTurns a ++ flattenTurns b := by
  induction a with
  | nil => simp [flattenTurns]
  | cons c rest ih =>
    simp [flattenTurns, ih, Array.append_assoc]

/-- Inductive invariant for `runTurnsLoop`. -/
private theorem runTurnsLoop_eq_model (s : Settings) (tables : Tables) (weights : Weights)
    (past : Array Nat) (kv : KVCache) (acc : Array ChunkResult) (turns : List (Array Nat))
    (hMatch : KVCache.matchesTrace s (trace s tables weights past) kv)
    (hPastVocab : past.all (fun token => token < s.vocabulary) = true)
    (hNonEmpty : ∀ c, c ∈ turns → 0 < c.size)
    (hVocab : ∀ c, c ∈ turns → c.all (fun token => token < s.vocabulary) = true) :
    ∀ k, k < turns.length →
      let out := runTurnsLoop s tables weights kv acc turns
      let prefixTokens := past ++ flattenTurns (turns.take (k + 1))
      (out.entry (acc.size + k)).nextToken? =
        IntegerTransformer.model s tables weights prefixTokens ∧
      KVCache.matchesTrace s (trace s tables weights prefixTokens)
        (out.entry (acc.size + k)).nextKV := by
  induction turns generalizing past kv acc with
  | nil =>
    intro k hk
    simp at hk
  | cons c rest ih =>
    intro k hk
    have hcNonEmpty : 0 < c.size := hNonEmpty c List.mem_cons_self
    have hcVocab : c.all (fun token => token < s.vocabulary) = true :=
      hVocab c List.mem_cons_self
    have hStep := runChunk_eq_model s tables weights past c kv hMatch hcNonEmpty hPastVocab
    rcases hStep with ⟨hTok, hNextMatch, _⟩
    let res := runChunk s tables weights kv c
    cases k with
    | zero =>
      simp only [Nat.add_zero, List.take_succ_cons, List.take_zero, flattenTurns, Array.append_empty,
        runTurnsLoop]
      have hPreserved :
          (runTurnsLoop s tables weights res.nextKV (acc.push res) rest).entry acc.size = res := by
        have hLoopEntry : ∀ (kv' : KVCache) (a : Array ChunkResult) (ts : List (Array Nat)) (j : Nat),
            j < a.size → (runTurnsLoop s tables weights kv' a ts).entry j = a.entry j := by
          intro kv' a ts
          induction ts generalizing kv' a with
          | nil => intro j _; rfl
          | cons t ts' ih' =>
            intro j hj
            simp only [runTurnsLoop]
            rw [ih' _ _ j (by simp; omega), Array.entry_push_lt _ _ j hj]
        rw [hLoopEntry res.nextKV (acc.push res) rest acc.size (by simp), Array.entry_push_eq]
      rw [hPreserved]
      exact ⟨hTok, hNextMatch⟩
    | succ k' =>
      have hk' : k' < rest.length := by simp at hk; omega
      have hPastC : (past ++ c).all (fun token => token < s.vocabulary) = true := by
        rw [Array.all_append_eq, hPastVocab, hcVocab]; rfl
      have hRec := ih (past ++ c) res.nextKV (acc.push res) hNextMatch hPastC
        (fun x hx => hNonEmpty x (List.mem_cons_of_mem c hx))
        (fun x hx => hVocab x (List.mem_cons_of_mem c hx))
        k' hk'
      simp only [runTurnsLoop, List.take_succ_cons, flattenTurns]
      have hIdx : acc.size + (k' + 1) = (acc.push res).size + k' := by simp; omega
      have hPref : past ++ (c ++ flattenTurns (rest.take (k' + 1))) =
          (past ++ c) ++ flattenTurns (rest.take (k' + 1)) := by
        rw [Array.append_assoc]
      rw [hIdx, hPref]
      exact hRec

/-- **Theorem 2 (`runTurns_eq_model`):** For any sequence of non-empty turns with valid token IDs,
    after every turn `k < turns.length`, the incremental `nextToken?` equals
    `IntegerTransformer.model` on the flattened prefix `flattenTurns (turns.take (k + 1))`, and
    the accumulated `nextKV` satisfies `KVCache.matchesTrace` on that prefix. -/
theorem runTurns_eq_model (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List (Array Nat))
    (hNonEmpty : ∀ c, c ∈ turns → 0 < c.size)
    (hVocab : ∀ c, c ∈ turns → c.all (fun token => token < s.vocabulary) = true) :
    ∀ k, k < turns.length →
      let out := runTurns s tables weights turns
      let prefixTokens := flattenTurns (turns.take (k + 1))
      (out.entry k).nextToken? = IntegerTransformer.model s tables weights prefixTokens ∧
      KVCache.matchesTrace s (trace s tables weights prefixTokens) (out.entry k).nextKV := by
  intro k hk
  have h := runTurnsLoop_eq_model s tables weights #[] (KVCache.empty s.layers) #[] turns
    (KVCache.empty_matchesTrace s tables weights) (by simp) hNonEmpty hVocab k hk
  simpa [runTurns] using h

end KVProve
