import KVProve.Turn

/-!
# Span-Adaptive Acceptance Policy Specification Layer (`KVProve/Policy.lean`)

Zero-cryptography specification layer separating **what counts as a valid output** (Relation `R`)
from cryptographic binding and soundness, mirroring FlashProve's `Policy/Front/MeetsPolicy.lean`
and `SoundOfVerifyPolicy` vs. `SoundOfVerifyAt`.

Implements FlashProve's exact `logitGap` and `tokenCost` (`gap + 2^8`), clip `C`, mean-cost bound
`theta`, and outlier limit `cap`, generalized to typed spans (`PolicySpan`) partitioning
`Turn.modelOutput` so that prose spans may use `clippedGap` (`cap > 0`) while critical spans
(e.g. `<tool_call>...</tool_call>`) enforce `exact` (`cap = 0`, greedy argmax match).

Main theorem (zero `sorry`, zero Mathlib):
- `turnMatchesPolicy_exact_iff`: whenever `spans` validly partitions `0 .. turn.modelOutput.size`
  and every span uses `SpanPolicy.exact`, `turnMatchesPolicy` equals Milestone 1's
  `turnMatchesExact`.
-/

namespace KVProve

open IntegerTransformer

/-- Per-span acceptance policy over model-generated tokens.
    - `exact`: every token in the span must equal the integer model's greedy `firstArgmax` choice.
    - `clippedGap C theta cap`: FlashProve's clipped-gap policy (`Policy/Front/MeetsPolicy.lean`):
      token cost is `logitGap + 2^8`; the sum of costs clipped at `C` is at most `theta * len`,
      and strictly at most `cap` tokens in the span have cost strictly above `C`. -/
inductive SpanPolicy where
  | exact
  | clippedGap (C theta cap : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- FlashProve's reference clipped-gap example `(C = 25856, theta = 512, cap = 1)`
    (`Policy/Front/MeetsPolicyAtGap.lean`, `AtChosen.qExample`). -/
def SpanPolicy.flashProveGap : SpanPolicy :=
  .clippedGap 25856 512 1

/-- A contiguous span `[start, start + len)` of `Turn.modelOutput` governed by `policy`. -/
structure PolicySpan where
  start : Nat
  len : Nat
  policy : SpanPolicy
  deriving Repr, DecidableEq, Inhabited

/-- Single-span exact policy covering all of `modelOutput`. -/
def PolicySpan.allExact (outputLen : Nat) : List PolicySpan :=
  [{ start := 0, len := outputLen, policy := .exact }]

/-- Checks that `spans` forms a contiguous, non-overlapping partition of `[pos, totalLen)`. -/
def isValidPartitionFrom (pos : Nat) : List PolicySpan → Nat → Bool
  | [], totalLen => pos == totalLen
  | sp :: rest, totalLen =>
    (sp.start == pos) && isValidPartitionFrom (pos + sp.len) rest totalLen

/-- Checks that `spans` forms a contiguous, non-overlapping partition of `[0, totalLen)`. -/
def isValidPartition (spans : List PolicySpan) (totalLen : Nat) : Bool :=
  isValidPartitionFrom 0 spans totalLen

/-- FlashProve's exact `logitGap` (`Policy/Front/MeetsPolicy.lean`):
    maximum over `other < vocabulary` of `logits[other] - logits[token] + (if other < token then 1 else 0)`.
    Equals `0` if and only if `token` is `firstArgmax logits vocabulary`. -/
def logitGap (vocabulary : Nat) (logits : IntegerVector) (token : Nat) : Int :=
  maxUpTo
    (fun other => logits.entry other - logits.entry token + if other < token then 1 else 0)
    (vocabulary - 1)

/-- FlashProve's exact `tokenCost`: `logitGap + 2^8` (`Policy/Front/MeetsPolicy.lean`). -/
def tokenCost (vocabulary : Nat) (logits : IntegerVector) (token : Nat) : Int :=
  logitGap vocabulary logits token + 256

/-- Sum of `Int` values in a list, left-accumulated from `0`. -/
def sumIntList (xs : List Int) : Int :=
  xs.foldl (fun acc x => acc + x) 0

/-- Evaluates a single `PolicySpan` against a turn's `ChunkResult`. -/
def spanMatchesPolicy (vocabulary : Nat) (res : ChunkResult) (turn : Turn)
    (sp : PolicySpan) : Bool :=
  match sp.policy with
  | .exact =>
    (List.range sp.len).all fun j =>
      let k := sp.start + j
      res.allChoices.entry (turn.externalInput.size - 1 + k) == turn.modelOutput.entry k
  | .clippedGap C theta cap =>
    let costs : List Int := (List.range sp.len).map fun j =>
      let k := sp.start + j
      let pos := turn.externalInput.size - 1 + k
      tokenCost vocabulary (res.allLogits.entry pos) (turn.modelOutput.entry k)
    let clippedSum : Int := sumIntList (costs.map fun c => min c (Int.ofNat C))
    let meanOk : Bool := decide (clippedSum ≤ Int.ofNat theta * Int.ofNat sp.len)
    let aboveCount : Nat := (costs.filter fun c => decide (Int.ofNat C < c)).length
    let capOk : Bool := decide (aboveCount ≤ cap)
    meanOk && capOk

/-- Evaluates a single `PolicySpan` against a full-prefix `Trace` starting at `pastLen`. -/
def fullSpanMatchesPolicy (vocabulary : Nat) (tr : Trace) (pastLen : Nat) (turn : Turn)
    (sp : PolicySpan) : Bool :=
  match sp.policy with
  | .exact =>
    (List.range sp.len).all fun j =>
      let k := sp.start + j
      tr.choices.entry (pastLen + turn.externalInput.size - 1 + k) == turn.modelOutput.entry k
  | .clippedGap C theta cap =>
    let costs : List Int := (List.range sp.len).map fun j =>
      let k := sp.start + j
      let pos := pastLen + turn.externalInput.size - 1 + k
      tokenCost vocabulary (tr.logits.entry pos) (turn.modelOutput.entry k)
    let clippedSum : Int := sumIntList (costs.map fun c => min c (Int.ofNat C))
    let meanOk : Bool := decide (clippedSum ≤ Int.ofNat theta * Int.ofNat sp.len)
    let aboveCount : Nat := (costs.filter fun c => decide (Int.ofNat C < c)).length
    let capOk : Bool := decide (aboveCount ≤ cap)
    meanOk && capOk

/-- Incremental turn-level acceptance check under a span-adaptive policy partition `spans`. -/
def turnMatchesPolicy (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (turn : Turn) (spans : List PolicySpan) : Bool :=
  let res := runChunk s tables weights kv turn.tokens
  wellFormed s tables weights
  && 0 < turn.externalInput.size
  && res.nextKV.len ≤ s.positions
  && (turn.tokens.all fun tok => tok < s.vocabulary)
  && res.nextKV.pastOk
  && isValidPartition spans turn.modelOutput.size
  && spans.all (spanMatchesPolicy s.vocabulary res turn)

/-- Incremental multi-turn session acceptance loop under per-turn span policies. -/
def sessionMatchesPolicyLoop (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) : List (Turn × List PolicySpan) → Bool
  | [] => true
  | (t, spans) :: rest =>
    let res := runChunk s tables weights kv t.tokens
    turnMatchesPolicy s tables weights kv t spans &&
      sessionMatchesPolicyLoop s tables weights res.nextKV rest

/-- Incremental multi-turn session acceptance check from an empty KV cache. -/
def sessionMatchesPolicy (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List (Turn × List PolicySpan)) : Bool :=
  sessionMatchesPolicyLoop s tables weights (KVCache.empty s.layers) turns

/-! ## Equivalence of All-Exact `PolicySpan` Partitions with Milestone 1 `turnMatchesExact` -/

private theorem isValidPartitionFrom_le (pos totalLen : Nat) (spans : List PolicySpan)
    (h : isValidPartitionFrom pos spans totalLen = true) : pos ≤ totalLen := by
  induction spans generalizing pos with
  | nil =>
    simp [isValidPartitionFrom] at h
    omega
  | cons sp rest ih =>
    simp only [isValidPartitionFrom, Bool.and_eq_true, beq_iff_eq] at h
    have hRest := ih (pos + sp.len) h.2
    omega

private theorem range_all_add (a b : Nat) (P : Nat → Bool) :
    (List.range (a + b)).all P =
      ((List.range a).all P && (List.range b).all (fun j => P (a + j))) := by
  induction b with
  | zero =>
    simp
  | succ b ih =>
    have hEq : a + (b + 1) = (a + b) + 1 := by omega
    rw [hEq, List.range_succ, List.range_succ, List.all_append, List.all_append, ih]
    simp [Bool.and_assoc]

private theorem partition_all_exact_eq_range (pos totalLen : Nat) (spans : List PolicySpan)
    (P : Nat → Bool)
    (hPart : isValidPartitionFrom pos spans totalLen = true) :
    (spans.all fun sp => (List.range sp.len).all fun j => P (sp.start + j)) =
      (List.range (totalLen - pos)).all (fun j => P (pos + j)) := by
  induction spans generalizing pos with
  | nil =>
    simp only [isValidPartitionFrom, beq_iff_eq] at hPart
    subst hPart
    simp
  | cons sp rest ih =>
    simp only [isValidPartitionFrom, Bool.and_eq_true, beq_iff_eq] at hPart
    rcases hPart with ⟨hStart, hRest⟩
    have hLe := isValidPartitionFrom_le (pos + sp.len) totalLen rest hRest
    have hSplit : totalLen - pos = sp.len + (totalLen - (pos + sp.len)) := by omega
    simp only [List.all_cons, hStart]
    rw [ih (pos + sp.len) hRest, hSplit, range_all_add]
    congr 1
    apply List.all_congr_mem
    intro j _
    have hIdx : pos + (sp.len + j) = (pos + sp.len) + j := by omega
    rw [hIdx]

/-- **Theorem (`turnMatchesPolicy_exact_iff`):** Whenever `spans` is a valid partition of
    `0 .. turn.modelOutput.size` and every span uses `SpanPolicy.exact`, `turnMatchesPolicy`
    is bit-for-bit identical to Milestone 1's `turnMatchesExact`. -/
theorem turnMatchesPolicy_exact_iff (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (turn : Turn) (spans : List PolicySpan)
    (hPart : isValidPartition spans turn.modelOutput.size = true)
    (hExact : ∀ sp, sp ∈ spans → sp.policy = .exact) :
    turnMatchesPolicy s tables weights kv turn spans =
      turnMatchesExact s tables weights kv turn := by
  let res := runChunk s tables weights kv turn.tokens
  let P : Nat → Bool := fun k =>
    res.allChoices.entry (turn.externalInput.size - 1 + k) == turn.modelOutput.entry k
  have hSpansEq :
      spans.all (spanMatchesPolicy s.vocabulary res turn) =
      spans.all (fun sp => (List.range sp.len).all fun j => P (sp.start + j)) := by
    apply List.all_congr_mem
    intro sp hMem
    have hPol := hExact sp hMem
    simp [spanMatchesPolicy, hPol, P]
  have hRange := partition_all_exact_eq_range 0 turn.modelOutput.size spans P hPart
  simp only [Nat.sub_zero, Nat.zero_add] at hRange
  unfold turnMatchesPolicy turnMatchesExact
  dsimp only
  rw [hPart, Bool.and_true]
  change (wellFormed s tables weights && decide (0 < turn.externalInput.size) &&
      decide (res.nextKV.len ≤ s.positions) &&
      turn.tokens.all (fun tok => decide (tok < s.vocabulary)) &&
      res.nextKV.pastOk &&
      spans.all (spanMatchesPolicy s.vocabulary res turn)) =
    (wellFormed s tables weights && decide (0 < turn.externalInput.size) &&
      decide (res.nextKV.len ≤ s.positions) &&
      turn.tokens.all (fun tok => decide (tok < s.vocabulary)) &&
      res.nextKV.pastOk &&
      (List.range turn.modelOutput.size).all P)
  rw [hSpansEq, hRange]

/-- Convenience corollary for the canonical single-span exact policy `PolicySpan.allExact`. -/
theorem turnMatchesPolicy_allExact (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (turn : Turn) :
    turnMatchesPolicy s tables weights kv turn (PolicySpan.allExact turn.modelOutput.size) =
      turnMatchesExact s tables weights kv turn := by
  apply turnMatchesPolicy_exact_iff
  · simp [isValidPartition, isValidPartitionFrom, PolicySpan.allExact]
  · intro sp hMem
    simp [PolicySpan.allExact] at hMem
    rw [hMem]

end KVProve
