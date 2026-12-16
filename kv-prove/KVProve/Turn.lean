import KVProve.Equivalence

/-!
# Turn-Level & Multi-Turn Session Claim Specifications

Generalizes FlashProve's `IntegerModel/Reply.lean` to multi-turn sessions where each `Turn`
appends an unchecked `externalInput` (user prompt, retrieved text, or tool output) followed
by a checked `modelOutput` (model-generated tokens).

Proves (zero `sorry`, zero Mathlib):
- `turnMatchesExact_eq_full`: incremental `turnMatchesExact` on `kv` equals checking greedy
  exact-match on the corresponding span of the full-prefix `IntegerTransformer.trace`.
- `sessionMatchesExact_eq_full`: incremental multi-turn `sessionMatchesExact` over `List Turn`
  equals full-prefix `fullSessionMatchesExact` unconditionally.
-/

namespace KVProve

open IntegerTransformer

/-- A single conversational / agent turn: an unchecked external input chunk (user prompt or
    tool output) followed by a checked model output chunk. -/
structure Turn where
  externalInput : Array Nat
  modelOutput : Array Nat
  deriving Inhabited

/-- The combined token chunk appended by a turn. -/
def Turn.tokens (t : Turn) : Array Nat :=
  t.externalInput ++ t.modelOutput

/-- Reference exact-match check on the full-prefix `IntegerTransformer.trace` for a single
    `turn` appended after `past`. Leaves `turn.externalInput` unchecked and verifies that
    every token `k < turn.modelOutput.size` equals the model's greedy choice at position
    `past.size + turn.externalInput.size - 1 + k`. -/
def fullTurnMatchesExact (s : Settings) (tables : Tables) (weights : Weights)
    (past : Array Nat) (turn : Turn) : Bool :=
  let full := past ++ turn.tokens
  let tr := trace s tables weights full
  wellFormed s tables weights
  && isPrompt s full
  && 0 < turn.externalInput.size
  && allConditionsHold s tr
  && (List.range turn.modelOutput.size).all fun k =>
       tr.choices.entry (past.size + turn.externalInput.size - 1 + k) == turn.modelOutput.entry k

/-- Incremental exact-match check for a single `turn` using `kv : KVCache`.
    Runs `runChunk` only on `turn.tokens`, leaves `turn.externalInput` unchecked, and checks
    every `k < turn.modelOutput.size` against `res.allChoices.entry (turn.externalInput.size - 1 + k)`. -/
def turnMatchesExact (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (turn : Turn) : Bool :=
  let res := runChunk s tables weights kv turn.tokens
  wellFormed s tables weights
  && 0 < turn.externalInput.size
  && res.nextKV.len ≤ s.positions
  && (turn.tokens.all fun tok => tok < s.vocabulary)
  && res.nextKV.pastOk
  && (List.range turn.modelOutput.size).all fun k =>
       res.allChoices.entry (turn.externalInput.size - 1 + k) == turn.modelOutput.entry k

/-- Incremental multi-turn exact-match loop, threading `KVCache` across turns. -/
def sessionMatchesExactLoop (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) : List Turn → Bool
  | [] => true
  | t :: rest =>
    let res := runChunk s tables weights kv t.tokens
    turnMatchesExact s tables weights kv t &&
      sessionMatchesExactLoop s tables weights res.nextKV rest

/-- Incremental multi-turn exact-match check from an empty KV cache. -/
def sessionMatchesExact (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List Turn) : Bool :=
  sessionMatchesExactLoop s tables weights (KVCache.empty s.layers) turns

/-- Full-prefix reference multi-turn exact-match loop over `List Turn`. -/
def fullSessionMatchesExactLoop (s : Settings) (tables : Tables) (weights : Weights)
    (past : Array Nat) : List Turn → Bool
  | [] => true
  | t :: rest =>
    fullTurnMatchesExact s tables weights past t &&
      fullSessionMatchesExactLoop s tables weights (past ++ t.tokens) rest

/-- Full-prefix reference multi-turn exact-match check over `List Turn`. -/
def fullSessionMatchesExact (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List Turn) : Bool :=
  fullSessionMatchesExactLoop s tables weights #[] turns

/-- **Theorem (`turnMatchesExact_eq_full`):** Incremental `turnMatchesExact` on a matching
    `KVCache` is bit-for-bit equal to `fullTurnMatchesExact` on the full-prefix trace. -/
theorem turnMatchesExact_eq_full (s : Settings) (tables : Tables) (weights : Weights)
    (past : Array Nat) (kv : KVCache) (turn : Turn)
    (hMatch : KVCache.matchesTrace s (trace s tables weights past) kv)
    (hPastVocab : past.all (fun tok => tok < s.vocabulary) = true) :
    turnMatchesExact s tables weights kv turn =
      fullTurnMatchesExact s tables weights past turn := by
  by_cases hExt : 0 < turn.externalInput.size
  · have hTokNonEmpty : 0 < turn.tokens.size := by
      simp [Turn.tokens]; omega
    have hStep := runChunk_eq_model s tables weights past turn.tokens kv hMatch hTokNonEmpty hPastVocab
    rcases hStep with ⟨_, hNextMatch, hChoicesEq⟩
    have hPastLen : kv.len = past.size := by simpa [trace] using hMatch.1
    have hNextLen : (runChunk s tables weights kv turn.tokens).nextKV.len =
        past.size + turn.tokens.size := by
      simpa [trace] using hNextMatch.1
    have hNextOk : (runChunk s tables weights kv turn.tokens).nextKV.pastOk =
        allConditionsHold s (trace s tables weights (past ++ turn.tokens)) := hNextMatch.2.2.2
    have hPastChoicesSz : (trace s tables weights past).choices.size = past.size := by
      simp [trace, streamAbove_firstLayers_size]
    have hSpan :
        ((List.range turn.modelOutput.size).all fun k =>
          (runChunk s tables weights kv turn.tokens).allChoices.entry
            (turn.externalInput.size - 1 + k) == turn.modelOutput.entry k) =
        ((List.range turn.modelOutput.size).all fun k =>
          (trace s tables weights (past ++ turn.tokens)).choices.entry
            (past.size + turn.externalInput.size - 1 + k) == turn.modelOutput.entry k) := by
      apply List.all_congr_mem
      intro k _
      have hIdx : past.size + turn.externalInput.size - 1 + k =
          past.size + (turn.externalInput.size - 1 + k) := by omega
      rw [hIdx, hChoicesEq, Array.entry_append_add' _ _ past.size _ hPastChoicesSz]
    have hPosFull : decide (0 < past.size + turn.tokens.size) = true := by
      simp; omega
    have hExtTrue : decide (0 < turn.externalInput.size) = true := by
      simp [hExt]
    unfold turnMatchesExact fullTurnMatchesExact isPrompt
    dsimp only
    rw [hNextLen, hNextOk, hSpan, Array.all_append_eq, hPastVocab, Bool.true_and,
        Array.size_append, hPosFull, hExtTrue]
    simp [Bool.and_assoc]
  · have hExtFalse : decide (0 < turn.externalInput.size) = false := by
      simp [hExt]
    unfold turnMatchesExact fullTurnMatchesExact
    dsimp only
    rw [hExtFalse]
    simp

private theorem sessionMatchesExactLoop_eq_full (s : Settings) (tables : Tables) (weights : Weights)
    (past : Array Nat) (kv : KVCache) (turns : List Turn)
    (hMatch : KVCache.matchesTrace s (trace s tables weights past) kv)
    (hPastVocab : past.all (fun tok => tok < s.vocabulary) = true) :
    sessionMatchesExactLoop s tables weights kv turns =
      fullSessionMatchesExactLoop s tables weights past turns := by
  induction turns generalizing past kv with
  | nil => rfl
  | cons t rest ih =>
    simp only [sessionMatchesExactLoop, fullSessionMatchesExactLoop]
    have hTurn := turnMatchesExact_eq_full s tables weights past kv t hMatch hPastVocab
    rw [hTurn]
    cases hFull : fullTurnMatchesExact s tables weights past t
    · simp
    · simp only [Bool.true_and]
      have hTurnTrue : turnMatchesExact s tables weights kv t = true := by
        rw [hTurn, hFull]
      have hParts :
          0 < t.externalInput.size ∧
          t.tokens.all (fun tok => tok < s.vocabulary) = true := by
        unfold turnMatchesExact at hTurnTrue
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hTurnTrue
        exact ⟨hTurnTrue.1.1.1.1.2, hTurnTrue.1.1.2⟩
      have hTokNonEmpty : 0 < t.tokens.size := by
        simp [Turn.tokens]; omega
      have hNextMatch :=
        (runChunk_eq_model s tables weights past t.tokens kv hMatch hTokNonEmpty hPastVocab).2.1
      have hNextVocab : (past ++ t.tokens).all (fun tok => tok < s.vocabulary) = true := by
        rw [Array.all_append_eq, hPastVocab, hParts.2]; rfl
      exact ih (past ++ t.tokens) (runChunk s tables weights kv t.tokens).nextKV
        hNextMatch hNextVocab

/-- **Theorem (`sessionMatchesExact_eq_full`):** Incremental multi-turn `sessionMatchesExact`
    equals full-prefix `fullSessionMatchesExact` unconditionally over any `List Turn`. -/
theorem sessionMatchesExact_eq_full (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List Turn) :
    sessionMatchesExact s tables weights turns =
      fullSessionMatchesExact s tables weights turns :=
  sessionMatchesExactLoop_eq_full s tables weights #[] (KVCache.empty s.layers) turns
    (KVCache.empty_matchesTrace s tables weights) (by simp)

end KVProve
