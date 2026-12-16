import IntegerModel.Model

/-!
# Append-Only KV-Cache State for `IntegerModel.Model`

In `IntegerTransformer`, causal attention at position `i` reads only past clamped keys `k_j`
and values `v_j` for `j ≤ i` (each clamped to `[-2047, 2047]`). All other layer operations
(RMSNorm, projections, FFN/MoE, output head) are position-independent given the absolute RoPE
position `t`. Furthermore, `allConditionsHold` is a conjunction of per-position range checks,
so a single `pastOk : Bool` flag suffices to carry range-condition validity across turns.
-/

namespace KVProve

open IntegerTransformer

/-- Cached clamped keys and values for a single transformer layer.
    Each matrix has one row of width `s.keyValueWidth` per cached position. -/
structure LayerKV where
  keys : Matrix
  values : Matrix
  deriving Inhabited

/-- Empty KV block for a single layer. -/
def LayerKV.empty : LayerKV :=
  { keys := #[], values := #[] }

/-- Append a newly computed KV block onto an existing layer's KV cache. -/
def LayerKV.append (past block : LayerKV) : LayerKV :=
  { keys := past.keys ++ block.keys
    values := past.values ++ block.values }

/-- Full model KV-cache state across all layers plus accumulated range-condition status. -/
structure KVCache where
  len : Nat
  layers : Array LayerKV
  pastOk : Bool
  deriving Inhabited

/-- Initial empty KV-cache for a model with `numLayers` layers. -/
def KVCache.empty (numLayers : Nat) : KVCache :=
  { len := 0
    layers := tabulate numLayers fun _ => LayerKV.empty
    pastOk := true }

/-- Append-only update of a `KVCache` with a newly computed turn block and its range-check flag.
    This mirrors the append-only Merkle KV-block commitment structure of Milestone 2. -/
def KVCache.append (past block : KVCache) (chunkOk : Bool) : KVCache :=
  { len := past.len + block.len
    layers := tabulate past.layers.size fun l =>
      LayerKV.append (past.layers.entry l) (block.layers.entry l)
    pastOk := past.pastOk && chunkOk }

/-- Invariant stating that `kv` exactly matches the clamped keys, clamped values, length,
    and accumulated range-condition validity of a full-prefix `Trace`. -/
def KVCache.matchesTrace (s : Settings) (tr : Trace) (kv : KVCache) : Prop :=
  kv.len = tr.embedded.size ∧
  kv.layers.size = s.layers ∧
  (∀ l : Nat, l < s.layers →
    (kv.layers.entry l).keys = (tr.layer.entry l).attention.projected.map (·.key) ∧
    (kv.layers.entry l).values = (tr.layer.entry l).attention.projected.map (·.value)) ∧
  kv.pastOk = allConditionsHold s tr

end KVProve
