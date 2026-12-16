import KVProve.KVCache

/-!
# Incremental Chunked & Multi-Turn Execution

Mirrors `IntegerModel.Model` line-for-line on a newly appended token chunk `newTokens`
starting at absolute RoPE position offset `pastLen = kv.len`, reading past clamped
keys and values from `KVCache` instead of recomputing past positions.
-/

namespace KVProve

open IntegerTransformer

/-- Causal attention of query head `h` at absolute position `pastLen + u` (`u < newProj.size`),
    reading past keys/values from `pastKV` for `j < pastLen` and from `newProj` for `j ≥ pastLen`. -/
def attendHeadKV (s : Settings) (p : LayerSettings) (tables : Tables)
    (pastKV : LayerKV) (newProj : Array Projections) (pastLen u h : Nat) : Head :=
  let dh := s.headDim
  let g := h / (s.queryHeads / s.keyValueHeads)
  let i := pastLen + u
  let keyAt (j : Nat) : IntegerVector :=
    if j < pastLen then pastKV.keys.entry j else (newProj.entry (j - pastLen)).key
  let valAt (j : Nat) : IntegerVector :=
    if j < pastLen then pastKV.values.entry j else (newProj.entry (j - pastLen)).value
  let scores := tabulate (i + 1) fun j =>
    sumOver dh fun c =>
      (newProj.entry u).query.entry (h * dh + c) * (keyAt j).entry (g * dh + c)
  let top := maxUpTo (fun j => scores.entry j) i
  let distances := scores.map fun sj => (top - sj) / 2 ^ p.softmaxShift
  let exponentials := distances.map fun (u : Int) =>
    if u < tables.exponential.size then tables.exponential.entry u.toNat else 0
  let total := sumOver (i + 1) fun j => exponentials.entry j
  let mix := tabulate dh fun c =>
    sumOver (i + 1) fun j => exponentials.entry j * (valAt j).entry (g * dh + c)
  let out := mix.map fun acc => (2 * acc + total) / (2 * total)
  { scores, top, distances, exponentials, total, mix, out }

/-- Layer attention on a new chunk `xNew` starting at absolute position `pastLen`,
    returning both the chunk's `Attention` trace and the newly produced `LayerKV` block. -/
def attentionChunk (s : Settings) (p : LayerSettings) (tables : Tables) (w : LayerWeights)
    (pastKV : LayerKV) (pastLen : Nat) (xNew : Matrix) : Attention × LayerKV :=
  let norm := xNew.map fun row => rmsNorm p.attentionBits p.attentionShift p.attentionEps row
  let projected := tabulate xNew.size fun u =>
    projections s p tables w (pastLen + u) (norm.entry u).out
  let heads := tabulate xNew.size fun u =>
    tabulate s.queryHeads fun h => attendHeadKV s p tables pastKV projected pastLen u h
  let mixed := tabulate xNew.size fun u =>
    tabulate s.queryWidth fun j =>
      ((heads.entry u).entry (j / s.headDim)).out.entry (j % s.headDim)
  let addition := mixed.map fun o =>
    (product o w.output s.width).map fun e => roundShift e p.outputShift
  let out := tabulate xNew.size fun u => addVectors (xNew.entry u) (addition.entry u)
  let newBlock : LayerKV :=
    { keys := projected.map (·.key)
      values := projected.map (·.value) }
  ({ norm, projected, heads, mixed, addition, out }, newBlock)

/-- Single transformer layer `l` evaluated incrementally on `xNew` starting at `pastLen`.
    Handles both dense and MoE (`s.isMixture l`) feed-forward blocks identically to `layer`. -/
def layerChunk (s : Settings) (tables : Tables) (weights : Weights)
    (pastKV : LayerKV) (pastLen l : Nat) (xNew : Matrix) : Layer × LayerKV :=
  let (attended, newBlock) :=
    attentionChunk s (s.perLayer.entry l) tables (weights.perLayer.entry l) pastKV pastLen xNew
  let fed := attended.out.map fun row =>
    feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l) (s.isMixture l) row
  ({ input := xNew, attention := attended, feedForward := fed, out := fed.map fun ff => ff.out },
    newBlock)

/-- First `n` transformer layers evaluated incrementally on `embNew`, accumulating both
    the per-layer chunk traces and the newly produced per-layer KV blocks. -/
def firstLayersChunk (s : Settings) (tables : Tables) (weights : Weights)
    (pastKV : KVCache) (embNew : Matrix) : Nat → Array Layer × Array LayerKV
  | 0 => (#[], #[])
  | l + 1 =>
    let (below, belowKV) := firstLayersChunk s tables weights pastKV embNew l
    let (lyr, blk) :=
      layerChunk s tables weights (pastKV.layers.entry l) pastKV.len l (streamAbove embNew below)
    (below.push lyr, belowKV.push blk)

/-- Evaluates all 8 range conditions strictly on the `m` positions of the new chunk. -/
def chunkConditionsHold (s : Settings) (chunkLayers : Array Layer)
    (chunkFinalNorm : Array Norm) (m : Nat) : Bool :=
  (List.range m).all fun u =>
    ((List.range s.layers).all fun l =>
      attentionOk (s.perLayer.entry l) (chunkLayers.entry l).attention u
      && feedForwardOk (s.perLayer.entry l) ((chunkLayers.entry l).feedForward.entry u))
    && normOk s.finalEps (chunkFinalNorm.entry u)

/-- Output of running one incremental chunk: greedy next token (if valid), updated KV cache,
    the newly appended KV block (for Merkle commitment in Milestone 2), and greedy choices
    at every position in the new chunk (for checked output spans). -/
structure ChunkResult where
  nextToken? : Option Nat
  nextKV : KVCache
  newKVBlock : KVCache
  allChoices : Array Nat
  allLogits : Matrix
  deriving Inhabited

/-- Execute a single incremental turn on `newTokens` given the previous `KVCache`. -/
def runChunk (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (newTokens : Array Nat) : ChunkResult :=
  let embNew := newTokens.map fun token => weights.embedding.entry token
  let (chunkLayers, newBlocks) := firstLayersChunk s tables weights kv embNew s.layers
  let lastNew := streamAbove embNew chunkLayers
  let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
  let logits := chunkFinalNorm.map fun norm => product norm.out weights.head s.vocabulary
  let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
  let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm newTokens.size
  let newKVBlock : KVCache :=
    { len := newTokens.size
      layers := newBlocks
      pastOk := chunkOk }
  let nextKV := KVCache.append kv newKVBlock chunkOk
  let valid :=
    wellFormed s tables weights
    && 0 < newTokens.size
    && nextKV.len ≤ s.positions
    && (newTokens.all fun token => token < s.vocabulary)
    && nextKV.pastOk
  let nextToken? := if valid then some (choices.entry (newTokens.size - 1)) else none
  { nextToken?, nextKV, newKVBlock, allChoices := choices, allLogits := logits }

/-- Helper loop for `runTurns`, threading the `KVCache` across turns. -/
def runTurnsLoop (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (acc : Array ChunkResult) : List (Array Nat) → Array ChunkResult
  | [] => acc
  | chunk :: rest =>
    let res := runChunk s tables weights kv chunk
    runTurnsLoop s tables weights res.nextKV (acc.push res) rest

/-- Run a sequence of turns incrementally from an empty KV cache. -/
def runTurns (s : Settings) (tables : Tables) (weights : Weights)
    (turns : List (Array Nat)) : Array ChunkResult :=
  runTurnsLoop s tables weights (KVCache.empty s.layers) #[] turns

/-- Flatten a list of turn chunks into a single prefix prompt array. -/
def flattenTurns : List (Array Nat) → Array Nat
  | [] => #[]
  | c :: cs => c ++ flattenTurns cs

end KVProve
