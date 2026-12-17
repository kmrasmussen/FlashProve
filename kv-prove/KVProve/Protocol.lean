import KVProve.Policy

/-!
# Incremental Multi-Turn Verifiable Inference Protocol Structs (`KVProve/Protocol.lean`)

Defines the protocol design space and live verifier state for Milestone 2 (zero Mathlib, zero
cryptography implementation details — those belong to Milestone 3's executable toy prover and
Milestone 4's formal soundness layer):

- `KVLayout`: per-turn append-only KV blocks vs. fixed-size paged KV blocks (`paged pageSize`).
- `KVOpeningMode`: unbatched `perBlock` ($O(t)$ openings) vs. `folded` ($O(1)$ batched proximity
  test across all past KV blocks).
- `WeightOpenMode`: `everyTurn` vs. `temporalBatch k` (amortizing FlashProve's Shared Chain
  weight-table opening across $k$ non-destructive turns before an irreversible action gate).
- `BlindingBudget`: tracks both FlashProve's Leaf-Table query budget (`688,127` batches/leaf
  in `docs/figures.tsv`) and per-block KV blinding/salting overhead.
- `KVBlockCommitment`: 32-byte Merkle root + salt digest + block geometry for one committed KV block.
- `InputReceipt` & `verifyReceipt`: pluggable external-input authentication interface.
- `SessionState`: non-recursive live verifier state carried from Turn `t - 1` to Turn `t`.
- `TurnProofShape`: structured byte-level breakdown of a Turn-`t` proof.
-/

namespace KVProve

/-- 32-byte cryptographic digest (BLAKE2b-256 in FlashProve). -/
abbrev Digest := ByteArray

/-- Zero-filled 32-byte digest placeholder for specifications and dry runs. -/
def Digest.zero : Digest := ByteArray.mk (Array.replicate 32 0)

/-- How incremental `(K, V)` cache entries are grouped into immutable Reed–Solomon + Merkle blocks.
    - `perTurn`: each turn commits its own block containing the turn's `c` new tokens.
    - `paged pageSize`: tokens are packed into fixed-size pages of `pageSize` tokens; a turn
      completes full pages and pads/seals any partial tail page for immediate live verification. -/
inductive KVLayout where
  | perTurn
  | paged (pageSize : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- How Turn `t`'s cross-turn attention sumcheck opens past committed KV blocks `1 .. t - 1`.
    - `perBlock`: open each past KV block independently (`O(t)` opening proof size).
    - `folded`: fold all past KV-block multilinear evaluation claims via a random linear
      combination into a single batched proximity test (`O(1)` opening proof size in `t`). -/
inductive KVOpeningMode where
  | perBlock
  | folded
  deriving Repr, DecidableEq, Inhabited

/-- How FlashProve's Shared Chain (weight-table opening) is scheduled across turns.
    - `everyTurn`: open the committed weight table on every turn (full immediate soundness).
    - `temporalBatch k`: on non-destructive turns `1 .. k - 1`, run only the First Chain
      (committing `newKVBlock` and recording weight claims `g^(t) * M * e^(t) = v^(t)`); on turn
      `k` (e.g. before an irreversible action gate), batch all `k` turns' weight claims into one
      Shared Chain weight-table opening. -/
inductive WeightOpenMode where
  | everyTurn
  | temporalBatch (k : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- Effective temporal batch factor `k ≥ 1`. -/
def WeightOpenMode.batchFactor : WeightOpenMode → Nat
  | .everyTurn => 1
  | .temporalBatch k => max 1 k

/-- Whether Turn `t` (0-indexed: `t = 0, 1, ...`) triggers a Shared Chain weight-table opening. -/
def WeightOpenMode.opensAtTurn (m : WeightOpenMode) (turnIndex : Nat) : Bool :=
  match m with
  | .everyTurn => true
  | .temporalBatch k =>
    let kEff := max 1 k
    (turnIndex + 1) % kEff == 0

/-! ## Modular ZK-Domain Prover Configuration Hooks (Milestone 3.05+)

Every mode below governs **strictly ZK-domain** commitment, batching, or opening choices with
zero change to `IntegerModel.Model` inference. Milestone 3.05 locks the Milestone 3b baseline
variants; Milestones 3.1a/b and 3.2 will plug in new variants without rewriting the baseline. -/

/-- How past committed KV blocks are organized across turns (ZK-domain only).
    - `uncompacted`: Milestone 3b baseline — every past turn retains its own Merkle root (`O(t)`
      active roots and `O(t)` Merkle paths per queried column).
    - Future (Milestone 3.1a): `lsmBinary` (binary LSM-tree compaction, `≤ ⌊log2 t⌋ + 1` roots). -/
inductive KVCompactionMode where
  | uncompacted
  | lsmBinary
  deriving Repr, DecidableEq, Inhabited

/-- Field representation of KV-block Merkle leaves (ZK-domain only).
    - `extE24`: Milestone 3b baseline — 24-byte cubic extension `OnBytes.E` elements per entry.
    - `baseF8`: Milestone 3.1 — 8-byte Goldilocks base field `OnBytes.F` (3× smaller). -/
inductive KVLeafEncoding where
  | extE24
  | baseF8
  deriving Repr, DecidableEq, Inhabited

/-- How per-layer linear projections (`Wq/Wk/Wv/Wo/W_gate/W_up/W_down`) are proved via Sumcheck
    (ZK-domain only).
    - `separate7`: Milestone 3b baseline — 7 separate `BatchMatMulProof`s per layer.
    - `rlcFused4`: Milestone 3.1 — RLC-fused `Wq/Wk/Wv` and `W_gate/W_up` (4 per layer). -/
inductive MatMulBatchMode where
  | separate7
  | rlcFused4
  deriving Repr, DecidableEq, Inhabited

/-- How multiple column openings in a Merkle tree are serialized and verified (ZK-domain only).
    - `individual`: Milestone 3b baseline — one independent `MerklePath` per queried column.
    - `multiproof`: Milestone 3.1 — deduplicated shared internal sibling hashes. -/
inductive MerkleOpenMode where
  | individual
  | multiproof
  deriving Repr, DecidableEq, Inhabited

/-- How intermediate layer activations are transmitted or committed in `TurnProof` (ZK-domain only).
    - `explicitInProof`: Milestone 3b baseline — intermediate matrices included in `TurnProof`.
    - `traceCommitted`: Milestone 3.2b — single per-turn rate-1/4 ZK-RS blinded Trace PCS root
      `C_trace^(t)` (0 bytes of clear intermediate activations, masked Sumcheck & committed LogUp). -/
inductive ActivationMode where
  | explicitInProof
  | traceCommitted
  deriving Repr, DecidableEq, Inhabited

/-- Modular ZK-domain prover/verifier configuration bundle (zero change to `IntegerModel.Model`). -/
structure ProverConfig where
  kvCompaction : KVCompactionMode := .uncompacted
  kvLeafEncoding : KVLeafEncoding := .extE24
  matmulBatch : MatMulBatchMode := .separate7
  merkleOpen : MerkleOpenMode := .individual
  activationMode : ActivationMode := .explicitInProof
  /-- Milestone 4.6: fold all `L` layers' masked Sumchecks via Fiat–Shamir RLC into ONE batched
      masked Sumcheck per turn (`L×` reduction in Sumcheck rounds & multi-GPU NVLink barriers). -/
  crossLayerBatchSumcheck : Bool := false
  /-- Milestone 4.6: collapse per-layer Trace PCS openings (`14L + 4`) into ONE cross-layer
      RLC-folded `TraceOpeningProof` against `C_trace^(t)` (`O(L log(Lcd)) → O(log(Lcd) + L)`). -/
  batchedCrossLayerTracePCS : Bool := false
  /-- Milestone 4.7a: explicit binary-LSM re-blinding on merges (`r_ℓ = 2^ℓ · q`, constant
      `O(1)` mask-to-data ratio `q / D0` for unbounded horizon `N → ∞`, eliminating static
      `(N_max - 1) · q` Turn-1 KV mask blowup). -/
  explicitLSMReblind : Bool := false
  /-- Milestone 4.7b: virtualize linear residual additions (`attnRes = x + attnAdd`,
      `layerOut = attnRes + ffnAdd`) and deduplicate `(K, V)` from `C_trace^(t)` by binding
      directly against `C_KV^(t)` (`newKVCommit`), saving `2 * width + 4 * keyValueWidth`
      committed trace elements per token per layer. -/
  virtualizeResidualsAndDedupKV : Bool := false
  /-- Milestone 4.8 Part B (100% Incremental-Specific): fold all `L` layers' past-KV openings
      (against `popcount(t)` active KV roots) and Turn-`t` `newKVCommit` cross-commit openings via
      Fiat–Shamir RLC into ONE cross-layer batched KV opening per active root
      (`Θ(L · log t · q · log d_kv) → O(log t · q · log d_kv + L · log t)`), collapsing `kvOpen`
      NVLink barriers `N · L → N` (`480 → 10` on Maverick 400B). -/
  crossLayerBatchKVOpen : Bool := false
  /-- Milestone 4.8 Part A (General ZK-IOP): eliminate legacy `nl = 2` byte-limb splitting and
      `xl = 5` `xs` residual limbs in favor of native-`F` single-limb range lookups backed by
      4 global cross-layer pooled LogUp tables (`R16, FC, FL, EX`), collapsing `6L–8L` per-layer
      LogUp RHS Sumchecks down to 4 global Sumchecks (`Θ(L · |T|) → O(|T|)`) and cutting
      `layerTraceElemsPerToken` by `~48%` (`1.92×–1.94×` smaller on top of M4.7b). -/
  nativeFSingleLimbAndGlobalLogUp : Bool := false
  deriving Repr, DecidableEq, Inhabited

/-- Locked Milestone 3b baseline configuration. -/
def ProverConfig.m3bBaseline : ProverConfig := {}

/-- Full Milestone 3.2b 3-pillar ZK-RS + LSM + F-native + RLC + Multiproof configuration. -/
def ProverConfig.m32FullZK : ProverConfig :=
  { kvCompaction := .lsmBinary
    kvLeafEncoding := .baseF8
    matmulBatch := .rlcFused4
    merkleOpen := .multiproof
    activationMode := .traceCommitted }

/-- Full Milestone 4.6 Flagship End-to-End configuration: M3.2b Full 3-Pillar ZK +
    Cross-Layer Batched Masked Sumchecks + Batched Cross-Layer Trace PCS Openings
    (strict every-turn, zero policy relaxation). -/
def ProverConfig.m46FullZK : ProverConfig :=
  { ProverConfig.m32FullZK with
    crossLayerBatchSumcheck := true
    batchedCrossLayerTracePCS := true }

/-- Full Milestone 4.7a Flagship Unbounded-Horizon configuration: M4.6 Full ZK +
    Explicit Binary-LSM Re-Blinding (`explicitLSMReblind = true`, `O(1)` mask ratio `q / D0`,
    `O(N q log N)` total mask work vs. static `Θ(N² q)`, unbounded `N → ∞`). -/
def ProverConfig.m47aFullZK : ProverConfig :=
  { ProverConfig.m46FullZK with
    explicitLSMReblind := true }

/-- Full Milestone 4.7b Flagship End-to-End configuration: M4.6 Full 3-Pillar ZK +
    Virtualized Residual Additions & `(K, V)` Trace Deduplication in `C_trace^(t)`
    (strict every-turn, zero policy relaxation). -/
def ProverConfig.m47bFullZK : ProverConfig :=
  { ProverConfig.m46FullZK with
    virtualizeResidualsAndDedupKV := true }

/-- Unified Milestone 4.7 Flagship End-to-End configuration: M4.6 Full 3-Pillar ZK +
    Explicit Binary-LSM Re-Blinding (`M4.7a`) + Virtualized Residuals & `(K, V)` Trace
    Deduplication (`M4.7b`). -/
def ProverConfig.m47FullZK : ProverConfig :=
  { ProverConfig.m47aFullZK with
    virtualizeResidualsAndDedupKV := true }

/-- Milestone 4.8a (100% Incremental-Specific Flagship): `m47FullZK` + Cross-Layer Batched
    Past-KV & New-KV Openings (`crossLayerBatchKVOpen := true`). -/
def ProverConfig.m48aKVBatch : ProverConfig :=
  { ProverConfig.m47FullZK with
    crossLayerBatchKVOpen := true }

/-- Milestone 4.8 Full Flagship End-to-End configuration: `m47FullZK` + Cross-Layer Batched
    KV Openings (100% Incremental-Specific) + Native-`F` Single-Limb Trace & Global 4-Table
    Cross-Layer LogUp Pooling (General ZK-IOP), strict every-turn, zero policy relaxation. -/
def ProverConfig.m48FullZK : ProverConfig :=
  { ProverConfig.m48aKVBatch with
    nativeFSingleLimbAndGlobalLogUp := true }

/-- Tracks both FlashProve's Leaf-Table query budget (`batches-per-leaf-table = 688,127` in
    `docs/figures.tsv`) and per-KV-block blinding/salting parameters for multi-turn weight hiding. -/
structure BlindingBudget where
  /-- Maximum batches one Leaf Table can serve before refresh (`688,127` in FlashProve). -/
  leafTableMaxBatches : Nat := 688127
  /-- Leaf-Table batches consumed so far in this session (or epoch). -/
  leafBatchesUsed : Nat := 0
  /-- Salt size in bytes per committed KV block (32 bytes for 256-bit salt). -/
  kvSaltBytes : Nat := 32
  /-- Random masking/blinding rows added per KV block to hide weights across queries.
      In FlashProve's hash-based PCS, `tau` random combinations plus `q` query openings
      require `O(tau + q)` blinding rows per committed matrix (default: `64` rows). -/
  kvMaskRowsPerBlock : Nat := 64
  /-- Reed–Solomon blowup factor (inverse rate `rho^-1`, typically `4` or `8`; default `4`). -/
  rsBlowup : Nat := 4
  deriving Repr, DecidableEq, Inhabited

/-- Default FlashProve blinding and Leaf-Table query budget. -/
def BlindingBudget.flashProveDefault : BlindingBudget := {}

/-- Remaining Leaf-Table batches before rotation is required. -/
def BlindingBudget.remainingLeafBatches (b : BlindingBudget) : Nat :=
  b.leafTableMaxBatches - b.leafBatchesUsed

/-- Whether the Leaf-Table query budget has not been exceeded. -/
def BlindingBudget.withinBudget (b : BlindingBudget) : Bool :=
  decide (b.leafBatchesUsed ≤ b.leafTableMaxBatches)

/-- Record `delta` additional Leaf-Table batch openings. -/
def BlindingBudget.consumeLeafBatches (b : BlindingBudget) (delta : Nat) : BlindingBudget :=
  { b with leafBatchesUsed := b.leafBatchesUsed + delta }

/-- Immutable commitment to one append-only `(K, V)` block covering `[startPos, startPos + tokenCount)`
    across all `numLayers` transformer layers. -/
structure KVBlockCommitment where
  /-- 32-byte BLAKE2b Merkle root of the RS-encoded, salted, blinded KV block. -/
  merkleRoot : Digest
  /-- 32-byte commitment to the per-block random blinding salt. -/
  saltDigest : Digest
  /-- Zero-based turn index that produced this block. -/
  turnIndex : Nat
  /-- Starting absolute token position in the session. -/
  startPos : Nat
  /-- Number of real (unpadded) tokens stored in this block. -/
  tokenCount : Nat
  /-- Number of padded + blinded rows committed in the RS matrix. -/
  committedRows : Nat
  /-- Number of transformer layers covered (`s.layers`). -/
  numLayers : Nat
  /-- Per-layer clamped K/V width (`s.keyValueWidth`). -/
  kvWidth : Nat
  /-- Layout mode under which this block was committed. -/
  layout : KVLayout
  deriving Inhabited

/-- Pluggable signed receipt authenticating an external input chunk `Turn.externalInput`
    (e.g., a signed tool output `Sign_{sk_tool}(turn_id, args_hash, result_bytes)`, checked
    outside the SNARK; omitted or trivially accepted for plain user chat). -/
structure InputReceipt where
  turnIndex : Nat
  argsHash : Digest
  resultHash : Digest
  signerId : String
  signature : Digest
  deriving Inhabited

/-- Pluggable verifier predicate for `InputReceipt` against the raw external input tokens. -/
abbrev ReceiptVerifier := InputReceipt → Array Nat → Bool

/-- Verify an optional `InputReceipt` using the configured `ReceiptVerifier`. -/
def verifyReceipt (verifier : ReceiptVerifier) (receipt : InputReceipt)
    (externalInput : Array Nat) : Bool :=
  verifier receipt externalInput

/-- Trivial verifier for plain user chat where external inputs do not require tool signatures. -/
def acceptAllReceipts : ReceiptVerifier := fun _ _ => true

/-- Live verifier state carried from Turn `t - 1` to Turn `t` without SNARK recursion.
    Only 32-byte roots, the Fiat–Shamir transcript seal, and block metadata cross turns. -/
structure SessionState where
  /-- 32-byte commitment root `C_M` to the static model weights (Anchor / Leaf table). -/
  weightCommitRoot : Digest
  /-- Number of turns verified so far. -/
  turnsVerified : Nat
  /-- Total prefix token length across verified turns (`pastLen`). -/
  totalTokens : Nat
  /-- Append-only list of committed past KV blocks `C_KV^(1) .. C_KV^(t-1)`. -/
  kvBlocks : Array KVBlockCommitment
  /-- 32-byte running Fiat–Shamir transcript seal chaining turn `t - 1` into turn `t`. -/
  transcriptSeal : Digest
  /-- Number of turns with buffered weight claims awaiting a Shared Chain opening
      (always `0` under `WeightOpenMode.everyTurn`). -/
  pendingWeightClaims : Nat
  /-- Query and blinding budget tracker. -/
  budget : BlindingBudget
  deriving Inhabited

/-- Initial live verifier state for a fresh session bound to `weightCommitRoot`. -/
def SessionState.init (weightCommitRoot : Digest)
    (budget : BlindingBudget := BlindingBudget.flashProveDefault) : SessionState :=
  { weightCommitRoot := weightCommitRoot
    turnsVerified := 0
    totalTokens := 0
    kvBlocks := #[]
    transcriptSeal := Digest.zero
    pendingWeightClaims := 0
    budget := budget }

/-- Compact verifier state size in bytes (weight root + seal + 32-byte Merkle root per KV block). -/
def SessionState.stateDigestBytes (st : SessionState) : Nat :=
  32 + 32 + 32 * st.kvBlocks.size

/-- Exact structural breakdown of a single Turn-`t` proof in bytes, mirroring FlashProve's
    `OnBytes/Params/ProofLayout.lean` (`head + first chain + shared chain + second chain`)
    extended with KV-block commitment and cross-turn KV opening components. -/
structure TurnProofShape where
  turnIndex : Nat
  chunkTokens : Nat
  pastTokens : Nat
  pastBlockCount : Nat
  kvLayout : KVLayout
  kvOpenMode : KVOpeningMode
  weightOpenMode : WeightOpenMode
  opensWeightsThisTurn : Bool
  /-- 12-byte FlashProve header (kind, version, stored-copy id). -/
  headerBytes : Nat
  /-- First chain: per-turn layer + lookup + smallness sub-proofs on `chunkTokens`. -/
  firstChainBytes : Nat
  /-- New KV-block commitment header (32B root + 32B salt + metadata). -/
  kvCommitBytes : Nat
  /-- Opening proofs for past KV blocks (`O(1)` under `folded`, `O(pastBlockCount)` under `perBlock`). -/
  kvOpeningBytes : Nat
  /-- Cross-turn attention sumcheck rounds (`Q^(t) K_{\le t-1}^T` and `E^(t) V_{\le t-1}`). -/
  crossAttnSumcheckBytes : Nat
  /-- Shared chain: weight-table opening (`0` on buffered non-destructive turns under `temporalBatch`). -/
  sharedChainBytes : Nat
  /-- Second chain: final proximity / smallness opening. -/
  secondChainBytes : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Total proof size in bytes for one turn. -/
def TurnProofShape.totalBytes (p : TurnProofShape) : Nat :=
  p.headerBytes + p.firstChainBytes + p.kvCommitBytes + p.kvOpeningBytes +
    p.crossAttnSumcheckBytes + p.sharedChainBytes + p.secondChainBytes

end KVProve
