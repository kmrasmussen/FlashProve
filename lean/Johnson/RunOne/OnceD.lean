-- Copyright 2026 Anthropic PBC
-- SPDX-License-Identifier: Apache-2.0
/-
Johnson/RunOne/OnceD.lean: what the calls of a chain query share, at the data of a file's page
(`fillJ`, OnBytes/Maker/Page/Fill.lean), from ONE reading of the query's plain part, ALONG THE DATA;
and a round's need of blocks.

No soundness: a test. This module serves the runs of lean/Ask/; it states nothing on soundness.

It imports Johnson/RunOne/OnceCore.lean and Johnson/RunOne/PartD.lean alone: no runner and no log.
In a namespace of its own (`Johnson.RunOne.Lite`).

Main names.
  `partAtD`; `partAtD_eq`: `partAt` with `partOfD` in the place of `partOf`.
  `onceD`; `onceD_eq`: `onceD C D tF tJ t3 rd S q = onceJ (fillJ C D tF tJ t3 rd S) q`.
  `needAt`: a round's number of blocks by the format's own formula, and one more at a round with
    work; by the typed round; read off the data.
Limits. That `needAt` is what the wiring reads is not shown here. Nothing on soundness.

-/
import Johnson.RunOne.OnceCore
import Johnson.RunOne.PartD

set_option autoImplicit false

namespace Johnson.RunOne.Lite

open TypedOracleCompiler.Compile.Batch TypedOracleCompiler.Iop Rom
open _root_.Compile hiding ON
open _root_.Iop hiding BatchProtocol
open _root_.Run
open _root_.Run.PQ (CK)
open OnBytes OnBytes.Maker OnBytes.Maker.Page Johnson.RunOne

variable {I X : Type} {L : BatchProtocolWithLeafBody I X} {t : Tag} (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF)
  (tJ : TJ) (t3 : T3)
  (rd : PBt L t → Option (PlainPart (chainsOf C D tF tJ t3).sh (chainsOf C D tF tJ t3).ann))

/-- What a plain part of the interface's protocol is, through the read-back, read along the data. -/
def partAtD (z : PBt L t) : PartJ TF TJ T3 :=
  match rd z with
  | some w => partOfD C D tF tJ t3 w
  | none => .nothing

theorem partAtD_eq (z : PBt L t) : partAtD C D tF tJ t3 rd z = partAt C D tF tJ t3 rd z := by
  unfold partAtD partAt
  cases rd z with
  | none => rfl
  | some w => exact partOfD_eq C D tF tJ t3 w

/-- O(1) array-backed lookup equivalent to `rdAt D i`. -/
def rdAtArr (a1 a2 a3 : Array RDT) (i : ℕ) : Option RDT :=
  if i = 0 then none
  else if i ≤ a1.size then a1[i - 1]?
  else if i = a1.size + 1 then none
  else if i ≤ a1.size + 1 + a2.size then a2[i - (a1.size + 2)]?
  else if i = a1.size + a2.size + 2 then none
  else a3[i - (a1.size + a2.size + 3)]?

theorem rdAtArr_eq (D : WholeD) (i : ℕ) :
    rdAtArr D.ds₁.toArray D.ds₂.toArray D.ds₃.toArray i = rdAt D i := by
  unfold rdAtArr rdAt
  simp

/-- What the calls of a chain query share, at the data of `fillJ`: one reading, along the data. -/
def onceD (S : SilentJ X TF TJ T3) (q : FbIn 256 L t) : OnceJ :=
  onceFill D S (partAtD C D tF tJ t3 rd) q

/-- Pre-indexed O(1) version of `onceD` taking pre-built arrays `a1 a2 a3` for `D.ds₁/ds₂/ds₃`. -/
def onceDArr (S : SilentJ X TF TJ T3) (a1 a2 a3 : Array RDT) (q : FbIn 256 L t) : OnceJ :=
  let p := partAtD C D tF tJ t3 rd q.plain
  let msg : ByteArray := match p with
    | .row i' m _ => if i' = q.round then m (q.rt.map digToBytes) else ByteArray.empty
    | _ => ByteArray.empty
  let nonce : ℕ := match p with
    | .row i' _ n => if i' = q.round then n else 0
    | _ => 0
  let n₁ := a1.size
  let n₂ := a2.size
  let n₃ := a3.size
  match q.head with
  | .f1 cms x salt =>
    if q.round = 0 then
      .tail (firstCall S.lab₁ S.pd₁ (match p with
        | .front a => S.stm₁ cms x a
        | _ => ByteArray.empty) salt)
    else .nothing
  | .f2 none ρ =>
    if 1 ≤ q.round ∧ q.round ≤ n₁ then
      let d? := rdAtArr a1 a2 a3 q.round
      let k := (d?.map (·.kind.num)).getD 0
      let w := (d?.map (·.entry.work)).getD 0
      .row S.lab₁ q.round (bitsToBytes ρ) msg k w nonce w
    else if n₁ + n₂ + 2 + 1 ≤ q.round ∧ q.round ≤ n₁ + n₂ + 2 + n₃ then
      let d? := rdAtArr a1 a2 a3 q.round
      let k := (d?.map (·.kind.num)).getD 0
      let w := (d?.map (·.entry.work)).getD 0
      .row S.lab₃ (q.round - (n₁ + n₂ + 2)) (bitsToBytes ρ) msg k w nonce w
    else .nothing
  | .f2 (some _) _ => .nothing
  | .f4 cms rtreq =>
    if q.round = n₁ + 1 then
      .tail (firstCall S.lab₂ S.pd₂ (match p with
        | .join a => S.stm₂ cms rtreq a
        | _ => ByteArray.empty) (match p with
        | .join a => S.run₂ a
        | _ => []))
    else .nothing
  | .f5 ρ =>
    if n₁ + 1 + 1 ≤ q.round ∧ q.round ≤ n₁ + 1 + n₂ then
      let d? := rdAtArr a1 a2 a3 q.round
      let k := (d?.map (·.kind.num)).getD 0
      let w := (d?.map (·.entry.work)).getD 0
      .row S.lab₂ (q.round - (n₁ + 1)) (bitsToBytes ρ) msg k w nonce
        (if q.round = n₁ + 1 + n₂ then 1 else w)
    else .nothing
  | .f3 ρ0 c =>
    if q.round = n₁ + n₂ + 2 then
      .tail (firstCall S.lab₃ S.pd₃ (match p with
        | .seam a => S.stm₃ ρ0 c a
        | _ => ByteArray.empty) (match p with
        | .seam a => S.run₃ a
        | _ => []))
    else .nothing

theorem onceDArr_eq (S : SilentJ X TF TJ T3) (q : FbIn 256 L t) :
    onceDArr C D tF tJ t3 rd S D.ds₁.toArray D.ds₂.toArray D.ds₃.toArray q =
      onceD C D tF tJ t3 rd S q := by
  unfold onceDArr onceD onceFill onceP kindAt workAt
  dsimp only
  simp only [List.size_toArray, rdAtArr_eq]
  cases q.head <;> rfl

/-- **It is `onceJ` at `fillJ`.** -/
theorem onceD_eq (S : SilentJ X TF TJ T3) (q : FbIn 256 L t) :
    onceD C D tF tJ t3 rd S q = onceJ (fillJ C D tF tJ t3 rd S) q := by
  unfold onceD onceFill
  rw [partAtD_eq]
  exact onceFill_eq C D tF tJ t3 rd S q

/-- A round's number of blocks by the format's own formula, and one more where the round has work
(the typed block 0 is then the test's, and the draws' blocks follow it: `chalGrind`,
Iop/GrindWire.lean); by the typed round; 0 where no written round stands. -/
def needAt (D : WholeD) (i : ℕ) : ℕ :=
  ((rdAt D i).map fun d =>
    Fmt.blocksFor (Fmt.wordsAtMost d.entry d.kind) + (if d.entry.work = 0 then 0 else 1)).getD 0

/-- Pre-indexed O(1) version of `needAt` taking pre-built arrays `a1 a2 a3` for `D.ds₁/ds₂/ds₃`. -/
def needAtArr (a1 a2 a3 : Array RDT) (i : ℕ) : ℕ :=
  ((rdAtArr a1 a2 a3 i).map fun d =>
    Fmt.blocksFor (Fmt.wordsAtMost d.entry d.kind) + (if d.entry.work = 0 then 0 else 1)).getD 0

theorem needAtArr_eq (D : WholeD) (i : ℕ) :
    needAtArr D.ds₁.toArray D.ds₂.toArray D.ds₃.toArray i = needAt D i := by
  unfold needAtArr needAt
  rw [rdAtArr_eq]
end Johnson.RunOne.Lite

#print axioms Johnson.RunOne.Lite.partAtD_eq
#print axioms Johnson.RunOne.Lite.onceD_eq
