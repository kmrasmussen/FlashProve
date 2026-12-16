-- Copyright 2026 Anthropic PBC
-- SPDX-License-Identifier: Apache-2.0
--
/-
Johnson/PV/KitCore.lean: FOR Johnson/PV/KitArmsS.lean | KitArmsF.lean: what of verifyWholeX's
  arguments is typed over the kit, as one record (KitW C: chal · embS · embP · the proof string);
  carried along an equation of kits (KitW.to: the identity at a run); runW A … := verifyWholeX C … ;
**runW_kit : runW (A.to h) … = runW A …** (h : C' = C): by subst. In the manner of AskProof.lean's
  KitLets. General in the kit, the data, the interface, the tag.


-/
import OnBytes.Maker.LessWhole
import OnBytes.TypedOracleCompiler.Run.VerifyDetProofs
import OnBytes.Maker.CarrierTyping
import Run.ParserHashProofs

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace W4K
open OnBytes.Maker TypedOracleCompiler.Iop TypedOracleCompiler.Joined TypedOracleCompiler.Compile.Batch
    _root_.Compile.Joined
open _root_.Iop hiding BatchProtocol GrW WireRB RoundsQueryLayout ProtocolQueryLayout QueryLayout
open Rom _root_.Compile _root_.Run _root_.Run.PQ

variable (C : CK) (K : ℕ) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
  {I X : Type} (L : BatchProtocolWithLeafBody I X) {Xi : Type} (silent : Xi → TF → TJ → T3 → Bool)
  (run : Xi → View → View → View → Bool) (t : _root_.Compile.Tag)

/-- What of the verifier's arguments is typed over the kit. -/
structure KitW where
  chal : ∀ e k, (Fin K → Dig 256) → C.Ch e k
  eS : (p : OPos (chainsOf C D tF tJ t3).sh) → OSym (chainsOf C D tF tJ t3).sh p → Body L
  eP : PlainPart (chainsOf C D tF tJ t3).sh (chainsOf C D tF tJ t3).ann → PlainPart (shapeOf L t)
      (TypedOracleCompiler.Compile.Batch.annOf L t)
  π : OneProtocolProof 256 (wholeDesc C D tF tJ t3 silent run).batch

variable {C K D tF tJ t3 L silent run t}

/-- Carried along an equation of kits. -/
def KitW.to {C' : CK} : (h : C' = C) → KitW C K D tF tJ t3 L silent run t → KitW C' K D tF tJ t3 L
    silent run t
  | rfl, A => A

/-- The verifier of a whole file along the lists, at a kit and its record. -/
def runW (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X) (embE : SgX →
    Body L)
    (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves) (listed : List (oneExternalString (2 ^ D.a)
        SgX).Pos) :
    TypedOracleComputation 256 (K + 1) L Bool :=
  verifyWholeX C K A.chal D tF tJ t3 silent run sMT sFS t A.eS A.eP xin embE depthReq cms x A.π own
      listed

/-- **One value at two kits that are one.** -/
theorem runW_kit {C' : CK} (h : C' = C) (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ)
    (xin : Xi → Option X) (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own
        : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos) :
    runW (A.to h) sMT sFS xin embE depthReq cms x own listed = runW A sMT sFS xin embE depthReq cms
        x own listed := by
  subst h
  rfl


section DetFast

open _root_.Run (det_bind' det_pure')

variable {I X : Type} {lam K : ℕ} {L : BatchProtocolWithLeafBody I X}

/-- Direct deterministic evaluation of `chainBX` against oracle family `g` (zero `OComp.bind`). -/
def chainBXDet (g : Fam (typedOracleFamily lam K L)) (t : _root_.Compile.Tag)
    (cms : List (Dig lam)) (x : Option X) (salt : Bits) (rtreq : Dig lam) :
    (s : Shape) → (A : RoundSplits s) → WireSL lam K s →
    (PlainPart s A → PlainPart (shapeOf L t) (TypedOracleCompiler.Compile.Batch.annOf L t)) → ℕ →
    Phase lam → List (Dig lam) → Plains s →
    Option (Rho s × RootsOfChain lam s × Phase lam)
  | [], _, _, _, _, ph, _, _ => some ((), (), ph)
  | _ :: s, (a, A), (w, W), embP, i, ph, rts, (pl, pls) =>
      match actOf cms (x.map L.early) salt a.kind ph with
      | some (.one h true next) =>
          match takeRt w.depthJ.length rts with
          | some (rt, rts') =>
              let ans : (Fin K → Dig lam) × Dig lam :=
                g (TypedOracleCompiler.Compile.Batch.OracleName.fb t)
                  (⟨i, h.withLate (lateInstancePart L i x), rt,
                    embP (.inl (.inr (a.plain pl).2))⟩ : FbIn lam L t)
              (chainBXDet g t cms x salt rtreq s A W (fun z => embP (.inr z)) (i + 1)
                (next (List.ofFn ans.2)) rts' pls).map fun z =>
                ((w.chal ans.1, z.1), ((none, some rt), z.2.1), z.2.2)
          | none => none
      | some (.one h false next) =>
          match takeRt w.depth0.length rts with
          | some (rt, rts') =>
              let ans : (Fin K → Dig lam) × Dig lam :=
                g (TypedOracleCompiler.Compile.Batch.OracleName.fb t)
                  (⟨i, h, rt, embP (.inl (.inl (a.plain pl).1))⟩ : FbIn lam L t)
              (chainBXDet g t cms x salt rtreq s A W (fun z => embP (.inr z)) (i + 1)
                (next (List.ofFn ans.2)) rts' pls).map fun z =>
                ((w.chal ans.1, z.1), ((some rt, none), z.2.1), z.2.2)
          | none => none
      | some (.join ρ) =>
          match takeRt w.depthJ.length rts with
          | some (rtj, rts1) =>
              match takeRt w.depth0.length rts1 with
              | some (rt0, rts') =>
                  let c : Dig lam :=
                    g (TypedOracleCompiler.Compile.Batch.OracleName.g t)
                      (⟨i, ρ, rtj, embP (.inl (.inr (a.plain pl).2))⟩ : JoiningRoundQuery lam L t)
                  let ans : (Fin K → Dig lam) × Dig lam :=
                    g (TypedOracleCompiler.Compile.Batch.OracleName.fb t)
                      (⟨i, .f4 cms (List.ofFn rtreq), rt0,
                        embP (.inl (.inl (a.plain pl).1))⟩ : FbIn lam L t)
                  (chainBXDet g t cms x salt rtreq s A W (fun z => embP (.inr z)) (i + 1)
                    (.shr (List.ofFn ans.2) c) rts' pls).map fun z =>
                    ((w.chal ans.1, z.1), ((some rt0, some rtj), z.2.1), z.2.2)
              | none => none
          | none => none
      | none => none

theorem chainBXDet_eq (g : Fam (typedOracleFamily lam K L)) (t : _root_.Compile.Tag)
    (cms : List (Dig lam)) (x : Option X) (salt : Bits) (rtreq : Dig lam) :
    ∀ (s : Shape) (A : RoundSplits s) (W : WireSL lam K s)
      (embP : PlainPart s A → PlainPart (shapeOf L t) (TypedOracleCompiler.Compile.Batch.annOf L t))
      (i : ℕ) (ph : Phase lam) (rts : List (Dig lam)) (pls : Plains s),
      (chainBX t cms x salt rtreq s A W embP i ph rts pls).det g =
        chainBXDet g t cms x salt rtreq s A W embP i ph rts pls
  | [], _, _, _, _, _, _, _ => rfl
  | _ :: s, (a, A), (w, W), embP, i, ph, rts, (pl, pls) => by
      simp only [chainBX, chainBXDet]
      generalize actOf cms (x.map L.early) salt a.kind ph = act
      cases act with
      | none => rfl
      | some ac =>
        cases ac with
        | one h own next =>
          cases own with
          | true =>
            dsimp only
            generalize takeRt w.depthJ.length rts = tr
            cases tr with
            | none => rfl
            | some p =>
              simp only [det_bind', det_pure', TypedOracleCompiler.Run.det_askV, chainBXDet_eq g t cms x salt rtreq s A W]
          | false =>
            dsimp only
            generalize takeRt w.depth0.length rts = tr
            cases tr with
            | none => rfl
            | some p =>
              simp only [det_bind', det_pure', TypedOracleCompiler.Run.det_askV, chainBXDet_eq g t cms x salt rtreq s A W]
        | join ρ =>
          dsimp only
          generalize takeRt w.depthJ.length rts = tr
          cases tr with
          | none => rfl
          | some p =>
            dsimp only
            generalize takeRt w.depth0.length p.2 = tr2
            cases tr2 with
            | none => rfl
            | some p2 =>
              simp only [det_bind', det_pure', TypedOracleCompiler.Run.det_askV, chainBXDet_eq g t cms x salt rtreq s A W]

/-- Single-pass prefix/suffix split for pairing forests with their sibling slices in O(|s|). -/
def splitAtFastAux {α : Type} : ℕ → List α → List α → List α × List α
  | 0, xs, acc => (acc.reverse, xs)
  | _ + 1, [], acc => (acc.reverse, [])
  | n + 1, x :: xs, acc => splitAtFastAux n xs (x :: acc)

private theorem splitAtFastAux_eq {α : Type} :
    ∀ (n : ℕ) (xs acc : List α),
      splitAtFastAux n xs acc = (acc.reverse ++ xs.take n, xs.drop n)
  | 0, xs, acc => by simp [splitAtFastAux]
  | _ + 1, [], acc => by simp [splitAtFastAux]
  | n + 1, x :: xs, acc => by
    simp only [splitAtFastAux, splitAtFastAux_eq n xs (x :: acc), List.reverse_cons,
      List.append_assoc, List.singleton_append, List.take_succ_cons, List.drop_succ_cons]

/-- Pair each forest with its exact sibling digest slice in one linear pass. -/
def pairForests : List (Forest lam L) → List (Dig lam) → List (Forest lam L × List (Dig lam))
  | [], _ => []
  | F :: Fs, s =>
      let p := splitAtFastAux F.need s []
      (F, p.1) :: pairForests Fs p.2

private theorem runForestsF_eq_pairForests (g : Fam (typedOracleFamily lam K L)) :
    ∀ (Fs : List (Forest lam L)) (s : List (Dig lam)),
      TypedOracleCompiler.Run.runForestsF g Fs s = (pairForests Fs s).all fun p => TypedOracleCompiler.Run.runForestF g p.1 p.2
  | [], _ => rfl
  | F :: Fs, s => by
      simp only [TypedOracleCompiler.Run.runForestsF, pairForests, splitAtFastAux_eq, List.reverse_nil, List.nil_append,
        List.all_cons, runForestsF_eq_pairForests g Fs]

/-- Direct deterministic evaluation of `afterFX` (zero `OComp.bind`, O(|s|) forest pairing). -/
def afterFXDet (g : Fam (typedOracleFamily lam K L)) {Y : Type} {E : ExtSpec}
    (Q : BatchInteractiveOracleProof Y E) (sl : WireSL lam K Q.loc.shape) (wl : WireELess E)
    (depthReq : ℕ) (x : Y) (π : OneProtocolProof lam Q) (ρ : Rho Q.loc.shape)
    (rts : RootsOfChain lam Q.loc.shape) (ph : Phase lam) (Fs : List (Forest lam L))
    (s : List (Dig lam)) : Bool :=
  (pairForests Fs s).all (fun p => TypedOracleCompiler.Run.runForestF g p.1 p.2) &&
    TypedOracleCompiler.Run.reqPartF g depthReq π ph &&
    Q.loc.accept x (wl.build fun p => (π.ext p).map _root_.Compile.Opening.sym)
      (mkTrX Q.loc.shape Q.ann sl rts π.plains ρ π.opens)

theorem afterFXDet_eq (g : Fam (typedOracleFamily lam K L)) {Y : Type} {E : ExtSpec}
    (Q : BatchInteractiveOracleProof Y E) (sl : WireSL lam K Q.loc.shape) (wl : WireELess E)
    (depthReq : ℕ) (x : Y) (π : OneProtocolProof lam Q) (ρ : Rho Q.loc.shape)
    (rts : RootsOfChain lam Q.loc.shape) (ph : Phase lam) (Fs : List (Forest lam L))
    (s : List (Dig lam)) :
    (afterFX Q sl wl depthReq x π ρ rts ph Fs s).det g =
      afterFXDet g Q sl wl depthReq x π ρ rts ph Fs s := by
  unfold afterFX afterFXDet
  simp only [OComp.det_bind, det_pure', TypedOracleCompiler.Run.runForests_det, TypedOracleCompiler.Run.reqPart_det]
  rw [runForestsF_eq_pairForests]

/-- Direct deterministic + parallel evaluation of `afterBOX`. -/
def afterBOXDet (g : Fam (typedOracleFamily lam K L)) {Y : Type} {E : ExtSpec}
    (Q : BatchInteractiveOracleProof Y E) (sl : WireSL lam K Q.loc.shape) (wl : WireELess E)
    (nOpen maxDepth : ℕ)
    (embS : (p : OPos Q.loc.shape) → OSym Q.loc.shape p → Body L) (embE : E.Sym → Body L)
    (depthReq : ℕ) (cms : List (Dig lam)) (x : Y) (π : OneProtocolProof lam Q) (rd : Leaves)
    (rdE : List E.Pos) (ρ : Rho Q.loc.shape) (rts : RootsOfChain lam Q.loc.shape)
    (ph : Phase lam) : Bool :=
  match forestsOfX Q sl wl embS embE cms π rd rdE rts with
  | some Fs =>
      let flat := flatF Fs
      if flat.length ≤ nOpen ∧
          flat.all (fun c => c.wellFormed && decide (c.depth ≤ maxDepth)) then
        afterFXDet g Q sl wl depthReq x π ρ rts ph Fs (readsF Fs)
      else false
  | none => false

theorem afterBOXDet_eq (g : Fam (typedOracleFamily lam K L)) {Y : Type} {E : ExtSpec}
    (Q : BatchInteractiveOracleProof Y E) (sl : WireSL lam K Q.loc.shape) (wl : WireELess E)
    (nOpen maxDepth : ℕ)
    (embS : (p : OPos Q.loc.shape) → OSym Q.loc.shape p → Body L) (embE : E.Sym → Body L)
    (depthReq : ℕ) (cms : List (Dig lam)) (x : Y) (π : OneProtocolProof lam Q) (rd : Leaves)
    (rdE : List E.Pos) (ρ : Rho Q.loc.shape) (rts : RootsOfChain lam Q.loc.shape)
    (ph : Phase lam) :
    (afterBOX Q sl wl nOpen maxDepth embS embE depthReq cms x π rd rdE ρ rts ph).det g =
      afterBOXDet g Q sl wl nOpen maxDepth embS embE depthReq cms x π rd rdE ρ rts ph := by
  unfold afterBOX afterBOXDet
  cases forestsOfX Q sl wl embS embE cms π rd rdE rts with
  | none => rfl
  | some Fs =>
      dsimp only
      split
      · exact afterFXDet_eq g Q sl wl depthReq x π ρ rts ph Fs (readsF Fs)
      · rfl

/-- Direct deterministic + parallel evaluation of `verifyBSX` against oracle family `g`. -/
def verifyBSXDet (g : Fam (typedOracleFamily lam K L)) (sMT sFS : ℕ) (t : _root_.Compile.Tag)
    {Y : Type} {E : ExtSpec} (Q : BatchInteractiveOracleProof Y E)
    (sl : WireSL lam K Q.loc.shape) (wl : WireELess E) (nOpen maxDepth : ℕ)
    (embS : (p : OPos Q.loc.shape) → OSym Q.loc.shape p → Body L)
    (embP : PlainPart Q.loc.shape Q.ann →
      PlainPart (shapeOf L t) (TypedOracleCompiler.Compile.Batch.annOf L t))
    (xin : Y → Option X) (embE : E.Sym → Body L) (depthReq : ℕ) (cms : List (Dig lam)) (x : Y)
    (π : OneProtocolProof lam Q) (own : Leaves) (listed : List E.Pos)
    (mkRd : Y → Rho Q.loc.shape → Plains Q.loc.shape → Leaves)
    (mkRdE : Y → Rho Q.loc.shape → List E.Pos) : Bool :=
  match chainBXDet g t cms (xin x) π.salt π.rtreq Q.loc.shape Q.ann sl embP 0 .first π.roots
      π.plains with
  | none => false
  | some (ρ, rts, ph) =>
      let rd := mkRd x ρ (effPlains Q.loc.shape Q.ann rts π.plains)
      let rdE := mkRdE x ρ
      if strictBBX sMT sFS Q sl wl depthReq π own listed rd rdE rts ph then
        afterBOXDet g Q sl wl nOpen maxDepth embS embE depthReq cms x π rd rdE ρ rts ph
      else false

theorem verifyBSXDet_eq (g : Fam (typedOracleFamily lam K L)) (sMT sFS : ℕ) (t : _root_.Compile.Tag)
    {Y : Type} {E : ExtSpec} (Q : BatchInteractiveOracleProof Y E)
    (sl : WireSL lam K Q.loc.shape) (wl : WireELess E) (nOpen maxDepth : ℕ)
    (embS : (p : OPos Q.loc.shape) → OSym Q.loc.shape p → Body L)
    (embP : PlainPart Q.loc.shape Q.ann →
      PlainPart (shapeOf L t) (TypedOracleCompiler.Compile.Batch.annOf L t))
    (xin : Y → Option X) (embE : E.Sym → Body L) (depthReq : ℕ) (cms : List (Dig lam)) (x : Y)
    (π : OneProtocolProof lam Q) (own : Leaves) (listed : List E.Pos)
    (mkRd : Y → Rho Q.loc.shape → Plains Q.loc.shape → Leaves)
    (mkRdE : Y → Rho Q.loc.shape → List E.Pos) :
    (verifyBSX sMT sFS t Q sl wl nOpen maxDepth embS embP xin embE depthReq cms x π own listed
        mkRd mkRdE).det g =
      verifyBSXDet g sMT sFS t Q sl wl nOpen maxDepth embS embP xin embE depthReq cms x π own listed
        mkRd mkRdE := by
  unfold verifyBSX verifyBSXDet
  rw [OComp.det_bind, chainBXDet_eq]
  cases chainBXDet g t cms (xin x) π.salt π.rtreq Q.loc.shape Q.ann sl embP 0 .first π.roots
      π.plains with
  | none => rfl
  | some r =>
      rcases r with ⟨ρ, rts, ph⟩
      dsimp only
      split
      · exact afterBOXDet_eq g Q sl wl nOpen maxDepth embS embE depthReq cms x π _ _ ρ rts ph
      · rfl

end DetFast

/-- Direct deterministic + parallel evaluation of `runW` against oracle family `F`. -/
def runWDet (F : Fam (typedOracleFamily 256 (K + 1) L))
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos) : Bool :=
  verifyBSXDet F sMT sFS t (wholeDesc C D tF tJ t3 silent run).batch
    (lessWhole C K A.chal D tF tJ t3) (wlOne D.a) (nOpenW D) (maxDepthW D) A.eS A.eP xin embE
    depthReq cms x A.π own listed (fun _ ρ _ => rdWhole C D tF tJ t3 ρ)
    (fun _ ρ => rdEWhole C D tF tJ t3 ρ)

theorem runWDet_eq (F : Fam (typedOracleFamily 256 (K + 1) L))
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos) :
    runWDet F A sMT sFS xin embE depthReq cms x own listed =
      (runW A sMT sFS xin embE depthReq cms x own listed).det F :=
  (verifyBSXDet_eq F sMT sFS t (wholeDesc C D tF tJ t3 silent run).batch
    (lessWhole C K A.chal D tF tJ t3) (wlOne D.a) (nOpenW D) (maxDepthW D) A.eS A.eP xin embE
    depthReq cms x A.π own listed (fun _ ρ _ => rdWhole C D tF tJ t3 ρ)
    (fun _ ρ => rdEWhole C D tF tJ t3 ρ)).symm


section WholeOpensFast

/-- The canonical opening lookup built by `File.toBPrf` from `tabMap`. -/
def wholeOpens (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    (p : OPos (chainsOf C D tF tJ t3).sh) → Option (Opening 256 (OSym (chainsOf C D tF tJ t3).sh p)) :=
  opensApp (s := (chainsOf C D tF tJ t3).c₁)
    (u := (chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃)
    (behind tF (fun p => openAt C tabMap 0 D.ds₁ p))
    (opensApp (s := (chainsOf C D tF tJ t3).c₂) (u := (chainsOf C D tF tJ t3).c₃)
      (behind tJ (fun p => openAt C tabMap D.t₁ D.ds₂ p))
      (behind t3 (fun p => openAt C tabMap (D.t₁ + D.t₂) D.ds₃ p)))

/-- `File.toBPrfAt` always produces `π.opens = wholeOpens ... (tabMapOf (k.tabs D))`. -/
theorem toBPrfAt_opens {TF TJ T3 Xi : Type} {C : CK} {D : WholeD} {tF : TF} {tJ : TJ} {t3 : T3}
    {silent : Xi → TF → TJ → T3 → Bool} {run : Xi → View → View → View → Bool}
    {k : Carrier.File} {cfg : ByteArray} {s : OnBytes.Params.LinBindingShape}
    {pF : TF} {pJ : TJ} {p3 : T3} {π : OneProtocolProof 256 (wholeDesc C D tF tJ t3 silent run).batch}
    (h : k.toBPrfAt C D tF tJ t3 silent run cfg s pF pJ p3 = some π) :
    π.opens = wholeOpens C D tF tJ t3 (tabMapOf (k.tabs D)) := by
  unfold Carrier.File.toBPrfAt at h
  split at h
  · unfold Carrier.File.toBPrf at h
    split at h
    · cases h
      rfl
    · cases h
  · cases h

/-! ### Direct O(1)-per-round `strictSBX` over `wholeOpens` -/

def strictSBXAppULT {K : ℕ} (sMT : ℕ) (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    {u : Shape} (g : (p : OPos u) → Option (Opening 256 (OSym u p))) :
    (ds : List RDT) → ℕ → WireSL 256 K (uLT C ds ++ u) →
    RootsOfChain 256 (uLT C ds ++ u) → Leaves → Leaves → Bool
  | [], _, W, rts, own, rd => strictSBX sMT u W rts g own rd
  | d :: ds, tBase, (w, W), (rt, rts), own, rd =>
      let f0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      strictTreesL sMT w.posAt0 w.depth0 (rt.1.getD []) f0
        (rd.headD ([], [])).1 (own.headD ([], [])).1 &&
      strictTreesL sMT w.posAtJ w.depthJ (rt.2.getD []) f0
        (rd.headD ([], [])).2 (own.headD ([], [])).2 &&
      strictSBXAppULT sMT C tabMap g ds (tBase + d.trees.length) W rts own.tail rd.tail

private theorem strictSBXAppULT_eq {K : ℕ} (sMT : ℕ) (C : CK)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    {u : Shape} (g : (p : OPos u) → Option (Opening 256 (OSym u p))) :
    ∀ (ds : List RDT) (tBase : ℕ) (W : WireSL 256 K (uLT C ds ++ u))
      (rts : RootsOfChain 256 (uLT C ds ++ u)) (own rd : Leaves),
      strictSBX sMT (uLT C ds ++ u) W rts (opensApp (openAt C tabMap tBase ds) g) own rd =
        strictSBXAppULT sMT C tabMap g ds tBase W rts own rd
  | [], _, _, _, _, _ => rfl
  | d :: ds, tBase, (w, W), (rt, rts), own, rd => by
      simp only [uLT, TypedOracleCompiler.Run.PQ.uL, List.map_cons, List.cons_append, strictSBX, strictSBXAppULT]
      congr 1
      exact strictSBXAppULT_eq sMT C tabMap g ds (tBase + d.trees.length) W rts own.tail rd.tail

def strictSBXULT {K : ℕ} (sMT : ℕ) (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    (ds : List RDT) → ℕ → WireSL 256 K (uLT C ds) →
    RootsOfChain 256 (uLT C ds) → Leaves → Leaves → Bool
  | [], _, _, _, _, _ => true
  | d :: ds, tBase, (w, W), (rt, rts), own, rd =>
      let f0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      strictTreesL sMT w.posAt0 w.depth0 (rt.1.getD []) f0
        (rd.headD ([], [])).1 (own.headD ([], [])).1 &&
      strictTreesL sMT w.posAtJ w.depthJ (rt.2.getD []) f0
        (rd.headD ([], [])).2 (own.headD ([], [])).2 &&
      strictSBXULT sMT C tabMap ds (tBase + d.trees.length) W rts own.tail rd.tail

private theorem strictSBXULT_eq {K : ℕ} (sMT : ℕ) (C : CK)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    ∀ (ds : List RDT) (tBase : ℕ) (W : WireSL 256 K (uLT C ds))
      (rts : RootsOfChain 256 (uLT C ds)) (own rd : Leaves),
      strictSBX sMT (uLT C ds) W rts (openAt C tabMap tBase ds) own rd =
        strictSBXULT sMT C tabMap ds tBase W rts own rd
  | [], _, _, _, _, _ => rfl
  | d :: ds, tBase, (w, W), (rt, rts), own, rd => by
      simp only [uLT, TypedOracleCompiler.Run.PQ.uL, List.map_cons, strictSBX, strictSBXULT]
      congr 1
      exact strictSBXULT_eq sMT C tabMap ds (tBase + d.trees.length) W rts own.tail rd.tail

def strictSBXWhole {K : ℕ} (sMT : ℕ) (C : CK) (D : WholeD) {TF TJ T3 : Type}
    (tF : TF) (tJ : TJ) (t3 : T3) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh) (own rd : Leaves) : Bool :=
  let (wF, W1) := W
  let (rtF, rts1) := rts
  strictTreesL sMT wF.posAt0 wF.depth0 (rtF.1.getD []) (fun e => Empty.elim e)
    (rd.headD ([], [])).1 (own.headD ([], [])).1 &&
  strictTreesL sMT wF.posAtJ wF.depthJ (rtF.2.getD []) (fun e => Empty.elim e)
    (rd.headD ([], [])).2 (own.headD ([], [])).2 &&
  strictSBXAppULT sMT C tabMap
    (u := (chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃)
    (opensApp (s := (chainsOf C D tF tJ t3).c₂) (u := (chainsOf C D tF tJ t3).c₃)
      (behind tJ (fun p => openAt C tabMap D.t₁ D.ds₂ p))
      (behind t3 (fun p => openAt C tabMap (D.t₁ + D.t₂) D.ds₃ p)))
    D.ds₁ 0 W1 rts1 own.tail rd.tail

-- Even better: avoid calling `strictSBX` on `c₂ ++ c₃` at the end of `ds₁`!
def strictSBXAppULTCont {K : ℕ} (sMT : ℕ) (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    {u : Shape} (cont : WireSL 256 K u → RootsOfChain 256 u → Leaves → Leaves → Bool) :
    (ds : List RDT) → ℕ → WireSL 256 K (uLT C ds ++ u) →
    RootsOfChain 256 (uLT C ds ++ u) → Leaves → Leaves → Bool
  | [], _, W, rts, own, rd => cont W rts own rd
  | d :: ds, tBase, (w, W), (rt, rts), own, rd =>
      let f0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      strictTreesL sMT w.posAt0 w.depth0 (rt.1.getD []) f0
        (rd.headD ([], [])).1 (own.headD ([], [])).1 &&
      strictTreesL sMT w.posAtJ w.depthJ (rt.2.getD []) f0
        (rd.headD ([], [])).2 (own.headD ([], [])).2 &&
      strictSBXAppULTCont sMT C tabMap cont ds (tBase + d.trees.length) W rts own.tail rd.tail

private theorem strictSBXAppULTCont_eq {K : ℕ} (sMT : ℕ) (C : CK)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    {u : Shape} (g : (p : OPos u) → Option (Opening 256 (OSym u p)))
    (cont : WireSL 256 K u → RootsOfChain 256 u → Leaves → Leaves → Bool)
    (hcont : ∀ W rts own rd, strictSBX sMT u W rts g own rd = cont W rts own rd) :
    ∀ (ds : List RDT) (tBase : ℕ) (W : WireSL 256 K (uLT C ds ++ u))
      (rts : RootsOfChain 256 (uLT C ds ++ u)) (own rd : Leaves),
      strictSBX sMT (uLT C ds ++ u) W rts (opensApp (openAt C tabMap tBase ds) g) own rd =
        strictSBXAppULTCont sMT C tabMap cont ds tBase W rts own rd
  | [], _, W, rts, own, rd => hcont W rts own rd
  | d :: ds, tBase, (w, W), (rt, rts), own, rd => by
      simp only [uLT, TypedOracleCompiler.Run.PQ.uL, List.map_cons, List.cons_append, strictSBX, strictSBXAppULTCont]
      congr 1
      exact strictSBXAppULTCont_eq sMT C tabMap g cont hcont ds (tBase + d.trees.length) W rts
        own.tail rd.tail

def strictSBXWhole3 {K : ℕ} (sMT : ℕ) (C : CK) (D : WholeD) {TF TJ T3 : Type}
    (tF : TF) (tJ : TJ) (t3 : T3) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh) (own rd : Leaves) : Bool :=
  let cont3 : WireSL 256 K (chainsOf C D tF tJ t3).c₃ →
      RootsOfChain 256 (chainsOf C D tF tJ t3).c₃ → Leaves → Leaves → Bool :=
    fun (w3, W3) (rt3, rts3) o3 r3 =>
      strictTreesL sMT w3.posAt0 w3.depth0 (rt3.1.getD []) (fun e => Empty.elim e)
        (r3.headD ([], [])).1 (o3.headD ([], [])).1 &&
      strictTreesL sMT w3.posAtJ w3.depthJ (rt3.2.getD []) (fun e => Empty.elim e)
        (r3.headD ([], [])).2 (o3.headD ([], [])).2 &&
      strictSBXULT sMT C tabMap D.ds₃ (D.t₁ + D.t₂) W3 rts3 o3.tail r3.tail
  let cont2 : WireSL 256 K ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) →
      RootsOfChain 256 ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) →
      Leaves → Leaves → Bool :=
    fun (wJ, W2) (rtJ, rts2) o2 r2 =>
      strictTreesL sMT wJ.posAt0 wJ.depth0 (rtJ.1.getD []) (fun e => Empty.elim e)
        (r2.headD ([], [])).1 (o2.headD ([], [])).1 &&
      strictTreesL sMT wJ.posAtJ wJ.depthJ (rtJ.2.getD []) (fun e => Empty.elim e)
        (r2.headD ([], [])).2 (o2.headD ([], [])).2 &&
      strictSBXAppULTCont sMT C tabMap cont3 D.ds₂ D.t₁ W2 rts2 o2.tail r2.tail
  let (wF, W1) := W
  let (rtF, rts1) := rts
  strictTreesL sMT wF.posAt0 wF.depth0 (rtF.1.getD []) (fun e => Empty.elim e)
    (rd.headD ([], [])).1 (own.headD ([], [])).1 &&
  strictTreesL sMT wF.posAtJ wF.depthJ (rtF.2.getD []) (fun e => Empty.elim e)
    (rd.headD ([], [])).2 (own.headD ([], [])).2 &&
  strictSBXAppULTCont sMT C tabMap cont2 D.ds₁ 0 W1 rts1 own.tail rd.tail

theorem strictSBXWhole3_eq {K : ℕ} (sMT : ℕ) (C : CK) (D : WholeD) {TF TJ T3 : Type}
    (tF : TF) (tJ : TJ) (t3 : T3) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh) (own rd : Leaves) :
    strictSBX sMT (chainsOf C D tF tJ t3).sh W rts (wholeOpens C D tF tJ t3 tabMap) own rd =
      strictSBXWhole3 sMT C D tF tJ t3 tabMap W rts own rd := by
  rcases W with ⟨wF, W1⟩
  rcases rts with ⟨rtF, rts1⟩
  unfold strictSBXWhole3
  dsimp only
  show (strictTreesL sMT wF.posAt0 wF.depth0 (rtF.1.getD []) (fun e => Empty.elim e)
      (rd.headD ([], [])).1 (own.headD ([], [])).1 &&
    strictTreesL sMT wF.posAtJ wF.depthJ (rtF.2.getD []) (fun e => Empty.elim e)
      (rd.headD ([], [])).2 (own.headD ([], [])).2 &&
    strictSBX sMT (uLT C D.ds₁ ++ ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃)) W1 rts1
      (opensApp (openAt C tabMap 0 D.ds₁)
        (opensApp (s := (chainsOf C D tF tJ t3).c₂) (u := (chainsOf C D tF tJ t3).c₃)
          (behind tJ (fun p => openAt C tabMap D.t₁ D.ds₂ p))
          (behind t3 (fun p => openAt C tabMap (D.t₁ + D.t₂) D.ds₃ p))))
      own.tail rd.tail) = _
  congr 1
  apply strictSBXAppULTCont_eq
  intro ⟨wJ, W2⟩ ⟨rtJ, rts2⟩ o2 r2
  dsimp only
  show (strictTreesL sMT wJ.posAt0 wJ.depth0 (rtJ.1.getD []) (fun e => Empty.elim e)
      (r2.headD ([], [])).1 (o2.headD ([], [])).1 &&
    strictTreesL sMT wJ.posAtJ wJ.depthJ (rtJ.2.getD []) (fun e => Empty.elim e)
      (r2.headD ([], [])).2 (o2.headD ([], [])).2 &&
    strictSBX sMT (uLT C D.ds₂ ++ (chainsOf C D tF tJ t3).c₃) W2 rts2
      (opensApp (openAt C tabMap D.t₁ D.ds₂)
        (behind t3 (fun p => openAt C tabMap (D.t₁ + D.t₂) D.ds₃ p)))
      o2.tail r2.tail) = _
  congr 1
  apply strictSBXAppULTCont_eq
  intro ⟨w3, W3⟩ ⟨rt3, rts3⟩ o3 r3
  dsimp only
  show (strictTreesL sMT w3.posAt0 w3.depth0 (rt3.1.getD []) (fun e => Empty.elim e)
      (r3.headD ([], [])).1 (o3.headD ([], [])).1 &&
    strictTreesL sMT w3.posAtJ w3.depthJ (rt3.2.getD []) (fun e => Empty.elim e)
      (r3.headD ([], [])).2 (o3.headD ([], [])).2 &&
    strictSBX sMT (uLT C D.ds₃) W3 rts3 (openAt C tabMap (D.t₁ + D.t₂) D.ds₃) o3.tail r3.tail) = _
  congr 1
  exact strictSBXULT_eq sMT C tabMap D.ds₃ (D.t₁ + D.t₂) W3 rts3 o3.tail r3.tail

private theorem forestsBX_ext {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    {s : Shape} {W : WireSL 256 K s} {emb : (p : OPos s) → OSym s p → Body L}
    {rts : RootsOfChain 256 s} {f g : (p : OPos s) → Option (Opening 256 (OSym s p))} {rd : Leaves}
    (h : ∀ p, f p = g p) : forestsBX s W emb rts f rd = forestsBX s W emb rts g rd := by
  rw [funext h]

private theorem mkTrX_ext {K : ℕ} {s : Shape} {A : RoundSplits s} {W : WireSL 256 K s}
    {rts : RootsOfChain 256 s} {pls : Plains s} {ρ : Rho s}
    {f g : (p : OPos s) → Option (Opening 256 (OSym s p))}
    (h : ∀ p, f p = g p) : mkTrX s A W rts pls ρ f = mkTrX s A W rts pls ρ g := by
  rw [funext h]

/-! ### Direct O(1)-per-round `forestsBX` over `wholeOpens` -/

private def mergeForests {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    {r : Round} (w : WireRL 256 K r)
    (a b : Option (List (ℕ × Dig 256 × List (Check 256 L))))
    (c : Option (List (Forest 256 L))) : Option (List (Forest 256 L)) :=
  match a, b, c with
  | some a, some b, some c => some (forestsT w.pr0 a ++ (forestsT w.prJ b ++ c))
  | _, _, _ => none

private theorem forestsBX_cons_eq {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    {r : Round} {s : Shape} (w : WireRL 256 K r) (W : WireSL 256 K s)
    (emb : (p : OPos (r :: s)) → OSym (r :: s) p → Body L)
    (rt : RtC 256 × RtC 256) (rts : RootsOfChain 256 s)
    (op : (p : OPos (r :: s)) → Option (Opening 256 (OSym (r :: s) p))) (rd : Leaves)
    {op0 : (p : r.Pos) → Option (Opening 256 (r.Sym p))}
    {c : Option (List (Forest 256 L))}
    (h0 : (fun p => op (.inl p)) = op0)
    (hc : forestsBX s W (fun p => emb (.inr p)) rts (fun p => op (.inr p)) rd.tail = c) :
    forestsBX (r :: s) (w, W) emb (rt, rts) op rd =
    mergeForests w
      (checksTreesL w.posAt0 (fun p => emb (.inl p)) op0 0 w.depth0 (rt.1.getD []) (rd.headD ([], [])).1)
      (checksTreesL w.posAtJ (fun p => emb (.inl p)) op0 0 w.depthJ (rt.2.getD []) (rd.headD ([], [])).2)
      c := by
  subst h0; subst hc
  dsimp only [forestsBX, mergeForests]
  cases checksTreesL w.posAt0 (fun p => emb (.inl p)) (fun p => op (.inl p)) 0 w.depth0 (rt.1.getD []) (rd.headD ([], [])).1 <;>
  cases checksTreesL w.posAtJ (fun p => emb (.inl p)) (fun p => op (.inl p)) 0 w.depthJ (rt.2.getD []) (rd.headD ([], [])).2 <;>
  cases forestsBX s W (fun p => emb (.inr p)) rts (fun p => op (.inr p)) rd.tail <;> rfl

def forestsBXULT {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    (ds : List RDT) → ℕ → WireSL 256 K (uLT C ds) →
    ((p : OPos (uLT C ds)) → OSym (uLT C ds) p → Body L) →
    RootsOfChain 256 (uLT C ds) → Leaves → Option (List (Forest 256 L))
  | [], _, _, _, _, _ => some []
  | d :: ds, tBase, (w, W), emb, (rt, rts), rd =>
      let op0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      mergeForests w
        (checksTreesL w.posAt0 (fun p => emb (.inl p)) op0 0 w.depth0 (rt.1.getD []) (rd.headD ([], [])).1)
        (checksTreesL w.posAtJ (fun p => emb (.inl p)) op0 0 w.depthJ (rt.2.getD []) (rd.headD ([], [])).2)
        (forestsBXULT C tabMap ds (tBase + d.trees.length) W (fun p => emb (.inr p)) rts rd.tail)

theorem forestsBXULT_eq {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    ∀ (ds : List RDT) (tBase : ℕ) (W : WireSL 256 K (uLT C ds))
      (emb : (p : OPos (uLT C ds)) → OSym (uLT C ds) p → Body L)
      (rts : RootsOfChain 256 (uLT C ds)) (rd : Leaves),
      forestsBX (uLT C ds) W emb rts (openAt C tabMap tBase ds) rd =
        forestsBXULT C tabMap ds tBase W emb rts rd
  | [], _, _, _, _, _ => rfl
  | d :: ds, tBase, (w, W), emb, (rt, rts), rd =>
      forestsBX_cons_eq w W emb rt rts (openAt C tabMap tBase (d :: ds)) rd rfl
        ((forestsBX_ext (s := uLT C ds) (g := openAt C tabMap (tBase + d.trees.length) ds)
            (fun _ => rfl)).trans
          (forestsBXULT_eq (L := L) C tabMap ds (tBase + d.trees.length) W
            (fun p => emb (.inr p)) rts rd.tail))

def forestsBXAppULTCont {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) {u : Shape}
    (cont : WireSL 256 K u → ((p : OPos u) → OSym u p → Body L) →
      RootsOfChain 256 u → Leaves → Option (List (Forest 256 L))) :
    (ds : List RDT) → ℕ → WireSL 256 K (uLT C ds ++ u) →
    ((p : OPos (uLT C ds ++ u)) → OSym (uLT C ds ++ u) p → Body L) →
    RootsOfChain 256 (uLT C ds ++ u) → Leaves → Option (List (Forest 256 L))
  | [], _, W, emb, rts, rd => cont W emb rts rd
  | d :: ds, tBase, (w, W), emb, (rt, rts), rd =>
      let op0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      mergeForests w
        (checksTreesL w.posAt0 (fun p => emb (.inl p)) op0 0 w.depth0 (rt.1.getD []) (rd.headD ([], [])).1)
        (checksTreesL w.posAtJ (fun p => emb (.inl p)) op0 0 w.depthJ (rt.2.getD []) (rd.headD ([], [])).2)
        (forestsBXAppULTCont C tabMap cont ds (tBase + d.trees.length) W (fun p => emb (.inr p)) rts rd.tail)

theorem forestsBXAppULTCont_eq {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) {u : Shape}
    (g : (p : OPos u) → Option (Opening 256 (OSym u p)))
    (cont : WireSL 256 K u → ((p : OPos u) → OSym u p → Body L) →
      RootsOfChain 256 u → Leaves → Option (List (Forest 256 L)))
    (hcont : ∀ W emb rts rd, forestsBX u W emb rts g rd = cont W emb rts rd) :
    ∀ (ds : List RDT) (tBase : ℕ) (W : WireSL 256 K (uLT C ds ++ u))
      (emb : (p : OPos (uLT C ds ++ u)) → OSym (uLT C ds ++ u) p → Body L)
      (rts : RootsOfChain 256 (uLT C ds ++ u)) (rd : Leaves),
      forestsBX (uLT C ds ++ u) W emb rts (opensApp (openAt C tabMap tBase ds) g) rd =
        forestsBXAppULTCont C tabMap cont ds tBase W emb rts rd
  | [], _, W, emb, rts, rd => hcont W emb rts rd
  | d :: ds, tBase, (w, W), emb, (rt, rts), rd =>
      forestsBX_cons_eq w W emb rt rts (opensApp (openAt C tabMap tBase (d :: ds)) g) rd rfl
        ((forestsBX_ext (s := uLT C ds ++ u) (g := opensApp (openAt C tabMap (tBase + d.trees.length) ds) g)
            (fun _ => rfl)).trans
          (forestsBXAppULTCont_eq (L := L) C tabMap g cont hcont ds (tBase + d.trees.length) W
            (fun p => emb (.inr p)) rts rd.tail))

private def forestsBXWhole3Cont3 {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).c₃)
    (emb : (p : OPos (chainsOf C D tF tJ t3).c₃) → OSym (chainsOf C D tF tJ t3).c₃ p → Body L)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).c₃) (rd : Leaves) :
    Option (List (Forest 256 L)) :=
  let (w3, W3) := W
  let (rt3, rts3) := rts
  mergeForests w3
    (checksTreesL w3.posAt0 (fun p => emb (.inl p)) (fun e => Empty.elim e) 0 w3.depth0 (rt3.1.getD []) (rd.headD ([], [])).1)
    (checksTreesL w3.posAtJ (fun p => emb (.inl p)) (fun e => Empty.elim e) 0 w3.depthJ (rt3.2.getD []) (rd.headD ([], [])).2)
    (forestsBXULT C tabMap D.ds₃ (D.t₁ + D.t₂) W3 (fun p => emb (.inr p)) rts3 rd.tail)

private def forestsBXWhole3Cont2 {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).shJ)
    (emb : (p : OPos (chainsOf C D tF tJ t3).shJ) → OSym (chainsOf C D tF tJ t3).shJ p → Body L)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).shJ) (rd : Leaves) :
    Option (List (Forest 256 L)) :=
  let (wJ, W2) := W
  let (rtJ, rts2) := rts
  mergeForests wJ
    (checksTreesL wJ.posAt0 (fun p => emb (.inl p)) (fun e => Empty.elim e) 0 wJ.depth0 (rtJ.1.getD []) (rd.headD ([], [])).1)
    (checksTreesL wJ.posAtJ (fun p => emb (.inl p)) (fun e => Empty.elim e) 0 wJ.depthJ (rtJ.2.getD []) (rd.headD ([], [])).2)
    (forestsBXAppULTCont C tabMap (forestsBXWhole3Cont3 C D tF tJ t3 tabMap) D.ds₂ D.t₁
      W2 (fun p => emb (.inr p)) rts2 rd.tail)

def forestsBXWhole3 {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (emb : (p : OPos (chainsOf C D tF tJ t3).sh) → OSym (chainsOf C D tF tJ t3).sh p → Body L)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh) (rd : Leaves) :
    Option (List (Forest 256 L)) :=
  let (wF, W1) := W
  let (rtF, rts1) := rts
  mergeForests wF
    (checksTreesL wF.posAt0 (fun p => emb (.inl p)) (fun e => Empty.elim e) 0 wF.depth0 (rtF.1.getD []) (rd.headD ([], [])).1)
    (checksTreesL wF.posAtJ (fun p => emb (.inl p)) (fun e => Empty.elim e) 0 wF.depthJ (rtF.2.getD []) (rd.headD ([], [])).2)
    (forestsBXAppULTCont C tabMap (forestsBXWhole3Cont2 C D tF tJ t3 tabMap) D.ds₁ 0
      W1 (fun p => emb (.inr p)) rts1 rd.tail)

theorem forestsBXWhole3_eq {I X : Type} {K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (emb : (p : OPos (chainsOf C D tF tJ t3).sh) → OSym (chainsOf C D tF tJ t3).sh p → Body L)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh) (rd : Leaves) :
    forestsBX (chainsOf C D tF tJ t3).sh W emb rts (wholeOpens C D tF tJ t3 tabMap) rd =
      forestsBXWhole3 C D tF tJ t3 tabMap W emb rts rd := by
  rcases W with ⟨wF, W1⟩
  rcases rts with ⟨rtF, rts1⟩
  refine forestsBX_cons_eq wF W1 emb rtF rts1 (wholeOpens C D tF tJ t3 tabMap) rd (funext fun e => Empty.elim e) ?_
  refine (forestsBX_ext (s := uLT C D.ds₁ ++ (chainsOf C D tF tJ t3).shJ)
    (g := opensApp (openAt C tabMap 0 D.ds₁)
      (opensApp (s := (chainsOf C D tF tJ t3).c₂) (u := (chainsOf C D tF tJ t3).c₃)
        (behind tJ (fun p => openAt C tabMap D.t₁ D.ds₂ p))
        (behind t3 (fun p => openAt C tabMap (D.t₁ + D.t₂) D.ds₃ p)))) (fun _ => rfl)).trans ?_
  apply forestsBXAppULTCont_eq
  intro ⟨wJ, W2⟩ emb2 ⟨rtJ, rts2⟩ r2
  refine forestsBX_cons_eq wJ W2 emb2 rtJ rts2 _ r2 (funext fun e => Empty.elim e) ?_
  refine (forestsBX_ext (s := uLT C D.ds₂ ++ (chainsOf C D tF tJ t3).c₃)
    (g := opensApp (openAt C tabMap D.t₁ D.ds₂)
      (behind t3 (fun p => openAt C tabMap (D.t₁ + D.t₂) D.ds₃ p))) (fun _ => rfl)).trans ?_
  apply forestsBXAppULTCont_eq
  intro ⟨w3, W3⟩ emb3 ⟨rt3, rts3⟩ r3
  refine forestsBX_cons_eq w3 W3 emb3 rt3 rts3 _ r3 (funext fun e => Empty.elim e) ?_
  refine (forestsBX_ext (s := uLT C D.ds₃) (g := openAt C tabMap (D.t₁ + D.t₂) D.ds₃) (fun _ => rfl)).trans ?_
  exact forestsBXULT_eq (L := L) C tabMap D.ds₃ (D.t₁ + D.t₂) W3 (fun p => emb3 (.inr p)) rts3 r3.tail

/-! ### Direct O(1)-per-round `mkTrX` over `wholeOpens` -/

def mkTrXULT {K : ℕ} (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    (ds : List RDT) → ℕ → (A : RoundSplits (uLT C ds)) → WireSL 256 K (uLT C ds) →
    RootsOfChain 256 (uLT C ds) → Plains (uLT C ds) → Rho (uLT C ds) → Tr (uLT C ds)
  | [], _, _, _, _, _, _ => ()
  | d :: ds, tBase, (a, A), (w, W), (rt, rts), (pl, pls), (c, ρ) =>
      let f0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      ((w.ofSyms fun p => match rootAtX a w rt p, f0 p with
          | true, some op => op.sym
          | _, _ => w.zero p, effPlain a rt pl), c,
        mkTrXULT C tabMap ds (tBase + d.trees.length) A W rts pls ρ)

private theorem mkTrXULT_eq {K : ℕ} (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    ∀ (ds : List RDT) (tBase : ℕ) (A : RoundSplits (uLT C ds)) (W : WireSL 256 K (uLT C ds))
      (rts : RootsOfChain 256 (uLT C ds)) (pls : Plains (uLT C ds)) (ρ : Rho (uLT C ds)),
      mkTrX (uLT C ds) A W rts pls ρ (openAt C tabMap tBase ds) =
        mkTrXULT C tabMap ds tBase A W rts pls ρ
  | [], _, _, _, _, _, _ => rfl
  | d :: ds, tBase, (a, A), (w, W), (rt, rts), (pl, pls), (c, ρ) => by
      have ih := mkTrXULT_eq C tabMap ds (tBase + d.trees.length) A W rts pls ρ
      simp only [mkTrXULT]
      rw [← ih, ← mkTrX_ext (s := uLT C ds) (f := fun p => openAt C tabMap tBase (d :: ds) (.inr p)) (g := openAt C tabMap (tBase + d.trees.length) ds) (fun _ => rfl)]
      simp only [uLT, toRDs, TypedOracleCompiler.Run.PQ.uL, List.map_cons, mkTrX]; refine Prod.ext (Prod.ext (congrArg w.ofSyms (funext fun p => ?_)) rfl) rfl; cases rootAtX a w rt p <;> cases openAt C tabMap tBase (d :: ds) (.inl p) <;> rfl

def mkTrXAppULTCont {K : ℕ} (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) {u : Shape}
    (cont : (A : RoundSplits u) → WireSL 256 K u → RootsOfChain 256 u → Plains u → Rho u → Tr u) :
    (ds : List RDT) → ℕ → (A : RoundSplits (uLT C ds ++ u)) → WireSL 256 K (uLT C ds ++ u) →
    RootsOfChain 256 (uLT C ds ++ u) → Plains (uLT C ds ++ u) → Rho (uLT C ds ++ u) →
    Tr (uLT C ds ++ u)
  | [], _, A, W, rts, pls, ρ => cont A W rts pls ρ
  | d :: ds, tBase, (a, A), (w, W), (rt, rts), (pl, pls), (c, ρ) =>
      let f0 := fun p => openAt C tabMap tBase (d :: ds) (.inl p)
      ((w.ofSyms fun p => match rootAtX a w rt p, f0 p with
          | true, some op => op.sym
          | _, _ => w.zero p, effPlain a rt pl), c,
        mkTrXAppULTCont C tabMap cont ds (tBase + d.trees.length) A W rts pls ρ)

private theorem mkTrXAppULTCont_eq {K : ℕ} (C : CK) (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    {u : Shape} (g : (p : OPos u) → Option (Opening 256 (OSym u p)))
    (cont : (A : RoundSplits u) → WireSL 256 K u → RootsOfChain 256 u → Plains u → Rho u → Tr u)
    (hcont : ∀ A W rts pls ρ, mkTrX u A W rts pls ρ g = cont A W rts pls ρ) :
    ∀ (ds : List RDT) (tBase : ℕ) (A : RoundSplits (uLT C ds ++ u))
      (W : WireSL 256 K (uLT C ds ++ u)) (rts : RootsOfChain 256 (uLT C ds ++ u))
      (pls : Plains (uLT C ds ++ u)) (ρ : Rho (uLT C ds ++ u)),
      mkTrX (uLT C ds ++ u) A W rts pls ρ (opensApp (openAt C tabMap tBase ds) g) =
        mkTrXAppULTCont C tabMap cont ds tBase A W rts pls ρ
  | [], _, A, W, rts, pls, ρ => hcont A W rts pls ρ
  | d :: ds, tBase, (a, A), (w, W), (rt, rts), (pl, pls), (c, ρ) => by
      have ih := mkTrXAppULTCont_eq C tabMap g cont hcont ds (tBase + d.trees.length) A W rts pls ρ
      simp only [mkTrXAppULTCont]
      rw [← ih, ← mkTrX_ext (s := uLT C ds ++ u) (f := fun p => opensApp (openAt C tabMap tBase (d :: ds)) g (.inr p)) (g := opensApp (openAt C tabMap (tBase + d.trees.length) ds) g) (fun _ => rfl)]
      simp only [uLT, toRDs, TypedOracleCompiler.Run.PQ.uL, List.map_cons, List.cons_append, mkTrX, opensApp]; refine Prod.ext (Prod.ext (congrArg w.ofSyms (funext fun p => ?_)) rfl) rfl; cases rootAtX a w rt p <;> cases openAt C tabMap tBase (d :: ds) (.inl p) <;> rfl

def mkTrXWhole3 {K : ℕ} (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (A : RoundSplits (chainsOf C D tF tJ t3).sh)
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh)
    (pls : Plains (chainsOf C D tF tJ t3).sh)
    (ρ : Rho (chainsOf C D tF tJ t3).sh) : Tr (chainsOf C D tF tJ t3).sh :=
  let cont3 : (A3 : RoundSplits (chainsOf C D tF tJ t3).c₃) →
      WireSL 256 K (chainsOf C D tF tJ t3).c₃ →
      RootsOfChain 256 (chainsOf C D tF tJ t3).c₃ →
      Plains (chainsOf C D tF tJ t3).c₃ → Rho (chainsOf C D tF tJ t3).c₃ →
      Tr (chainsOf C D tF tJ t3).c₃ :=
    fun (a3, A3) (w3, W3) (rt3, rts3) (pl3, pls3) (c3, ρ3) =>
      ((w3.ofSyms fun p => p.elim, effPlain a3 rt3 pl3), c3,
        mkTrXULT C tabMap D.ds₃ (D.t₁ + D.t₂) A3 W3 rts3 pls3 ρ3)
  let cont2 : (A2 : RoundSplits ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃)) →
      WireSL 256 K ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) →
      RootsOfChain 256 ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) →
      Plains ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) →
      Rho ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) →
      Tr ((chainsOf C D tF tJ t3).c₂ ++ (chainsOf C D tF tJ t3).c₃) :=
    fun (aJ, A2) (wJ, W2) (rtJ, rts2) (plJ, pls2) (cJ, ρ2) =>
      ((wJ.ofSyms fun p => p.elim, effPlain aJ rtJ plJ), cJ,
        mkTrXAppULTCont C tabMap cont3 D.ds₂ D.t₁ A2 W2 rts2 pls2 ρ2)
  let (aF, A1) := A
  let (wF, W1) := W
  let (rtF, rts1) := rts
  let (plF, pls1) := pls
  let (cF, ρ1) := ρ
  ((wF.ofSyms fun p => p.elim, effPlain aF rtF plF), cF,
    mkTrXAppULTCont C tabMap cont2 D.ds₁ 0 A1 W1 rts1 pls1 ρ1)

theorem mkTrXWhole3_eq {K : ℕ} (C : CK) (D : WholeD) {TF TJ T3 : Type} (tF : TF) (tJ : TJ) (t3 : T3)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (A : RoundSplits (chainsOf C D tF tJ t3).sh)
    (W : WireSL 256 K (chainsOf C D tF tJ t3).sh)
    (rts : RootsOfChain 256 (chainsOf C D tF tJ t3).sh)
    (pls : Plains (chainsOf C D tF tJ t3).sh)
    (ρ : Rho (chainsOf C D tF tJ t3).sh) :
    mkTrX (chainsOf C D tF tJ t3).sh A W rts pls ρ (wholeOpens C D tF tJ t3 tabMap) =
      mkTrXWhole3 C D tF tJ t3 tabMap A W rts pls ρ := by
  rcases A with ⟨aF, A1⟩
  rcases W with ⟨wF, W1⟩
  rcases rts with ⟨rtF, rts1⟩
  rcases pls with ⟨plF, pls1⟩
  rcases ρ with ⟨cF, ρ1⟩
  unfold mkTrXWhole3
  dsimp only
  refine Prod.ext (Prod.ext (congrArg wF.ofSyms (funext fun p => p.elim)) rfl) (Prod.ext rfl ?_)
  apply mkTrXAppULTCont_eq
  intro ⟨aJ, A2⟩ ⟨wJ, W2⟩ ⟨rtJ, rts2⟩ ⟨plJ, pls2⟩ ⟨cJ, ρ2⟩
  dsimp only
  refine Prod.ext (Prod.ext (congrArg wJ.ofSyms (funext fun p => p.elim)) rfl) (Prod.ext rfl ?_)
  apply mkTrXAppULTCont_eq
  intro ⟨a3, A3⟩ ⟨w3, W3⟩ ⟨rt3, rts3⟩ ⟨pl3, pls3⟩ ⟨c3, ρ3⟩
  dsimp only
  refine Prod.ext (Prod.ext (congrArg w3.ofSyms (funext fun p => p.elim)) rfl) (Prod.ext rfl ?_)
  exact mkTrXULT_eq C tabMap D.ds₃ (D.t₁ + D.t₂) A3 W3 rts3 pls3 ρ3

/-- Direct O(1)-per-round deterministic evaluation of `runW` using pre-built `tabMap`. -/
def runWDetTab (F : Fam (typedOracleFamily 256 (K + 1) L))
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) : Bool :=
  let Q := (wholeDesc C D tF tJ t3 silent run).batch
  let sl := lessWhole C K A.chal D tF tJ t3
  let wl := wlOne D.a
  let π := A.π
  match chainBXDet F t cms (xin x) π.salt π.rtreq Q.loc.shape Q.ann sl A.eP 0 .first π.roots
      π.plains with
  | none => false
  | some (ρ, rts, ph) =>
      let rd := rdWhole C D tF tJ t3 ρ
      let rdE := rdEWhole C D tF tJ t3 ρ
      haveI := wl.dec
      if decide (π.salt.length = sFS) && decide (π.roots.length ≤ RootsOfChain.count Q.loc.shape rts) &&
          strictSBXWhole3 sMT C D tF tJ t3 tabMap sl rts own rd &&
          strictExtL sMT (fun p => rdE.contains p) π.ext listed &&
          decide (π.slot < 2 ^ depthReq) && (ph.slotVal.isSome || π.path.isEmpty) &&
          (ph.slotVal.isSome || π.rsalt.isEmpty) then
        match forestsBXWhole3 C D tF tJ t3 tabMap sl A.eS rts rd,
          forestExtL wl embE cms π.ext rdE with
        | some a, some b =>
            let Fs := a ++ b
            let flat := flatF Fs
            if flat.length ≤ nOpenW D ∧
                flat.all (fun c => c.wellFormed && decide (c.depth ≤ maxDepthW D)) then
              (pairForests Fs (readsF Fs)).all (fun p => TypedOracleCompiler.Run.runForestF F p.1 p.2) &&
                TypedOracleCompiler.Run.reqPartF F depthReq π ph &&
                Q.loc.accept x (wl.build fun p => (π.ext p).map _root_.Compile.Opening.sym)
                  (mkTrXWhole3 C D tF tJ t3 tabMap Q.ann sl rts π.plains ρ)
            else false
        | _, _ => false
      else false

theorem runWDetTab_kit {C' : CK} (h : C' = C) (F : Fam (typedOracleFamily 256 (K + 1) L))
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    runWDetTab F (A.to h) sMT sFS xin embE depthReq cms x own listed tabMap =
      runWDetTab F A sMT sFS xin embE depthReq cms x own listed tabMap := by
  subst h
  rfl

theorem runWDetTab_eq (F : Fam (typedOracleFamily 256 (K + 1) L))
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (hOpens : A.π.opens = wholeOpens C D tF tJ t3 tabMap) :
    runWDetTab F A sMT sFS xin embE depthReq cms x own listed tabMap =
      (runW A sMT sFS xin embE depthReq cms x own listed).det F := by
  rw [← runWDet_eq]
  unfold runWDetTab runWDet verifyBSXDet strictBBX afterBOXDet forestsOfX afterFXDet
  dsimp only
  cases chainBXDet F t cms (xin x) A.π.salt A.π.rtreq (wholeDesc C D tF tJ t3 silent run).batch.loc.shape
      (wholeDesc C D tF tJ t3 silent run).batch.ann (lessWhole C K A.chal D tF tJ t3) A.eP 0 .first
      A.π.roots A.π.plains with
  | none => rfl
  | some r =>
      rcases r with ⟨ρ, rts, ph⟩
      dsimp only
      rw [hOpens, strictSBXWhole3_eq]
      split
      · rw [forestsBXWhole3_eq]
        cases forestsBXWhole3 C D tF tJ t3 tabMap (lessWhole C K A.chal D tF tJ t3) A.eS rts
            (rdWhole C D tF tJ t3 ρ) with
        | none => rfl
        | some a =>
            cases forestExtL (wlOne D.a) embE cms A.π.ext (rdEWhole C D tF tJ t3 ρ) with
            | none => rfl
            | some b =>
                dsimp only
                split
                · rw [mkTrXWhole3_eq]
                · rfl
      · rfl


/-! ### Byte-level Merkle forest verification (zero `List.ofFn` / `packExactBytes` / `Dig` closures) -/

/-- Pack a `Dig 256` directly into a 32-byte `ByteArray` without intermediate `List Bool`. -/
def digToBytesDirect (d : Dig 256) : ByteArray :=
  ⟨Array.ofFn fun (k : Fin 32) =>
    _root_.Run.pack8
      (d ⟨8 * k.val + 0, by omega⟩) (d ⟨8 * k.val + 1, by omega⟩)
      (d ⟨8 * k.val + 2, by omega⟩) (d ⟨8 * k.val + 3, by omega⟩)
      (d ⟨8 * k.val + 4, by omega⟩) (d ⟨8 * k.val + 5, by omega⟩)
      (d ⟨8 * k.val + 6, by omega⟩) (d ⟨8 * k.val + 7, by omega⟩)⟩

private theorem bitAt_pack8 (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) (r : ℕ) :
    r < 8 →
    ((_root_.Run.pack8 b0 b1 b2 b3 b4 b5 b6 b7 >>> UInt8.ofNat r) &&& 1 == 1) =
      match r with
      | 0 => b0 | 1 => b1 | 2 => b2 | 3 => b3
      | 4 => b4 | 5 => b5 | 6 => b6 | _ => b7 := by
  intro hr
  have hr' : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 ∨ r = 4 ∨ r = 5 ∨ r = 6 ∨ r = 7 := by omega
  rcases hr' with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;>
    cases b4 <;> cases b5 <;> cases b6 <;> cases b7 <;> rfl

theorem size_digToBytesDirect (d : Dig 256) : (digToBytesDirect d).size = 32 := by
  simp [digToBytesDirect, ByteArray.size]

private theorem getElem_mk_byteArray (a : Array UInt8) (i : ℕ) (h : i < (ByteArray.mk a).size) :
    (ByteArray.mk a)[i]'h = a[i]'h := rfl

theorem bytesToDig_digToBytesDirect (d : Dig 256) :
    _root_.Run.bytesToDig (digToBytesDirect d) = d := by
  funext ⟨i, hi⟩
  unfold _root_.Run.bytesToDig _root_.Fmt.bitAt _root_.Fmt.byteAt digToBytesDirect
  have hdiv : i / 8 < 32 := by omega
  have hmod : i % 8 < 8 := by omega
  have hsz : i / 8 < (ByteArray.mk (Array.ofFn fun (k : Fin 32) =>
      _root_.Run.pack8
        (d ⟨8 * k.val + 0, by omega⟩) (d ⟨8 * k.val + 1, by omega⟩)
        (d ⟨8 * k.val + 2, by omega⟩) (d ⟨8 * k.val + 3, by omega⟩)
        (d ⟨8 * k.val + 4, by omega⟩) (d ⟨8 * k.val + 5, by omega⟩)
        (d ⟨8 * k.val + 6, by omega⟩) (d ⟨8 * k.val + 7, by omega⟩))).size := by
    simp [ByteArray.size, hdiv]
  rw [dif_pos hsz, getElem_mk_byteArray, Array.getElem_ofFn, bitAt_pack8 _ _ _ _ _ _ _ _ (i % 8) hmod]
  have hmod' : i % 8 = 0 ∨ i % 8 = 1 ∨ i % 8 = 2 ∨ i % 8 = 3 ∨
               i % 8 = 4 ∨ i % 8 = 5 ∨ i % 8 = 6 ∨ i % 8 = 7 := by omega
  rcases hmod' with h | h | h | h | h | h | h | h <;>
    rw [h] <;> exact congrArg d (Fin.ext (by dsimp only; omega))

theorem digToBytesDirect_eq (d : Dig 256) : digToBytesDirect d = _root_.Run.digToBytes d := by
  rw [← _root_.Run.digToBytes_bytesToDig (digToBytesDirect d) (size_digToBytesDirect d),
    bytesToDig_digToBytesDirect]

/-- Normalize any `ByteArray` to 32 bytes preserving `bytesToDig` (no-op when size = 32). -/
@[inline] def norm32 (b : ByteArray) : ByteArray :=
  if b.size == 32 then b else digToBytesDirect (_root_.Run.bytesToDig b)

theorem size_norm32 (b : ByteArray) : (norm32 b).size = 32 := by
  unfold norm32
  split
  · next h => exact beq_iff_eq.mp h
  · exact size_digToBytesDirect _

theorem bytesToDig_norm32 (b : ByteArray) :
    _root_.Run.bytesToDig (norm32 b) = _root_.Run.bytesToDig b := by
  unfold norm32
  split
  · rfl
  · exact bytesToDig_digToBytesDirect _

/-- Hash two 32-byte child digests directly as bytes (normalizing size to 32 for total soundness). -/
@[inline] def nodeBytes (hdr : ByteArray) (O : ByteArray → ByteArray) (a b : ByteArray) : ByteArray :=
  norm32 (O (hdr ++ norm32 a ++ norm32 b))

private theorem bytesToDig_default :
    _root_.Run.bytesToDig (default : ByteArray) = (default : Dig 256) := by
  funext ⟨i, hi⟩
  unfold _root_.Run.bytesToDig _root_.Fmt.bitAt _root_.Fmt.byteAt
  have h0 : (default : ByteArray).size = 0 := rfl
  simp only [h0, Nat.not_lt_zero, dite_false]
  have hmod : i % 8 = 0 ∨ i % 8 = 1 ∨ i % 8 = 2 ∨ i % 8 = 3 ∨
              i % 8 = 4 ∨ i % 8 = 5 ∨ i % 8 = 6 ∨ i % 8 = 7 := by omega
  rcases hmod with h | h | h | h | h | h | h | h <;> simp only [h] <;> rfl

private theorem stepF_bytes_eq (g : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (hNode : ∀ a b : Dig 256,
      g TypedOracleCompiler.Compile.Batch.OracleName.node (List.ofFn a, List.ofFn b) =
        _root_.Run.bytesToDig (O (hdr ++ _root_.Run.digToBytes a ++ _root_.Run.digToBytes b)))
    (js : List ℕ) :
    ∀ (vs ss : List ByteArray),
      Octopus.stepF (TypedOracleCompiler.Run.nodeF g) js (vs.map _root_.Run.bytesToDig)
          (ss.map _root_.Run.bytesToDig) =
        (Octopus.stepF (nodeBytes hdr O) js vs ss).map _root_.Run.bytesToDig := by
  have hN : ∀ a b : ByteArray,
      TypedOracleCompiler.Run.nodeF g (_root_.Run.bytesToDig a) (_root_.Run.bytesToDig b) =
        _root_.Run.bytesToDig (nodeBytes hdr O a b) := by
    intro a b
    unfold TypedOracleCompiler.Run.nodeF nodeBytes
    rw [hNode, ← bytesToDig_norm32 a, ← bytesToDig_norm32 b,
      _root_.Run.digToBytes_bytesToDig (norm32 a) (size_norm32 a),
      _root_.Run.digToBytes_bytesToDig (norm32 b) (size_norm32 b),
      bytesToDig_norm32]
  have hHead : ∀ l : List ByteArray,
      (l.map _root_.Run.bytesToDig).headD default = _root_.Run.bytesToDig (l.headD default) := by
    intro l; cases l with
    | nil => exact bytesToDig_default.symm
    | cons _ _ => rfl
  have hLone : ∀ (i : ℕ) (a b : ByteArray),
      Octopus.lone (M := Id) (TypedOracleCompiler.Run.nodeF g) i
          (_root_.Run.bytesToDig a) (_root_.Run.bytesToDig b) =
        _root_.Run.bytesToDig (Octopus.lone (M := Id) (nodeBytes hdr O) i a b) := by
    intro i a b
    unfold Octopus.lone
    split <;> exact hN _ _
  match js with
  | [] => intro _ _; rfl
  | [i] =>
    intro vs ss
    show [Octopus.lone (M := Id) (TypedOracleCompiler.Run.nodeF g) i
        ((vs.map _root_.Run.bytesToDig).headD default)
        ((ss.map _root_.Run.bytesToDig).headD default)] =
      [_root_.Run.bytesToDig (Octopus.lone (M := Id) (nodeBytes hdr O) i
        (vs.headD default) (ss.headD default))]
    rw [hHead vs, hHead ss, hLone]
    rfl
  | i :: j :: l =>
    intro vs ss
    simp only [Octopus.stepF, Octopus.stepC]
    split
    · show TypedOracleCompiler.Run.nodeF g ((vs.map _root_.Run.bytesToDig).headD default)
            ((vs.map _root_.Run.bytesToDig).tail.headD default) ::
          Octopus.stepF (TypedOracleCompiler.Run.nodeF g) l
            (vs.map _root_.Run.bytesToDig).tail.tail (ss.map _root_.Run.bytesToDig) =
        _root_.Run.bytesToDig (nodeBytes hdr O (vs.headD default) (vs.tail.headD default)) ::
          (Octopus.stepF (nodeBytes hdr O) l vs.tail.tail ss).map _root_.Run.bytesToDig
      rw [← List.map_tail, ← List.map_tail, hHead vs, hHead vs.tail, hN,
        stepF_bytes_eq g hdr O hNode l vs.tail.tail ss]
    · show Octopus.lone (M := Id) (TypedOracleCompiler.Run.nodeF g) i
            ((vs.map _root_.Run.bytesToDig).headD default)
            ((ss.map _root_.Run.bytesToDig).headD default) ::
          Octopus.stepF (TypedOracleCompiler.Run.nodeF g) (j :: l)
            (vs.map _root_.Run.bytesToDig).tail (ss.map _root_.Run.bytesToDig).tail =
        _root_.Run.bytesToDig (Octopus.lone (M := Id) (nodeBytes hdr O) i
            (vs.headD default) (ss.headD default)) ::
          (Octopus.stepF (nodeBytes hdr O) (j :: l) vs.tail ss.tail).map _root_.Run.bytesToDig
      rw [← List.map_tail, ← List.map_tail, hHead vs, hHead ss, hLone]
      congr 1
      exact stepF_bytes_eq g hdr O hNode (j :: l) vs.tail ss.tail
termination_by js.length

private theorem octF_bytes_eq (g : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (hNode : ∀ a b : Dig 256,
      g TypedOracleCompiler.Compile.Batch.OracleName.node (List.ofFn a, List.ofFn b) =
        _root_.Run.bytesToDig (O (hdr ++ _root_.Run.digToBytes a ++ _root_.Run.digToBytes b))) :
    ∀ (d : ℕ) (js : List ℕ) (vs ss : List ByteArray),
      Octopus.octF (TypedOracleCompiler.Run.nodeF g) d js (vs.map _root_.Run.bytesToDig)
          (ss.map _root_.Run.bytesToDig) =
        (Octopus.octF (nodeBytes hdr O) d js vs ss).map _root_.Run.bytesToDig
  | 0, _, _, _ => rfl
  | d + 1, js, vs, ss => by
    show Octopus.octF (TypedOracleCompiler.Run.nodeF g) d (Octopus.up js)
        (Octopus.stepF (TypedOracleCompiler.Run.nodeF g) js (vs.map _root_.Run.bytesToDig)
          (ss.map _root_.Run.bytesToDig))
        ((ss.map _root_.Run.bytesToDig).drop (Octopus.need1 js)) =
      (Octopus.octF (nodeBytes hdr O) d (Octopus.up js)
        (Octopus.stepF (nodeBytes hdr O) js vs ss)
        (ss.drop (Octopus.need1 js))).map _root_.Run.bytesToDig
    rw [stepF_bytes_eq g hdr O hNode js vs ss, ← List.map_drop,
      octF_bytes_eq g hdr O hNode d (Octopus.up js)]

/-- Byte-level Merkle forest verification: runs `Octopus.octF` on 32-byte `ByteArray`s. -/
def runForestBytes (g : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (F : Forest 256 L) (s : List (Dig 256)) : Bool :=
  let vs := F.cs.map fun e => digToBytesDirect (g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp)
  let ss := s.map digToBytesDirect
  let out := Octopus.octF (nodeBytes hdr O) F.depth F.idx vs ss
  ((Octopus.upN F.depth F.idx).zip out).all fun m =>
    (norm32 m.2).data == (digToBytesDirect (F.treeRoot m.1)).data

theorem runForestBytes_eq (g : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (hNode : ∀ a b : Dig 256,
      g TypedOracleCompiler.Compile.Batch.OracleName.node (List.ofFn a, List.ofFn b) =
        _root_.Run.bytesToDig (O (hdr ++ _root_.Run.digToBytes a ++ _root_.Run.digToBytes b)))
    (F : Forest 256 L) (s : List (Dig 256)) :
    TypedOracleCompiler.Run.runForestF g F s = runForestBytes g hdr O F s := by
  unfold TypedOracleCompiler.Run.runForestF runForestBytes
  dsimp only
  have hvs : (F.cs.map fun e => g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp) =
      (F.cs.map fun e => digToBytesDirect (g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp)).map
        _root_.Run.bytesToDig := by
    rw [List.map_map]
    refine List.map_congr_left fun e _ => ?_
    exact (bytesToDig_digToBytesDirect _).symm
  have hss : s = (s.map digToBytesDirect).map _root_.Run.bytesToDig := by
    rw [List.map_map]
    symm
    exact List.map_id'' (fun d => bytesToDig_digToBytesDirect d) s
  have hoct := octF_bytes_eq g hdr O hNode F.depth F.idx
    (F.cs.map fun e => digToBytesDirect (g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp))
    (s.map digToBytesDirect)
  rw [← hvs, ← hss] at hoct
  have hzip : ((Octopus.upN F.depth F.idx).zip
      (Octopus.octF (TypedOracleCompiler.Run.nodeF g) F.depth F.idx
        (F.cs.map fun e => (g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp : Dig 256)) s)) =
      ((Octopus.upN F.depth F.idx).zip
        ((Octopus.octF (nodeBytes hdr O) F.depth F.idx
          (F.cs.map fun e => digToBytesDirect (g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp))
          (s.map digToBytesDirect)).map _root_.Run.bytesToDig)) :=
    congrArg (List.zip (Octopus.upN F.depth F.idx)) hoct
  rw [hzip]
  generalize Octopus.upN F.depth F.idx = ks
  generalize Octopus.octF (nodeBytes hdr O) F.depth F.idx
    (F.cs.map fun e => digToBytesDirect (g TypedOracleCompiler.Compile.Batch.OracleName.leaf e.2.inp))
    (s.map digToBytesDirect) = bs
  induction ks generalizing bs with
  | nil => rfl
  | cons k ks ih =>
    cases bs with
    | nil => rfl
    | cons b bs =>
      simp only [List.map_cons, List.zip_cons_cons, List.all_cons]
      congr 1
      · have hiff : (_root_.Run.bytesToDig b = F.treeRoot k) ↔
            ((norm32 b).data == (digToBytesDirect (F.treeRoot k)).data) = true := by
          rw [beq_iff_eq]
          constructor
          · intro h
            exact congrArg ByteArray.data (by
              rw [← h, digToBytesDirect_eq, ← bytesToDig_norm32 b,
                _root_.Run.digToBytes_bytesToDig (norm32 b) (size_norm32 b)])
          · intro h
            have hba : norm32 b = digToBytesDirect (F.treeRoot k) := by
              cases h1 : norm32 b; cases h2 : digToBytesDirect (F.treeRoot k)
              rw [h1, h2] at h; exact congrArg ByteArray.mk h
            rw [← bytesToDig_norm32 b, hba, bytesToDig_digToBytesDirect]
        cases hcmp : ((norm32 b).data == (digToBytesDirect (F.treeRoot k)).data) with
        | true => exact decide_eq_true (hiff.mpr hcmp)
        | false => exact decide_eq_false (fun h => by rw [hiff.mp h] at hcmp; cases hcmp)
      · exact ih bs

/-- Check `p` on `arr[lo..hi)` sequentially. -/
def allRange {α : Type} (arr : Array α) (p : α → Bool) (lo hi : ℕ) : Bool :=
  if _ : lo < hi then
    if hlt : lo < arr.size then
      p arr[lo] && allRange arr p (lo + 1) hi
    else true
  else true
termination_by hi - lo

private theorem allRange_split {α : Type} (arr : Array α) (p : α → Bool) (lo mid hi : ℕ)
    (h1 : lo ≤ mid) (h2 : mid ≤ hi) :
    (allRange arr p lo mid && allRange arr p mid hi) = allRange arr p lo hi := by
  by_cases hlm : lo < mid
  · have hlh : lo < hi := Nat.lt_of_lt_of_le hlm h2
    conv_lhs => arg 1; rw [allRange, dif_pos hlm]
    conv_rhs => rw [allRange, dif_pos hlh]
    by_cases hlt : lo < arr.size
    · rw [dif_pos hlt, dif_pos hlt, Bool.and_assoc,
        allRange_split arr p (lo + 1) mid hi hlm h2]
    · rw [dif_neg hlt, dif_neg hlt, Bool.true_and]
      have hge : arr.size ≤ mid := Nat.le_trans (Nat.le_of_not_lt hlt) (Nat.le_of_lt hlm)
      rw [allRange]
      split
      · rw [dif_neg (Nat.not_lt_of_ge hge)]
      · rfl
  · have heq : lo = mid := Nat.le_antisymm h1 (Nat.le_of_not_lt hlm)
    subst heq
    rw [allRange, dif_neg (Nat.lt_irrefl lo), Bool.true_and]
termination_by mid - lo

private theorem allRange_toArray_drop {α : Type} (xs : List α) (p : α → Bool) (i : ℕ) :
    allRange xs.toArray p i xs.toArray.size = (xs.drop i).all p := by
  by_cases hi : i < xs.length
  · have hsz : i < xs.toArray.size := by simpa using hi
    rw [allRange, dif_pos hsz, dif_pos hsz]
    have hdrop : xs.drop i = xs[i] :: xs.drop (i + 1) := List.drop_eq_getElem_cons hi
    rw [hdrop, List.all_cons, allRange_toArray_drop xs p (i + 1)]
    rfl
  · have hge : xs.length ≤ i := Nat.le_of_not_lt hi
    have hsz : ¬ (i < xs.toArray.size) := by simpa using hi
    rw [allRange, dif_neg hsz, List.drop_eq_nil_of_le hge, List.all_nil]
termination_by xs.length - i

/-- Parallel `List.all` using 4 fixed `Task.spawn` chunks over an immutable `Array`. -/
def parAll4 {α : Type} (xs : List α) (p : α → Bool) : Bool :=
  let arr := xs.toArray
  let n := arr.size
  if n < 32 then
    xs.all p
  else
    let c1 := n / 4
    let c2 := n / 2
    let c3 := (3 * n) / 4
    let t1 := Task.spawn fun _ => allRange arr p 0 c1
    let t2 := Task.spawn fun _ => allRange arr p c1 c2
    let t3 := Task.spawn fun _ => allRange arr p c2 c3
    let r4 := allRange arr p c3 n
    t1.get && t2.get && t3.get && r4

theorem parAll4_eq {α : Type} (xs : List α) (p : α → Bool) :
    parAll4 xs p = xs.all p := by
  unfold parAll4
  dsimp only
  split
  · rfl
  · have h01 : 0 ≤ xs.toArray.size / 4 := Nat.zero_le _
    have h12 : xs.toArray.size / 4 ≤ xs.toArray.size / 2 := by omega
    have h23 : xs.toArray.size / 2 ≤ 3 * xs.toArray.size / 4 := by omega
    have h3n : 3 * xs.toArray.size / 4 ≤ xs.toArray.size := by omega
    change ((((allRange xs.toArray p 0 (xs.toArray.size / 4) &&
        allRange xs.toArray p (xs.toArray.size / 4) (xs.toArray.size / 2)) &&
        allRange xs.toArray p (xs.toArray.size / 2) (3 * xs.toArray.size / 4)) &&
        allRange xs.toArray p (3 * xs.toArray.size / 4) xs.toArray.size)) = xs.all p
    rw [allRange_split _ _ _ _ _ h01 h12,
        allRange_split _ _ _ _ _ (Nat.zero_le _) h23,
        allRange_split _ _ _ _ _ (Nat.zero_le _) h3n,
        allRange_toArray_drop, List.drop_zero]

/-- Strict `climbF` for `rnodeF`: materializes each intermediate `Dig 256` into a 32-byte
`ByteArray` so `g .rnode` is evaluated once per level instead of 256^depth times. -/
def climbRNodeStrict {I X : Type} {L : BatchProtocolWithLeafBody I X} {K : ℕ}
    (g : Fam (typedOracleFamily 256 K L)) :
    List (Dig 256) → ℕ → Dig 256 → Dig 256
  | [], _, c => c
  | s :: ss, j, c =>
      let d := if j % 2 = 0
        then g TypedOracleCompiler.Compile.Batch.OracleName.rnode (List.ofFn c, List.ofFn s)
        else g TypedOracleCompiler.Compile.Batch.OracleName.rnode (List.ofFn s, List.ofFn c)
      let b := digToBytesDirect d
      climbRNodeStrict g ss (j / 2) (_root_.Run.bytesToDig b)

theorem climbRNodeStrict_eq {I X : Type} {L : BatchProtocolWithLeafBody I X} {K : ℕ}
    (g : Fam (typedOracleFamily 256 K L)) :
    ∀ (path : List (Dig 256)) (j : ℕ) (c : Dig 256),
      climbRNodeStrict g path j c =
        _root_.Compile.climbF (TypedOracleCompiler.Run.rnodeF g) path j c
  | [], _, _ => rfl
  | s :: ss, j, c => by
      simp only [climbRNodeStrict, _root_.Compile.climbF_cons, bytesToDig_digToBytesDirect]
      by_cases h : j % 2 = 0
      · simp only [if_pos h]
        exact climbRNodeStrict_eq g ss (j / 2) _
      · simp only [if_neg h]
        exact climbRNodeStrict_eq g ss (j / 2) _

/-- Strict `reqPartF` that avoids exponential re-evaluation of `rnodeF` and `rleaf`. -/
def reqPartStrict {I X : Type} {L : BatchProtocolWithLeafBody I X} {K : ℕ} {Y : Type} {E : ExtSpec}
    (g : Fam (typedOracleFamily 256 K L)) {Q : BatchInteractiveOracleProof Y E}
    (depthReq : ℕ) (π : OneProtocolProof 256 Q) (ph : Phase 256) : Bool :=
  match ph.slotVal with
  | none => true
  | some c =>
      if π.path.length = depthReq ∧ π.slot < 2 ^ depthReq then
        let leafB := digToBytesDirect
          (g TypedOracleCompiler.Compile.Batch.OracleName.rleaf (List.ofFn c ++ π.rsalt : Bits))
        decide (climbRNodeStrict g π.path π.slot (_root_.Run.bytesToDig leafB) = π.rtreq)
      else false

theorem reqPartStrict_eq {I X : Type} {L : BatchProtocolWithLeafBody I X} {K : ℕ} {Y : Type} {E : ExtSpec}
    (g : Fam (typedOracleFamily 256 K L)) {Q : BatchInteractiveOracleProof Y E}
    (depthReq : ℕ) (π : OneProtocolProof 256 Q) (ph : Phase 256) :
    reqPartStrict g depthReq π ph = TypedOracleCompiler.Run.reqPartF g depthReq π ph := by
  unfold reqPartStrict TypedOracleCompiler.Run.reqPartF TypedOracleCompiler.Run.reqCheckF
  cases ph.slotVal with
  | none => rfl
  | some c =>
      dsimp only
      split
      · rw [bytesToDig_digToBytesDirect, climbRNodeStrict_eq]
      · rfl

/-- Direct O(1)-per-round deterministic evaluation of `runW` using pre-built `tabMap` and
byte-level Merkle forest verification (`runForestBytes`). -/
def runWDetTabBytes (F : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) : Bool :=
  let Q := (wholeDesc C D tF tJ t3 silent run).batch
  let sl := lessWhole C K A.chal D tF tJ t3
  let wl := wlOne D.a
  let π := A.π
  match chainBXDet F t cms (xin x) π.salt π.rtreq Q.loc.shape Q.ann sl A.eP 0 .first π.roots
      π.plains with
  | none => false
  | some (ρ, rts, ph) =>
      let rd := rdWhole C D tF tJ t3 ρ
      let rdE := rdEWhole C D tF tJ t3 ρ
      haveI := wl.dec
      if decide (π.salt.length = sFS) && decide (π.roots.length ≤ RootsOfChain.count Q.loc.shape rts) &&
          strictSBXWhole3 sMT C D tF tJ t3 tabMap sl rts own rd &&
          strictExtL sMT (fun p => rdE.contains p) π.ext listed &&
          decide (π.slot < 2 ^ depthReq) && (ph.slotVal.isSome || π.path.isEmpty) &&
          (ph.slotVal.isSome || π.rsalt.isEmpty) then
        match forestsBXWhole3 C D tF tJ t3 tabMap sl A.eS rts rd,
          forestExtL wl embE cms π.ext rdE with
        | some a, some b =>
            let Fs := a ++ b
            let flat := flatF Fs
            if flat.length ≤ nOpenW D ∧
                flat.all (fun c => c.wellFormed && decide (c.depth ≤ maxDepthW D)) then
              parAll4 (pairForests Fs (readsF Fs)) (fun p => runForestBytes F hdr O p.1 p.2) &&
                reqPartStrict F depthReq π ph &&
                Q.loc.accept x (wl.build fun p => (π.ext p).map _root_.Compile.Opening.sym)
                  (mkTrXWhole3 C D tF tJ t3 tabMap Q.ann sl rts π.plains ρ)
            else false
        | _, _ => false
      else false

theorem runWDetTabBytes_kit {C' : CK} (h : C' = C) (F : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3)) :
    runWDetTabBytes F hdr O (A.to h) sMT sFS xin embE depthReq cms x own listed tabMap =
      runWDetTabBytes F hdr O A sMT sFS xin embE depthReq cms x own listed tabMap := by
  subst h
  rfl

theorem runWDetTabBytes_eq (F : Fam (typedOracleFamily 256 (K + 1) L))
    (hdr : ByteArray) (O : ByteArray → ByteArray)
    (hNode : ∀ a b : Dig 256,
      F TypedOracleCompiler.Compile.Batch.OracleName.node (List.ofFn a, List.ofFn b) =
        _root_.Run.bytesToDig (O (hdr ++ _root_.Run.digToBytes a ++ _root_.Run.digToBytes b)))
    (A : KitW C K D tF tJ t3 L silent run t) (sMT sFS : ℕ) (xin : Xi → Option X)
    (embE : SgX → Body L) (depthReq : ℕ) (cms : List (Dig 256)) (x : Xi) (own : Leaves)
    (listed : List (oneExternalString (2 ^ D.a) SgX).Pos)
    (tabMap : Std.HashMap ℕ (Std.HashMap ℕ Row3))
    (hOpens : A.π.opens = wholeOpens C D tF tJ t3 tabMap) :
    runWDetTabBytes F hdr O A sMT sFS xin embE depthReq cms x own listed tabMap =
      (runW A sMT sFS xin embE depthReq cms x own listed).det F := by
  rw [← runWDetTab_eq F A sMT sFS xin embE depthReq cms x own listed tabMap hOpens]
  unfold runWDetTabBytes runWDetTab
  dsimp only
  cases chainBXDet F t cms (xin x) A.π.salt A.π.rtreq (wholeDesc C D tF tJ t3 silent run).batch.loc.shape
      (wholeDesc C D tF tJ t3 silent run).batch.ann (lessWhole C K A.chal D tF tJ t3) A.eP 0 .first
      A.π.roots A.π.plains with
  | none => rfl
  | some r =>
      rcases r with ⟨ρ, rts, ph⟩
      dsimp only
      split
      · cases forestsBXWhole3 C D tF tJ t3 tabMap (lessWhole C K A.chal D tF tJ t3) A.eS rts
            (rdWhole C D tF tJ t3 ρ) with
        | none => rfl
        | some a =>
            cases forestExtL (wlOne D.a) embE cms A.π.ext (rdEWhole C D tF tJ t3 ρ) with
            | none => rfl
            | some b =>
                dsimp only
                split
                · rw [parAll4_eq]
                  have hall : ((pairForests (a ++ b) (readsF (a ++ b))).all
                      fun p => runForestBytes F hdr O p.1 p.2) =
                      ((pairForests (a ++ b) (readsF (a ++ b))).all
                        fun p => TypedOracleCompiler.Run.runForestF F p.1 p.2) := by
                    congr 1
                    funext p
                    exact (runForestBytes_eq F hdr O hNode p.1 p.2).symm
                  rw [hall, reqPartStrict_eq]
                · rfl
      · rfl

end WholeOpensFast

end W4K

#print axioms W4K.runW_kit
