import Init

/-!
# State-matrix rank and binary linear readouts

Legenstein and Maass (2007), Section 5, Theorem 5.1. For their homogeneous
readouts (class 1 at a score of zero), the VC dimension is exactly the
rank. This implies both stated inequalities. The proof eliminates one
column at a time, and does not need Radon's theorem.

A matrix is given by its rows, each a scalar function of input history.
Column rank is specified by a left inverse on a maximal set of columns.
Only elementary scalar laws are used. In particular, the rank or
shattering conclusion is not a premise.
-/
namespace StateRank

variable {U J K : Type} [OfNat K 0] [OfNat K 1] [Add K] [Mul K] [Neg K]
  [Div K] [LT K] [LE K]

/-- A small fragment of the laws of any linearly ordered field. -/
class Scalar (K : Type) [OfNat K 0] [OfNat K 1] [Add K] [Mul K] [Neg K]
    [Div K] [LT K] [LE K] : Prop where
  zero_nonneg : (0 : K) ≤ 0
  one_nonneg : (0 : K) ≤ 1
  minus_one_neg : -(1 : K) < 0
  disjoint : ∀ {x : K}, x < 0 → 0 ≤ x → False
  mul_nonneg : ∀ {x y : K}, 0 ≤ x → 0 ≤ y → 0 ≤ x*y
  mul_nonpos : ∀ {x y : K}, 0 ≤ x → y < 0 → x*y ≤ 0
  neg_mul_neg : ∀ {x y : K}, x < 0 → y < 0 → (-x)*y < 0
  minus_nonneg : ∀ {x : K}, x < 0 → 0 ≤ -x
  add_nonneg : ∀ {x y : K}, 0 ≤ x → 0 ≤ y → 0 ≤ x+y
  add_neg : ∀ {x y : K}, x ≤ 0 → y < 0 → x+y < 0
  neg_mul : ∀ x y : K, (-x)*y = -(x*y)
  mul_comm : ∀ x y : K, x*y = y*x
  cancel : ∀ x : K, x + (-x) = 0
  sub_add : ∀ x y : K, (x + (-y)) + y = x
  zero_add : ∀ x : K, 0 + x = x
  add_zero : ∀ x : K, x + 0 = x
  mul_zero : ∀ x : K, x*0 = 0
  mul_one : ∀ x : K, x*1 = x
  divide : ∀ {x : K}, x < 0 → ∀ y : K, (y / x) * x = y

/-- Membership in the row space (finite linear combinations).
A column at input u is the vector with coordinates X j u. -/
inductive Row (X : J → U → K) : (U → K) → Prop where
  | zero : Row X (fun _ => 0)
  | coord (j : J) : Row X (X j)
  | plus {f g : U → K} : Row X f → Row X g → Row X (fun u => f u + g u)
  | times (a : K) {f : U → K} : Row X f → Row X (fun u => a * f u)

structure Space (P : (U → K) → Prop) : Prop where
  zero : P (fun _ => 0)
  plus : ∀ {f g}, P f → P g → P (fun u => f u + g u)
  times : ∀ a : K, ∀ {f}, P f → P (fun u => a * f u)

theorem row_space (X : J → U → K) : Space (Row X) :=
  ⟨.zero, fun hf hg => .plus hf hg, fun a {_} hf => .times a hf⟩

def Label (b : Bool) (z : K) : Prop := if b then 0 ≤ z else z < 0

variable {n : Nat} {P : (U → K) → Prop}

/-- No intercept is added to the state vector. -/
def Shatters (P : (U → K) → Prop) (s : Fin n → U) : Prop :=
  ∀ b : Fin n → Bool, ∃ f, P f ∧ ∀ i, Label (b i) (f (s i))

def Interpolates (P : (U → K) → Prop) (s : Fin n → U) : Prop :=
  ∀ y : Fin n → K, ∃ f, P f ∧ ∀ i, f (s i) = y i

/-- A left inverse of the selected state matrix, one row per j. -/
def Independent (P : (U → K) → Prop) (s : Fin n → U) : Prop :=
  ∀ j : Fin n, ∃ f, P f ∧ ∀ i, f (s i) = if i = j then 1 else 0

def Kernel (P : (U → K) → Prop) (u : U) (f : U → K) := P f ∧ f u = 0

variable [Scalar K]

theorem kernel_space (sp : Space P) (u : U) : Space (Kernel P u) where
  zero := ⟨sp.zero, rfl⟩
  plus := by
    intro f g hf hg
    refine ⟨sp.plus hf.1 hg.1, ?_⟩
    change f u + g u = 0
    rw [hf.2, hg.2, Scalar.zero_add]
  times := by
    intro a f hf
    refine ⟨sp.times a hf.1, ?_⟩
    change a * f u = 0
    rw [hf.2, Scalar.mul_zero]

/-- The case b=true includes a score of zero. In particular, one of
the multipliers may vanish, while the other is strictly positive. -/
theorem keep_label {a b x y : K} (ha : a < 0) (hb : 0 ≤ b)
    (c : Bool) (hx : Label c x) (hy : Label c y) :
    Label c (b*x + (-a)*y) := by
  cases c
  · exact Scalar.add_neg (Scalar.mul_nonpos hb hx) (Scalar.neg_mul_neg ha hy)
  · exact Scalar.add_nonneg (Scalar.mul_nonneg hb hx)
      (Scalar.mul_nonneg (Scalar.minus_nonneg ha) hy)

def extend {A : Type} (head : A) (tail : Fin n → A) : Fin (n+1) → A
  | ⟨0,_⟩ => head
  | ⟨i+1,h⟩ => tail ⟨i, Nat.lt_of_succ_lt_succ h⟩

theorem extend_succ {A : Type} (head : A) (tail : Fin n → A) (i : Fin n) :
    extend head tail i.succ = tail i := rfl

theorem kernel_shatters (sp : Space P) (s : Fin (n+1) → U)
    (h : Shatters P s) :
    Shatters (Kernel P (s 0)) (fun i : Fin n => s i.succ) := by
  intro c
  obtain ⟨f,hf,lf⟩ := h (extend false c)
  obtain ⟨g,hg,lg⟩ := h (extend true c)
  have ha : f (s 0) < 0 := lf 0
  have hb : 0 ≤ g (s 0) := lg 0
  refine ⟨fun u => g (s 0) * f u + (-f (s 0)) * g u,
    ⟨sp.plus (sp.times _ hf) (sp.times _ hg), ?_⟩, ?_⟩
  · change g (s 0) * f (s 0) + (-f (s 0)) * g (s 0) = 0
    rw [Scalar.neg_mul, Scalar.mul_comm (g (s 0)), Scalar.cancel]
  · intro i
    exact keep_label ha hb (c i) (lf i.succ) (lg i.succ)

/-- To fit a real score at the first column, rescale a negative
witness. Then correct the other scores inside its zero kernel. -/
theorem fit_from_shattering (sp : Space P) (s : Fin n → U)
    (h : Shatters P s) : Interpolates P s := by
  induction n generalizing P with
  | zero =>
    intro y
    exact ⟨_, sp.zero, fun i => Fin.elim0 i⟩
  | succ n ih =>
    intro y
    obtain ⟨f,hf,lf⟩ := h (fun _ => false)
    have neg : f (s 0) < 0 := lf 0
    let p := fun u => (y 0 / f (s 0)) * f u
    have hp : P p := sp.times _ hf
    have first : p (s 0) = y 0 := Scalar.divide neg (y 0)
    have tail := ih (kernel_space sp (s 0)) (fun i => s i.succ) (kernel_shatters sp s h)
    obtain ⟨q,hq,hit⟩ := tail (fun i => y i.succ + (-p (s i.succ)))
    refine ⟨fun u => q u + p u, sp.plus hq.1 hp, ?_⟩
    intro i
    match i with
    | ⟨0,_⟩ =>
      change q (s 0) + p (s 0) = y 0
      rw [hq.2, Scalar.zero_add, first]
    | ⟨i+1,hi⟩ =>
      let j : Fin n := ⟨i,Nat.lt_of_succ_lt_succ hi⟩
      change q (s j.succ) + p (s j.succ) = y j.succ
      rw [hit j]
      exact Scalar.sub_add _ _

theorem inverse_from_fit (s : Fin n → U) (h : Interpolates P s) :
    Independent P s :=
  fun j => h (fun i => if i = j then 1 else 0)

/-- A left inverse synthesises any assignment of real scores. -/
theorem fit_from_inverse (sp : Space P) (s : Fin n → U)
    (h : Independent P s) : Interpolates P s := by
  induction n generalizing P with
  | zero =>
    intro y
    exact ⟨_, sp.zero, fun i => Fin.elim0 i⟩
  | succ n ih =>
    intro y
    obtain ⟨f,hf,eq⟩ := h 0
    have tail : Independent (Kernel P (s 0)) (fun i : Fin n => s i.succ) := by
      intro j
      obtain ⟨g,hg,eg⟩ := h j.succ
      have ne : (0 : Fin (n+1)) ≠ j.succ :=
        fun e => Nat.succ_ne_zero _ (congrArg Fin.val e.symm)
      refine ⟨g, ⟨hg,(eg 0).trans (if_neg ne)⟩, ?_⟩
      intro i
      change g (s i.succ) = _
      rw [eg]
      by_cases same : i = j
      · rw [same, if_pos rfl, if_pos rfl]
      · have different : i.succ ≠ j.succ :=
          fun e => same (Fin.ext (Nat.succ.inj (congrArg Fin.val e)))
        rw [if_neg different, if_neg same]
    obtain ⟨q,hq,hit⟩ := ih (kernel_space sp (s 0)) (fun i => s i.succ) tail
      (fun i => y i.succ)
    refine ⟨fun u => (y 0) * f u + q u, sp.plus (sp.times _ hf) hq.1, ?_⟩
    intro i
    match i with
    | ⟨0,_⟩ =>
      change y 0 * f (s 0) + q (s 0) = y 0
      rw [eq, if_pos rfl, Scalar.mul_one, hq.2, Scalar.add_zero]
    | ⟨i+1,hi⟩ =>
      let j : Fin n := ⟨i,Nat.lt_of_succ_lt_succ hi⟩
      have ne : j.succ ≠ 0 := fun e => Nat.succ_ne_zero _ (congrArg Fin.val e)
      change y 0 * f (s j.succ) + q (s j.succ) = y j.succ
      rw [eq, if_neg ne, Scalar.mul_zero, Scalar.zero_add]
      exact hit j

theorem shatter_from_fit (s : Fin n → U)
    (h : Interpolates P s) : Shatters P s := by
  intro b
  obtain ⟨f,hf,hit⟩ := h (fun i => if b i then 1 else -1)
  refine ⟨f,hf,?_⟩
  intro i
  rw [hit]
  cases b i
  · exact Scalar.minus_one_neg
  · exact Scalar.one_nonneg

theorem columns_iff (X : J → U → K) (s : Fin n → U) :
    Independent (Row X) s ↔ Shatters (Row X) s :=
  ⟨fun h => shatter_from_fit s (fit_from_inverse (row_space X) s h),
   fun h => inverse_from_fit s (fit_from_shattering (row_space X) s h)⟩

theorem distinct (s : Fin n → U) (h : Shatters P s) (i j : Fin n)
    (eq : s i = s j) : i = j := by
  by_cases same : i = j
  · exact same
  · obtain ⟨f,_,lab⟩ := h (fun k => if k = j then true else false)
    have a := lab i
    have b := lab j
    rw [if_neg same, eq] at a
    rw [if_pos rfl] at b
    exact (Scalar.disjoint a b).elim

def Maximum (property : ∀ {k : Nat}, (Fin k → U) → Prop) (r : Nat) :=
  (∃ s : Fin r → U, property s) ∧
  ∀ k (s : Fin k → U), property s → k ≤ r

def Rank (X : J → U → K) (r : Nat) := Maximum (Independent (Row X)) r
def VC (X : J → U → K) (d : Nat) := Maximum (Shatters (Row X)) d

/-- The rank description also gives a witness for the VC dimension,
so its existence need not be assumed independently. -/
theorem rank_iff_vc (X : J → U → K) (r : Nat) : Rank X r ↔ VC X r := by
  constructor
  · rintro ⟨⟨s,good⟩,bound⟩
    exact ⟨⟨s,(columns_iff X s).mp good⟩,
      fun k t h => bound k t ((columns_iff X t).mpr h)⟩
  · rintro ⟨⟨s,good⟩,bound⟩
    exact ⟨⟨s,(columns_iff X s).mpr good⟩,
      fun k t h => bound k t ((columns_iff X t).mp h)⟩

theorem vc_exact (X : J → U → K) (r d : Nat) (hr : Rank X r) (hd : VC X d) :
    d = r := by
  have vr := (rank_iff_vc X r).mp hr
  obtain ⟨⟨a,ha⟩,ra⟩ := vr
  obtain ⟨⟨b,hb⟩,db⟩ := hd
  exact Nat.le_antisymm (ra d b hb) (db r a ha)

/-- Legenstein and Maass (2007), Theorem 5.1. -/
theorem theorem_5_1 (X : J → U → K) (r d : Nat) (hr : Rank X r) (hd : VC X d) :
    r ≤ d ∧ d ≤ r + 1 := by
  rw [vc_exact X r d hr hd]
  exact ⟨Nat.le_refl _, Nat.le_succ _⟩

#print axioms row_space
#print axioms kernel_space
#print axioms keep_label
#print axioms extend_succ
#print axioms kernel_shatters
#print axioms fit_from_shattering
#print axioms inverse_from_fit
#print axioms fit_from_inverse
#print axioms shatter_from_fit
#print axioms columns_iff
#print axioms distinct
#print axioms rank_iff_vc
#print axioms vc_exact
#print axioms theorem_5_1

end StateRank
