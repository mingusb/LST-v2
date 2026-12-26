import Init

/-!
# Can a burn-in point be maintained?

First we give a necessary and sufficient interval test for a *fixed
record*. Then we characterize maintenance under actual feedback, where a
correction is chosen after the current packet arrives and before the
outcome is revealed. The state includes the required history, clock,
caches and any controller memory. There is no claim that the measured
controller satisfies the resulting invariant for unseen inputs.
-/
namespace Maintenance

namespace Constant

variable {T R : Type} [LE R] [Add R] [Sub R]

/-- Values observed at two indices attain the extremes. -/
structure Range (measure : T → R) (lo hi : T) : Prop where
  lower : ∀ i, measure lo ≤ measure i
  upper : ∀ i, measure i ≤ measure hi

/-- The absolute tolerance in original units includes the pilot scale. -/
def Covers (measure : T → R) (radius centre : R) :=
  ∀ i, measure i - radius ≤ centre ∧ centre ≤ measure i + radius

/-- Order properties of translations. -/
structure OrderLaws (R : Type) [LE R] [Add R] [Sub R] : Prop where
  refl : ∀ x : R, x ≤ x
  trans : ∀ {x y z : R}, x ≤ y → y ≤ z → x ≤ z
  shift : ∀ {x y : R}, x ≤ y → ∀ r, x + r ≤ y + r
  lower : ∀ {x y : R}, x ≤ y → ∀ r, x - r ≤ y - r

theorem allowed (measure : T → R) (lo hi : T) (range : Range measure lo hi)
    (radius centre : R) (order : OrderLaws R) :
    Covers measure radius centre ↔
      measure hi - radius ≤ centre ∧ centre ≤ measure lo + radius := by
  constructor
  · intro h
    exact ⟨(h hi).1,(h lo).2⟩
  · intro h i
    exact ⟨order.trans (order.lower (range.upper i) radius) h.1,
      order.trans h.2 (order.shift (range.lower i) radius)⟩

theorem possible (measure : T → R) (lo hi : T) (range : Range measure lo hi)
    (radius : R) (order : OrderLaws R) :
    (∃ c, Covers measure radius c) ↔ measure hi - radius ≤ measure lo + radius := by
  constructor
  · rintro ⟨c,h⟩
    have pair := (allowed measure lo hi range radius c order).mp h
    exact order.trans pair.1 pair.2
  · intro h
    exact ⟨measure hi - radius,
      (allowed measure lo hi range radius _ order).mpr ⟨order.refl _,h⟩⟩

/-- Even allowing a different unconstrained centre in every row cannot
rescue a row whose two endpoint intervals do not meet. -/
theorem joint {J : Type} (m : J → T → R) (lo hi : J → T)
    (ranges : ∀ j, Range (m j) (lo j) (hi j)) (r : J → R) (order : OrderLaws R) :
    (∃ c : J → R, ∀ j, Covers (m j) (r j) (c j)) ↔
      ∀ j, m j (hi j) - r j ≤ m j (lo j) + r j := by
  constructor
  · rintro ⟨c,h⟩ j
    exact (possible _ _ _ (ranges j) _ order).mp ⟨c j,h j⟩
  · intro h
    exact ⟨fun j => m j (hi j) - r j,fun j =>
      (allowed _ _ _ (ranges j) _ _ order).mpr ⟨order.refl _,h j⟩⟩

/-- Clear denominators in recorded dyadic measurements and the rational
tolerance. A doubled coordinate admits the exact midpoint even when
lo+hi is odd. -/
def doubledBand (lo hi radius twice : Int) :=
  2*hi - 2*radius ≤ twice ∧ twice ≤ 2*lo + 2*radius

theorem midpoint_iff (lo hi r : Int) :
    (∃ twice, doubledBand lo hi r twice) ↔ hi-lo ≤ 2*r := by
  unfold doubledBand
  constructor
  · rintro ⟨_,_,_⟩
    omega
  · intro h
    exact ⟨lo+hi,by omega⟩

theorem midpoint_optimal (lo hi twice cost : Int)
    (left : twice-2*lo ≤ cost) (right : 2*hi-twice ≤ cost) :
    hi-lo ≤ cost ∧ ((lo+hi)-2*lo = hi-lo) ∧ (2*hi-(lo+hi) = hi-lo) := by
  omega

end Constant

namespace Control

variable {S X A D : Type}

/-- x is known before choosing a, d is learned later. A paired
experiment with identical sensor histories can still differ in d. -/
structure System (S X A D : Type) where
  next : S → X → A → D → S
  meets : S → X → A → D → Prop

abbrev Policy (S X A : Type) := Nat → S → X → A

variable (m : System S X A D)

def Good (C : S → Prop) (s : S) (x : X) (a : A) :=
  ∀ d, m.meets s x a d ∧ C (m.next s x a d)

def Invariant (C : S → Prop) :=
  ∀ s, C s → ∀ x, ∃ a, Good m C s x a

def Safe (p : Policy S X A) : Nat → Nat → S → Prop
  | 0, _, _ => True
  | n+1, t, s => ∀ x d, m.meets s x (p t s x) d ∧
      Safe p n (t+1) (m.next s x (p t s x) d)

/-- One policy is chosen before the length of the run. -/
def Winning (s : S) := ∃ p t, ∀ n, Safe m p n t s

theorem winners_invariant : Invariant m (Winning m) := by
  intro s h x
  obtain ⟨p,t,ok⟩ := h
  refine ⟨p t s x,?_⟩
  intro d
  exact ⟨(ok 1 x d).1, p, t+1,fun n => (ok (n+1) x d).2⟩

/-- Choose the action once per state and packet. No dependence on an
unseen future outcome is permitted. The fallback is for states outside C. -/
theorem select_action (C : S → Prop) (inv : Invariant m C) (fallback : A) :
    ∃ policy : S → X → A, ∀ s, C s → ∀ x, Good m C s x (policy s x) := by
  have choices : ∀ s x, ∃ a, C s → Good m C s x a := by
    intro s x
    by_cases h : C s
    · obtain ⟨a,valid⟩ := inv s h x
      exact ⟨a,fun _ => valid⟩
    · exact ⟨fallback,fun bad => (h bad).elim⟩
  exact ⟨fun s x => Classical.choose (choices s x),
         fun s inside x => Classical.choose_spec (choices s x) inside⟩

theorem maintain (C : S → Prop) (inv : Invariant m C) (fallback : A) :
    ∃ policy : S → X → A, ∀ s, C s → ∀ t n, Safe m (fun _ => policy) n t s := by
  obtain ⟨policy,works⟩ := select_action m C inv fallback
  refine ⟨policy,?_⟩
  intro s inside t n
  induction n generalizing s t with
  | zero => exact True.intro
  | succ n ih =>
    intro x d
    have h := works s inside x d
    exact ⟨h.1,ih _ h.2 (t+1)⟩

theorem invariant_iff (s : S) (fallback : A) :
    Winning m s ↔ ∃ C, C s ∧ Invariant m C := by
  constructor
  · intro h
    exact ⟨Winning m,h,winners_invariant m⟩
  · rintro ⟨C,inside,inv⟩
    obtain ⟨p,ok⟩ := maintain m C inv fallback
    exact ⟨fun _ => p,0,ok s inside 0⟩

/-- A one-step obstruction bans every causal policy. The two outcomes
can differ even if x and all past observations agree. -/
theorem conflicting_outcomes (s : S) (x : X) (d₁ d₂ : D)
    (conflict : ∀ a, ¬(m.meets s x a d₁ ∧ m.meets s x a d₂)) :
    ¬Winning m s := by
  intro win
  obtain ⟨a,ok⟩ := winners_invariant m s win x
  exact conflict a ⟨(ok d₁).1,(ok d₂).1⟩


/-- An explicit example. If the required quantity is the error relative
to a future bit, perfect correction per known target is possible, but
no action achieves zero error for both possible bits. -/
def surprise : System Unit Unit Bool Bool where
  next := fun _ _ _ _ => ()
  meets := fun _ _ a d => a = d

theorem causal_order_matters :
    (∀ d, ∃ a, surprise.meets () () a d) ∧ ¬Winning surprise () := by
  refine ⟨fun d => ⟨d,rfl⟩,conflicting_outcomes surprise () () true false ?_⟩
  intro a h
  exact Bool.noConfusion (Eq.trans (Eq.symm h.1) h.2)

/-- A selected set changes which quantities are constrained in the
objective. The diagnostic can still be evaluated for every index. -/
def restrict (next : S → X → A → D → S) (passes : Fin 50 → S → X → A → D → Prop)
    (rows : Fin 50 → Prop) : System S X A D where
  next := next
  meets := fun s x a d => ∀ j, rows j → passes j s x a d

theorem fewer_rows (next : S → X → A → D → S) (passes : Fin 50 → S → X → A → D → Prop)
    (small large : Fin 50 → Prop) (subset : ∀ j, small j → large j)
    (s : S) (p : Policy S X A) (t n : Nat)
    (h : Safe (restrict next passes large) p n t s) :
    Safe (restrict next passes small) p n t s := by
  induction n generalizing s t with
  | zero => exact True.intro
  | succ n ih =>
    intro x d
    have sat := h x d
    exact ⟨fun j active => sat.1 j (subset j active),ih _ _ sat.2⟩

/-- Individual row feasibility is weaker than simultaneous feasibility.
The first two targets demand opposite choices of one Boolean action. -/
def rival (j : Fin 50) (_ : Unit) (_ : Unit) (a : Bool) (_ : Unit) :=
  a = decide (j.val = 0)

theorem joint_action_required :
    (∀ j, ∃ a, rival j () () a ()) ∧
    ¬Winning (restrict (fun _ _ _ _ => ()) rival (fun _ => True)) () := by
  constructor
  · exact fun j => ⟨decide (j.val = 0),rfl⟩
  · intro win
    obtain ⟨a,good⟩ := winners_invariant _ () win ()
    have yes : a = true := (good ()).1 0 True.intro
    have no : a = false := (good ()).1 1 True.intro
    exact Bool.noConfusion (yes.symm.trans no)

end Control

#print axioms Constant.allowed
#print axioms Constant.possible
#print axioms Constant.joint
#print axioms Constant.midpoint_iff
#print axioms Constant.midpoint_optimal
#print axioms Control.winners_invariant
#print axioms Control.select_action
#print axioms Control.maintain
#print axioms Control.invariant_iff
#print axioms Control.conflicting_outcomes
#print axioms Control.causal_order_matters
#print axioms Control.fewer_rows
#print axioms Control.joint_action_required

end Maintenance
