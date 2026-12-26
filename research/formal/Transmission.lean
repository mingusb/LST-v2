import Init

/-!
# Closed-loop memory under common input

S contains the delayed hidden output, both attention caches, any history
used for control and the controller's own memory. A clock may be part of S.
The single causal action is chosen before the next outcome is available.
A task coordinate can include a change of frame, e.g. removing known motion.

The order and triangle laws below apply to real norms and also to distances
in exact integer units. These results concern finite differences, including
all nonlinearities. The last section constructs a concrete controlled
example with two communicating registers.
-/
namespace Transmission

variable {S X A D Y R L : Type}

/-- x is the current input and d is a future outcome. The action sees
only s and x. All chosen measurement bounds belong in one predicate. -/
structure Loop (S X A D : Type) where
  action : S → X → A
  update : S → X → A → D → S
  passes : S → X → A → D → Prop
  region : S → Prop

namespace Loop

variable (m : Loop S X A D)

def step (s : S) (u : X × D) :=
  m.update s u.1 (m.action s u.1) u.2

def run (s : S) : List (X × D) → S
  | [] => s
  | u :: us => run (m.step s u) us

def maintained (s : S) : List (X × D) → Prop
  | [] => True
  | u :: us => m.passes s u.1 (m.action s u.1) u.2 ∧
                maintained (m.step s u) us

def Safe := ∀ s, m.region s → ∀ x d,
  m.passes s x (m.action s x) d ∧ m.region (m.step s (x,d))

theorem invariant (safe : m.Safe) (s : S) (hs : m.region s) (us : List (X × D)) :
    m.maintained s us ∧ m.region (m.run s us) := by
  induction us generalizing s with
  | nil => exact ⟨True.intro,hs⟩
  | cons u us ih =>
    have one := safe s hs u.1 u.2
    obtain ⟨rest,inside⟩ := ih _ one.2
    exact ⟨⟨one.1,rest⟩,inside⟩

end Loop

variable [LE R]

structure Order (R : Type) [LE R] : Prop where
  refl : ∀ a : R, a ≤ a
  trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  antisymm : ∀ {a b : R}, a ≤ b → b ≤ a → a = b

/-- p reads the task feature. Its distance q is bounded by the distance d
in the complete recurrent state. All restrictions are local to the region. -/
structure Signal (m : Loop S X A D) (Y R : Type) [LE R] where
  p : S → Y
  q : Y → Y → R
  d : S → S → R
  order : Order R
  observed : ∀ s t, m.region s → m.region t → q (p s) (p t) ≤ d s t

namespace Signal

variable {m : Loop S X A D} (f : Signal m Y R)

/-- Both trajectories receive the same future packets and disturbances.
Their feedback commands may differ. -/
def Nonexpanding := ∀ s t, m.region s → m.region t → ∀ u,
  f.d (m.step s u) (m.step t u) ≤ f.d s t

def Retains := ∀ s, m.region s → ∀ u, f.p (m.step s u) = f.p s

theorem upper (safe : m.Safe) (shrink : f.Nonexpanding)
    (s t : S) (hs : m.region s) (ht : m.region t) (us : List (X × D)) :
    f.d (m.run s us) (m.run t us) ≤ f.d s t := by
  induction us generalizing s t with
  | nil => exact f.order.refl _
  | cons u us ih =>
    exact f.order.trans
      (ih _ _ (safe s hs u.1 u.2).2 (safe t ht u.1 u.2).2) (shrink s t hs ht u)

theorem read (safe : m.Safe) (keep : f.Retains)
    (s : S) (hs : m.region s) (us : List (X × D)) : f.p (m.run s us) = f.p s := by
  induction us generalizing s with
  | nil => rfl
  | cons u us ih => exact (ih _ (safe s hs u.1 u.2).2).trans (keep s hs u)

theorem lower (safe : m.Safe) (keep : f.Retains)
    (s t : S) (hs : m.region s) (ht : m.region t) (us vs : List (X × D)) :
    f.q (f.p s) (f.p t) ≤ f.d (m.run s us) (m.run t vs) := by
  have h := f.observed _ _ (m.invariant safe s hs us).2 (m.invariant safe t ht vs).2
  rw [f.read safe keep s hs us, f.read safe keep t ht vs] at h
  exact h

/-- Exact unit gain of an observable direction. A nonzero tight pair
attains the upper bound for every suffix. A family of such pairs at
arbitrarily small distances gives the local version. -/
theorem neutral (safe : m.Safe) (shrink : f.Nonexpanding) (keep : f.Retains)
    (s t : S) (hs : m.region s) (ht : m.region t)
    (tight : f.d s t = f.q (f.p s) (f.p t)) (us : List (X × D)) :
    f.d (m.run s us) (m.run t us) = f.d s t := by
  apply f.order.antisymm (f.upper safe shrink s t hs ht us)
  rw [tight]
  exact f.lower safe keep s t hs ht us us

/-- One controller is used for both the operating bounds and recall.
Training representatives may have different complete states and futures. -/
theorem transfer (safe : m.Safe) (keep : f.Retains)
    (train : S → Prop) (label : S → L) (head : Y → L)
    (fit : ∀ t, train t → head (f.p t) = label t)
    (s : S) (hs : m.region s) (us : List (X × D))
    (covered : ∃ t, train t ∧ f.p t = f.p s ∧ label t = label s) :
    m.maintained s us ∧ head (f.p (m.run s us)) = label s := by
  obtain ⟨t,seen,same,yes⟩ := covered
  refine ⟨(m.invariant safe s hs us).1,?_⟩
  rw [f.read safe keep s hs us,←same,fit t seen,yes]

variable [Add R]

/-- Triangle inequality with upper bounds on its two terms. -/
def Triangle := ∀ a b c r z, f.q a b ≤ r → f.q b c ≤ z → f.q a c ≤ r+z

/-- A per-step bound ε need not be zero. The resulting budget for the
feature distance from its target is ε + (ε + ... + initial). -/
def budget (eps initial : R) : Nat → R
  | 0 => initial
  | n+1 => eps + budget eps initial n

theorem drift (safe : m.Safe) (triangle : f.Triangle) (eps : R)
    (localBound : ∀ s, m.region s → ∀ u, f.q (f.p (m.step s u)) (f.p s) ≤ eps)
    (s : S) (hs : m.region s) (us : List (X × D))
    (initial : R) (goal : Y) (start : f.q (f.p s) goal ≤ initial) :
    f.q (f.p (m.run s us)) goal ≤ budget eps initial us.length := by
  have swap : ∀ n b, budget eps (eps+b) n = eps + budget eps b n := by
    intro n
    induction n with
    | zero => intro b; rfl
    | succ n ih => intro b; rw [budget,ih,budget]
  induction us generalizing s initial with
  | nil => exact start
  | cons u us ih =>
    rw [List.length_cons,budget,←swap]
    exact ih _ (safe s hs u.1 u.2).2 _ (triangle _ _ _ _ _ (localBound s hs u) start)

/-- A class centre is one training feature. A reading may include sensor
error after the last update. The admissible answer is unique when the
prototype distances exceed twice the total budget. -/
def Answer (centre : L → Y) (radius : R) (observed : Y) (l : L) :=
  f.q observed (centre l) ≤ radius

theorem unique (triangle : f.Triangle) (symm : ∀ x y, f.q x y = f.q y x)
    (centre : L → Y) (r : R)
    (apart : ∀ i j, f.q (centre i) (centre j) ≤ r+r → i = j)
    (x : Y) (i j : L) (a : f.Answer centre r x i) (b : f.Answer centre r x j) : i = j := by
  apply apart
  have back : f.q (centre i) x ≤ r := by rw [symm]; exact a
  exact triangle _ _ _ _ _ back b

theorem robust_transfer (safe : m.Safe) (triangle : f.Triangle)
    (symm : ∀ x y, f.q x y = f.q y x)
    (eps initial noise : R)
    (localBound : ∀ s, m.region s → ∀ u, f.q (f.p (m.step s u)) (f.p s) ≤ eps)
    (centre : L → Y) (s : S) (hs : m.region s) (us : List (X × D))
    (label : L) (start : f.q (f.p s) (centre label) ≤ initial)
    (x : Y) (err : f.q x (f.p (m.run s us)) ≤ noise)
    (apart : ∀ i j, f.q (centre i) (centre j) ≤
      (noise + budget eps initial us.length) + (noise + budget eps initial us.length) → i = j) :
    m.maintained s us ∧ ∀ j,
      f.Answer centre (noise + budget eps initial us.length) x j ↔ j = label := by
  have h := f.drift safe triangle eps localBound s hs us initial (centre label) start
  have yes : f.Answer centre (noise + budget eps initial us.length) x label :=
    triangle _ _ _ _ _ err h
  refine ⟨(m.invariant safe s hs us).1,?_⟩
  intro j
  constructor
  · exact fun a => f.unique triangle symm centre _ apart x j label a yes
  · intro equal
    rw [equal]
    exact yes

end Signal

/-! ## A controlled two-register example

Write h for an output and c for a cache entry. The uncontrolled map
exchanges them. A control a enters as (+a,-a). Their sum carries the
task and the difference encodes a new observation. The two roles share
the same registers. Coordinates are in integer units of any fixed size.
-/
namespace Registers

abbrev State := Int × Int

def distance (x y : Int) := if x ≤ y then y-x else x-y

def total (s : State) := s.1 + s.2

def gap (s t : State) := distance s.1 t.1 + distance s.2 t.2

def offset (w : Int) (x : Bool) := if x then w else -w

def encode (w k : Int) (x : Bool) : State := (k + offset w x,k - offset w x)

theorem represented (w k : Int) (b : Bool) : total (encode w k b) = k+k := by
  simp only [total,encode]
  omega

def shift (s : State) (a : Int) : State := (s.2+a,s.1-a)

def control (w : Int) : Loop State Bool Int Unit where
  action := fun s x => (s.1-s.2)/2 + offset w x
  update := fun s _ a _ => shift s a
  region := fun s => ∃ k x, s = encode w k x
  passes := fun s x a _ => distance a 0 ≤ w+w ∧
    distance (shift s a).1 (shift s a).2 = w+w ∧
    (shift s a).1 - (shift s a).2 = offset w x + offset w x

theorem next (w k : Int) (b x : Bool) (d : Unit) :
    (control w).step (encode w k b) (x,d) = encode w k x := by
  apply Prod.ext <;> simp only [Loop.step,control,encode,shift] <;> omega

theorem safe (w : Int) (hw : 0 ≤ w) : (control w).Safe := by
  rintro _ ⟨k,b,rfl⟩ x d
  refine ⟨?_,k,x,next w k b x d⟩
  change distance ((control w).action _ _) 0 ≤ w+w ∧
    distance ((control w).step (encode w k b) (x,d)).1
      ((control w).step (encode w k b) (x,d)).2 = w+w ∧
    ((control w).step (encode w k b) (x,d)).1 -
      ((control w).step (encode w k b) (x,d)).2 = _
  rw [next]
  cases b <;> cases x <;> simp [control,encode,offset,distance] <;> split <;> split <;> omega

theorem sum_invariant (s : State) (a : Int) : total (shift s a) = total s := by
  simp only [total,shift]
  omega

theorem observed (s t : State) : distance (total s) (total t) ≤ gap s t := by
  simp only [gap,total,distance]
  split <;> split <;> split <;> omega

def signal (w : Int) : Signal (control w) Int Int where
  p := total
  q := distance
  d := gap
  order := ⟨by intro x; omega,by intro x y z h g; omega,by intro x y h g; omega⟩
  observed := fun s t _ _ => observed s t

theorem keeps (w : Int) : (signal w).Retains := by
  intro s _ u
  exact sum_invariant s ((control w).action s u.1)

theorem tight (w i j : Int) (x : Bool) :
    gap (encode w i x) (encode w j x) =
      distance (total (encode w i x)) (total (encode w j x)) := by
  simp only [gap,distance,total,encode]
  split <;> split <;> split <;> omega

/-- After one observation, the full gap is precisely the task gap.
All perturbations that affected only the old input have vanished. -/
theorem exact_step (w : Int) (s t : State)
    (hs : (control w).region s) (ht : (control w).region t) (u : Bool × Unit) :
    gap ((control w).step s u) ((control w).step t u) = distance (total s) (total t) := by
  obtain ⟨i,b,rfl⟩ := hs
  obtain ⟨j,c,rfl⟩ := ht
  obtain ⟨x,d⟩ := u
  rw [next,next,tight]
  simp only [represented]

theorem shrinks (w : Int) : (signal w).Nonexpanding := by
  intro s t hs ht u
  change gap _ _ ≤ gap s t
  rw [exact_step w s t hs ht u]
  exact observed s t

theorem lifetime (w i j : Int) (hw : 0 ≤ w) (x : Bool) (us : List (Bool × Unit)) :
    gap ((control w).run (encode w i x) us) ((control w).run (encode w j x) us) =
      gap (encode w i x) (encode w j x) :=
  (signal w).neutral (safe w hw) (shrinks w) (keeps w) _ _
     ⟨i,x,rfl⟩ ⟨j,x,rfl⟩ (tight w i j x) us

/-- A head is trained on one orientation per label. Its answers extend
to both orientations after every possible stream, while the control
budget, constant difference magnitude and new input code all hold. -/
theorem unseen_orientation (w : Int) (hw : 0 ≤ w) (training : Bool → Bool)
    (value : Bool → Int) (head : Int → Bool)
    (fit : ∀ b, head (total (encode w (value b) (training b))) = b)
    (label x : Bool) (us : List (Bool × Unit)) :
    (control w).maintained (encode w (value label) x) us ∧
    head (total ((control w).run (encode w (value label) x) us)) = label := by
  have h : (control w).region (encode w (value label) x) := ⟨_,_,rfl⟩
  refine ⟨((control w).invariant (safe w hw) _ h us).1,?_⟩
  have memory := (signal w).read (safe w hw) (keeps w) _ h us
  change total _ = total _ at memory
  rw [memory]
  simpa only [represented] using fit label

/-- Two examples suffice for a concrete nonconstant head. -/
def value (b : Bool) : Int := if b then 3 else -3

theorem fitted (w : Int) (b : Bool) :
    decide (0 < total (encode w (value b) b)) = b := by
  cases b <;> simp [total,encode,value] <;> omega

theorem answers (w : Int) (hw : 0 < w) (b : Bool) (us : List (Bool × Unit)) :
    (control w).maintained (encode w (value b) (!b)) us ∧
    decide (0 < total ((control w).run (encode w (value b) (!b)) us)) = b :=
  unseen_orientation w (by omega) id value (fun z => decide (0 < z)) (fitted w) b (!b) us

/-- The same head tolerates errors of five integer units for every
delay. Six units would allow both labels to produce zero. -/
theorem noisy (w : Int) (hw : 0 ≤ w) (b x : Bool) (us : List (Bool × Unit)) (z : Int)
    (noise : distance z (total ((control w).run (encode w (value b) x) us)) ≤ 5) :
    decide (0 < z) = b := by
  have h : (control w).region (encode w (value b) x) := ⟨_,_,rfl⟩
  have memory := (signal w).read (safe w hw) (keeps w) _ h us
  change total _ = total _ at memory
  rw [memory,represented] at noise
  cases b <;> simp [distance,value] at noise <;> simp <;> split at noise <;> omega

theorem collision (w : Int) (head : Int → Bool) :
    ∃ b : Bool, distance 0 (total (encode w (value b) b)) ≤ 6 ∧ head 0 ≠ b := by
  refine ⟨!(head 0),?_,?_⟩
  · rw [represented]
    cases head 0 <;> decide
  · cases head 0 <;> decide

end Registers

#print axioms Loop.invariant
#print axioms Signal.upper
#print axioms Signal.read
#print axioms Signal.lower
#print axioms Signal.neutral
#print axioms Signal.transfer
#print axioms Signal.drift
#print axioms Signal.unique
#print axioms Signal.robust_transfer
#print axioms Registers.represented
#print axioms Registers.next
#print axioms Registers.safe
#print axioms Registers.sum_invariant
#print axioms Registers.observed
#print axioms Registers.keeps
#print axioms Registers.tight
#print axioms Registers.exact_step
#print axioms Registers.shrinks
#print axioms Registers.lifetime
#print axioms Registers.unseen_orientation
#print axioms Registers.fitted
#print axioms Registers.answers
#print axioms Registers.noisy
#print axioms Registers.collision

end Transmission
