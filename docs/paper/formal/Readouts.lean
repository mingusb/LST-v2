import Init

/-!
# What does a liquid's inductive bias allow a trained readout to infer?

Maass, Natschläger and Markram (2002), §§8–9, Fig. 8.
All variables below are deterministic. A history u can include the current
time. The state is free to keep changing inside a readout class.
The six fitted responses plotted in the article are empirical observations.
-/
namespace Readouts

variable {U S Z Y I : Type}

/-- Training and test histories need only be points of the same input space. -/
def Fits (train : U → Prop) (target : U → Y) (predict : U → Y) : Prop :=
  ∀ u, train u → predict u = target u

/-- Histories the representation identifies must agree in the answer needed.
Different tasks can choose different features of the same liquid state. -/
def Compatible (feature : U → Z) (target : U → Y) : Prop :=
  ∀ u v, feature u = feature v → target u = target v

/-- This conclusion holds for every fitting head on the given features.
The feature map is fixed independently of the free choice of head. -/
def Forced (feature : U → Z) (train : U → Prop) (target : U → Y) (u : U) : Prop :=
  ∀ head : Z → Y, Fits train target (fun v => head (feature v)) →
    head (feature u) = target u

theorem class_transfer (feature : U → Z) (train : U → Prop) (target : U → Y)
    (u : U) (witness : ∃ v, train v ∧ feature v = feature u ∧ target v = target u) :
    Forced feature train target u := by
  obtain ⟨v, seen, same, right⟩ := witness
  intro head fit
  calc
    head (feature u) = head (feature v) := congrArg head same.symm
    _ = target v := fit v seen
    _ = target u := right

/-- Exact converse for unrestricted heads on fixed features. A fit must
exist, so an inconsistent training set cannot make the conclusion vacuous.
The output type must have at least two alternatives. -/
theorem forced_iff (feature : U → Z) (train : U → Prop) (target : U → Y)
    (canFit : ∃ h : Z → Y, Fits train target (fun v => h (feature v)))
    (alternative : ∀ y : Y, ∃ y', y' ≠ y) (u : U) :
    Forced feature train target u ↔
      ∃ v, train v ∧ feature v = feature u ∧ target v = target u := by
  let _ : DecidableEq Z := fun _ _ => Classical.propDecidable _
  constructor
  · intro forced
    obtain ⟨h, fit⟩ := canFit
    by_cases seen : ∃ v, train v ∧ feature v = feature u
    · obtain ⟨v, mem, eq⟩ := seen
      exact ⟨v, mem, eq, (fit v mem).symm.trans ((congrArg h eq).trans (forced h fit))⟩
    · obtain ⟨other, wrong⟩ := alternative (target u)
      let bad : Z → Y := fun z => if z = feature u then other else h z
      have ok : Fits train target (fun v => bad (feature v)) := by
        intro v t
        have ne : feature v ≠ feature u := fun e => seen ⟨v, t, e⟩
        exact (if_neg ne).trans (fit v t)
      have badEq : bad (feature u) = other := if_pos rfl
      exact (wrong (badEq.symm.trans (forced bad ok))).elim
  · exact class_transfer feature train target u

/-- Each task may use a different example and a different projection of
the very same internal state. No equality of full states is used. -/
theorem parallel (state : U → S) (feature : I → S → Z)
    (train : U → Prop) (target : I → U → Y)
    (compatible : ∀ i, Compatible (fun u => feature i (state u)) (target i))
    (u : U) (covered : ∀ i, ∃ v, train v ∧ feature i (state v) = feature i (state u))
    (head : I → Z → Y)
    (fit : ∀ i, Fits train (target i) (fun v => head i (feature i (state v)))) :
    ∀ i, head i (feature i (state u)) = target i u := by
  intro i
  obtain ⟨v, mem, eq⟩ := covered i
  exact class_transfer (fun v => feature i (state v)) train (target i) u
    ⟨v, mem, eq, compatible i v u eq⟩ (head i) (fit i)

/-- Numerical version. Within a task the response can vary by r,
the training error is at most e and the two required answers differ by
at most b. Bounds can be real numbers or any additive error scale. -/
theorem transfer_bound {E : Type} [Add E] (near : E → Y → Y → Prop)
    (chain : ∀ r e x y z, near r x y → near e y z → near (r + e) x z)
    (p target : U → Y) (u v : U) (r e b : E)
    (response : near r (p u) (p v)) (fit : near e (p v) (target v))
    (task : near b (target v) (target u)) :
    near ((r + e) + b) (p u) (target u) :=
  chain _ _ _ _ _ (chain _ _ _ _ _ response fit) task

/-! ## New values as well as invariant responses

An exact linear combination of training states can predict a new value
even if no training target equals it. The same coefficients must describe
the task value. The difference between two readouts that agree on training
data vanishes on the span of the training states.
-/
namespace Linear

variable {K : Type}
structure Ops (K S : Type) where
  zero : S
  add : S → S → S
  scale : K → S → S

def combination (A : Ops K S) (z : U → S) : List (K × U) → S
  | [] => A.zero
  | (w, v) :: rest => A.add (A.scale w (z v)) (combination A z rest)

structure Preserves (A : Ops K S) (B : Ops K Y) (read : S → Y) : Prop where
  zero : read A.zero = B.zero
  add : ∀ a b, read (A.add a b) = B.add (read a) (read b)
  scale : ∀ w a, read (A.scale w a) = B.scale w (read a)

theorem propagate (A : Ops K S) (B : Ops K Y) (read : S → Y)
    (linear : Preserves A B read) (z : U → S) (target : U → Y)
    (train : U → Prop) (fit : Fits train target (fun u => read (z u)))
    (c : List (K × U)) (used : ∀ p, p ∈ c → train p.2) :
    read (combination A z c) = combination B target c := by
  induction c with
  | nil => exact linear.zero
  | cons p ps ih =>
    obtain ⟨w, v⟩ := p
    have here : train v := used (w,v) (List.Mem.head _)
    have tail : ∀ p, p ∈ ps → train p.2 := fun p h => used p (List.Mem.tail _ h)
    simp only [combination, linear.add, linear.scale, fit v here, ih tail]

theorem new_value (A : Ops K S) (B : Ops K Y) (read : S → Y)
    (linear : Preserves A B read) (z : U → S) (target : U → Y)
    (train : U → Prop) (fit : Fits train target (fun u => read (z u)))
    (c : List (K × U)) (used : ∀ p, p ∈ c → train p.2) (u : U)
    (state : z u = combination A z c) (task : target u = combination B target c) :
    read (z u) = target u := by
  rw [state, task]
  exact propagate A B read linear z target train fit c used

end Linear

/-! ## Maass, Natschläger and Markram (2002), Figure 8

Numbers below are in Hz for A and B, half-Hz units for f and degrees
for phase. We check membership of the particular reported values using
integer endpoints. These tests do not discretise the training generator.
They concern the parameters of the experiment, not the support of the
random spike sequences conditional on those parameters.
-/
namespace Figure8

def level (n : Nat) : Prop := n ≤ 30 ∨ (70 ≤ n ∧ n ≤ 100)
def frequency (twiceHz : Nat) : Prop :=
  (1 ≤ twiceHz ∧ twiceHz ≤ 2) ∨ (6 ≤ twiceHz ∧ twiceHz ≤ 10)

inductive Event where
  | switch13 | burst | switch12 | pattern
  deriving DecidableEq

open Event

structure Protocol where
  baseHz : Nat
  amplitudeHz : Nat
  doubleFrequency : Nat
  phaseDegrees : Nat

def testSettings : Protocol := ⟨50, 50, 2*2, 180⟩

theorem novel_protocol :
    ¬level testSettings.baseHz ∧ ¬level testSettings.amplitudeHz ∧
    ¬frequency testSettings.doubleFrequency ∧ testSettings.phaseDegrees ≠ 0 ∧
    [burst, switch13, switch12] ≠ [switch13, burst, switch12] := by
  unfold level frequency
  decide

inductive Task where
  | rate30 | activity200 | patternMatch | rateSwitch | coinc13 | coinc12
  deriving DecidableEq

/-- A history stores four spike streams by channel and lag from the
observation time. A bin is one millisecond. -/
abbrev History := Fin 4 → Nat → Nat

def count (s : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n+1 => count s n + s n

def allChannels (u : History) (lag : Nat) :=
  u 0 lag + u 1 lag + u 2 lag + u 3 lag

/-- Leave detector tolerances and units as parameters. Their exact
implementation is not supplied by the figure caption. The first input
channel has index 0. -/
structure Detectors (Y : Type) where
  rate : Nat → Y
  activity : Nat → Y
  patternMatch : History → Y
  rateSwitch : History → Y
  coincidence : (Nat → Nat) → (Nat → Nat) → Nat → Y

def target (d : Detectors Y) (task : Task) (u : History) : Y :=
  match task with
  | .rate30 => d.rate (count (allChannels u) 30)
  | .activity200 => d.activity (count (allChannels u) 200)
  | .patternMatch => d.patternMatch u
  | .rateSwitch => d.rateSwitch u
  | .coinc13 => d.coincidence (u 0) (u 2) 75
  | .coinc12 => d.coincidence (u 0) (u 1) 75

/-- An example can contribute an observation at any training time. -/
def observed (sample : Fin 150 → Nat → History) (u : History) :=
  ∃ i t, sample i t = u

/-- A sufficient condition for correct simultaneous prediction over the
entire sampled trace. Each task has its own readout classes and training
witness. The reported curves alone do not establish these hypotheses. -/
theorem six_tasks (d : Detectors Y) (sample : Fin 150 → Nat → History)
    (test : Fin 2000 → History) (liquid : History → S)
    (feature : Task → S → Z) (read : Task → Z → Y)
    (compatible : ∀ i, Compatible (fun u => feature i (liquid u)) (target d i))
    (covered : ∀ t i, ∃ a b, feature i (liquid (sample a b)) = feature i (liquid (test t)))
    (fit : ∀ i, Fits (observed sample) (target d i) (fun v => read i (feature i (liquid v)))) :
    ∀ t i, read i (feature i (liquid (test t))) = target d i (test t) := by
  intro t
  apply parallel liquid feature (observed sample) (target d) compatible (test t) _ read fit
  intro i
  obtain ⟨a, b, eq⟩ := covered t i
  exact ⟨sample a b, ⟨a,b,rfl⟩, eq⟩

/-- A fully explicit recombination example, separate from the spike data.
Only the all-low and all-high vectors are shown. The test vector may
combine the six binary attributes in any way, using the same alphabet.
The architecture restricts each head to its own attribute. -/
def training (v : Task → Bool) := ∃ b, v = fun _ => b
def mixed (i : Task) := decide (i = Task.rate30)

theorem combination_unseen : ¬training mixed := by
  intro h
  obtain ⟨b, eq⟩ := h
  have a : true = b := congrFun eq Task.rate30
  have c : false = b := congrFun eq Task.activity200
  exact Bool.noConfusion (a.trans c.symm)

theorem combination_forced (v : Task → Bool) (i : Task) :
    Forced (fun u => u i) training (fun u => u i) v :=
  class_transfer _ _ _ _ ⟨(fun _ => v i), ⟨v i,rfl⟩, rfl, rfl⟩

theorem same_data_free_head (i : Task) :
    ¬Forced (fun u => u) training (fun u => u i) mixed := by
  have alt : ∀ b : Bool, ∃ b', b' ≠ b := by
    intro b
    cases b
    · exact ⟨true, by decide⟩
    · exact ⟨false, by decide⟩
  intro f
  have fit : Fits training (fun u => u i) (fun u => u i) := fun _ _ => rfl
  obtain ⟨v, seen, eq, _⟩ :=
    (forced_iff (fun u => u) training (fun u => u i) ⟨fun u => u i,fit⟩ alt mixed).mp f
  exact combination_unseen (eq ▸ seen)

end Figure8
/-! ## Retention of an informative contrast

We test both implications on one recurrent family with two input
coordinates and the same task, training pairs and admissible readouts.
After the input pulse, the two trials have identical zero drive.
All computations use exact numerators. At step k the denominator is 2^k.
Multiplying the initial denominator by any common positive integer gives
arbitrarily small perturbations with exactly the same gain.
-/
namespace Sensitivity

inductive Axis where
  | signal | context
  deriving DecidableEq

abbrev Plane := Nat × Nat

def component (a : Axis) (z : Plane) :=
  match a with
  | .signal => z.1
  | .context => z.2

def along (a : Axis) (x : Nat) : Plane :=
  match a with
  | .signal => (x,0)
  | .context => (0,x)

/-- One application of (g/2) times the coordinate projection. -/
def step (a : Axis) (g : Nat) (z : Plane) : Plane := along a (g * component a z)

def run (a : Axis) (g : Nat) (z : Plane) : Nat → Plane
  | 0 => z
  | n+1 => step a g (run a g z n)

theorem component_along (a : Axis) (x : Nat) : component a (along a x) = x := by
  cases a <;> rfl

theorem state_power (a : Axis) (g : Nat) (z : Plane) (n : Nat) :
    run a g z (n+1) = along a (g^(n+1) * component a z) := by
  induction n with
  | zero => simp [run, step]
  | succ n ih =>
    rw [run, ih, step, component_along, Nat.pow_succ _ (n+1), Nat.mul_comm (g^(n+1)) g,
      Nat.mul_assoc]

def gap (x y : Nat) := (x-y) + (y-x)
def distance (x y : Plane) := max (gap x.1 y.1) (gap x.2 y.2)

theorem gap_mul (g x y : Nat) : gap (g*x) (g*y) = g * gap x y := by
  unfold gap
  rw [Nat.mul_add]
  by_cases h : x ≤ y
  · have e : g*x + g*(y-x) = g*y := by rw [← Nat.mul_add, Nat.add_sub_of_le h]
    have z : g*(x-y) = 0 := by rw [Nat.sub_eq_zero_of_le h, Nat.mul_zero]
    rw [Nat.sub_eq_zero_of_le (Nat.mul_le_mul_left g h), z, ← e, Nat.add_sub_cancel_left]
  · have le : y ≤ x := by omega
    have e : g*y + g*(x-y) = g*x := by rw [← Nat.mul_add, Nat.add_sub_of_le le]
    have z : g*(y-x) = 0 := by rw [Nat.sub_eq_zero_of_le le, Nat.mul_zero]
    rw [Nat.sub_eq_zero_of_le (Nat.mul_le_mul_left g le), z, ← e, Nat.add_sub_cancel_left]

theorem distance_along (a : Axis) (x y : Nat) :
    distance (along a x) (along a y) = gap x y := by
  cases a <;> simp [distance, along, gap]

theorem difference (a : Axis) (g n : Nat) (x y : Plane) :
    distance (run a g x (n+1)) (run a g y (n+1)) =
      g^(n+1) * gap (component a x) (component a y) := by
  rw [state_power, state_power, distance_along, gap_mul]

/-- k is the exact numerator of the worst-case amplification at time
n+1. A unit pair attaining the bound is required, ruling out loose bounds. -/
def GainAt (a : Axis) (g n k : Nat) : Prop :=
  (∀ x y, distance (run a g x (n+1)) (run a g y (n+1)) ≤ k * distance x y) ∧
  ∃ x y, distance x y = 1 ∧ distance (run a g x (n+1)) (run a g y (n+1)) = k

theorem gain (a : Axis) (g n : Nat) : GainAt a g n (g^(n+1)) := by
  constructor
  · intro x y
    rw [difference]
    apply Nat.mul_le_mul_left
    cases a
    · exact Nat.le_max_left _ _
    · exact Nat.le_max_right _ _
  · refine ⟨along a 1, along a 0, ?_, ?_⟩
    · rw [distance_along]
      rfl
    · rw [difference, component_along, component_along]
      exact Nat.mul_one _

theorem gain_unique {a : Axis} {g n k j : Nat} (left : GainAt a g n k)
    (right : GainAt a g n j) : k = j := by
  obtain ⟨x,y,one,hit⟩ := left.2
  obtain ⟨u,v,one',hit'⟩ := right.2
  have lo := right.1 x y
  have hi := left.1 u v
  rw [one, Nat.mul_one, hit] at lo
  rw [one', Nat.mul_one, hit'] at hi
  exact Nat.le_antisymm lo hi

/-- On this constant projection family the one-step gain is the
exponential base at every positive time. A unit base corresponds to
a zero largest exponential growth rate. -/
def Critical (a : Axis) (g : Nat) := GainAt a g 0 2

theorem critical_iff (a : Axis) (g : Nat) : Critical a g ↔ g = 2 := by
  have h : GainAt a g 0 g := by simpa using gain a g 0
  constructor
  · exact fun h' => gain_unique h h'
  · intro e
    subst g
    exact h

theorem all_times (a : Axis) (g : Nat) (c : Critical a g) (n : Nat) :
    GainAt a g n (2^(n+1)) := by
  rw [(critical_iff a g).mp c]
  exact gain _ _ _

/-- Uniform two-sided bounds on an absolute separation, with the
common denominator restored. k is fixed before the time is chosen. -/
def Retained (a : Axis) (g : Nat) (x y : Plane) : Prop :=
  ∃ k : Nat, ∀ n : Nat,
    2^(n+1) ≤ k * distance (run a g x (n+1)) (run a g y (n+1)) ∧
    distance (run a g x (n+1)) (run a g y (n+1)) ≤ k * 2^(n+1)

theorem grows (n : Nat) : n+1 ≤ 2^n := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [Nat.pow_succ]
    omega

theorem weak_gain (g : Nat) (small : g < 2) (n : Nat) : g^n ≤ 1 := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    rw [Nat.pow_succ]
    exact Nat.mul_le_mul ih (show g ≤ 1 by omega)

/-- A lower bound from the first two terms of a binomial expansion. -/
theorem large_gain (g : Nat) (large : 2 < g) (n : Nat) :
    (n+2) * 2^n ≤ 2 * g^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.pow_succ 2, Nat.pow_succ g]
    calc
      (n+1+2) * (2^n * 2) = ((n+1+2)*2) * 2^n := by
        rw [Nat.mul_comm (2^n) 2, Nat.mul_assoc]
      _ ≤ ((n+2)*3) * 2^n := Nat.mul_le_mul_right _ (by omega)
      _ = ((n+2) * 2^n) * 3 := by
        rw [Nat.mul_assoc, Nat.mul_comm 3 (2^n), Nat.mul_assoc]
      _ ≤ (2 * g^n) * g := Nat.mul_le_mul ih (by omega)
      _ = 2 * (g^n * g) := Nat.mul_assoc _ _ _

theorem bounded_iff (g : Nat) :
    (∃ k : Nat, ∀ n : Nat,
      2^(n+1) ≤ k * g^(n+1) ∧ g^(n+1) ≤ k * 2^(n+1)) ↔ g = 2 := by
  constructor
  · rintro ⟨k,h⟩
    by_cases small : g < 2
    · have lo := (h k).1
      have atMost := Nat.mul_le_mul_left k (weak_gain g small (k+1))
      rw [Nat.mul_one] at atMost
      have diverge := grows (k+1)
      omega
    · by_cases large : 2 < g
      · have hi := (h (2*k)).2
        have lower := large_gain g large (2*k+1)
        rw [Nat.add_assoc, Nat.add_mul, Nat.mul_assoc 2 k] at lower
        have positive := grows (2*k+1)
        omega
      · omega
  · intro h
    subst g
    exact ⟨1,fun n => by simp⟩

/-- Two equally available input bits. The remembered answer is the
first bit. At training time both bits agree. -/
abbrev Cue := Bool × Bool
def training (v : Cue) := v.2 = v.1
def answer (v : Cue) := v.1
def bit (v : Bool) : Nat := if v then 1 else 0
def encode (v : Cue) : Plane := (bit v.1,bit v.2)
def state (a : Axis) (g n : Nat) (v : Cue) := run a g (encode v) (n+1)
def decode (z : Plane) : Bool := decide (0 < z.1 + z.2)

/-- The head that detects a nonzero activity in either coordinate is
a single classifier for all horizons. It sees the retained bit. -/
theorem decode_state (a : Axis) (g : Nat) (pos : 0 < g) (n : Nat) (v : Cue) :
    decode (state a g n v) = (match a with | .signal => v.1 | .context => v.2) := by
  have p : 0 < g^(n+1) := Nat.pow_pos pos
  obtain ⟨x,y⟩ := v
  cases a <;> cases x <;> cases y <;>
    simp [decode,state,state_power,along,component,encode,bit,p]

theorem training_fit (a : Axis) (g : Nat) (pos : 0 < g) (n : Nat) :
    Fits training answer (fun v => decode (state a g n v)) := by
  intro v h
  change decode (state a g n v) = answer v
  rw [decode_state a g pos n v]
  cases a
  · rfl
  · exact h

/-- A non-vacuous guarantee for every fitting classifier at every
positive delay. The held-out inputs are the two mismatched pairs. -/
def Transfers (a : Axis) (g : Nat) : Prop :=
  ∀ n, (∃ h : Plane → Bool, Fits training answer (fun v => h (state a g n v))) ∧
    ∀ v, Forced (state a g n) training answer v

theorem signal_transfers (g : Nat) (pos : 0 < g) : Transfers .signal g := by
  intro n
  refine ⟨⟨decode,training_fit _ _ pos _⟩,?_⟩
  intro v
  apply class_transfer
  refine ⟨(v.1,v.1),rfl,?_,rfl⟩
  unfold state
  rw [state_power,state_power]
  rfl

theorem context_fails (g n : Nat) (h : Plane → Bool)
    (fit : Fits training answer (fun v => h (state .context g n v))) :
    h (state .context g n (true,false)) ≠ answer (true,false) := by
  have collision : state .context g n (true,false) = state .context g n (false,false) := by
    unfold state
    rw [state_power,state_power]
    rfl
  have seen : h (state .context g n (false,false)) = false := fit (false,false) rfl
  rw [collision,seen]
  decide

theorem context_never_transfers (g : Nat) : ¬Transfers .context g := by
  intro good
  obtain ⟨⟨h,hf⟩,all⟩ := good 0
  exact context_fails g 0 h hf (all _ h hf)

theorem transfer_iff (a : Axis) (g : Nat) (pos : 0 < g) :
    Transfers a g ↔ a = .signal := by
  cases a
  · exact ⟨fun _ => rfl, fun _ => signal_transfers g pos⟩
  · exact ⟨fun h => (context_never_transfers g h).elim, fun h => Axis.noConfusion h⟩

theorem critical_not_sufficient :
    Critical .context 2 ∧ ¬Transfers .context 2 ∧
    ∀ n, Fits training answer (fun v => decode (state .context 2 n v)) :=
  ⟨(critical_iff _ _).mpr rfl,context_never_transfers 2,training_fit _ _ (by decide)⟩

theorem critical_not_necessary :
    Transfers .signal 1 ∧ ¬Critical .signal 1 :=
  ⟨signal_transfers _ (by decide),fun h => (by decide : (1 : Nat) ≠ 2) ((critical_iff _ _).mp h)⟩

/-- For the predictive coordinate, two-sided retention is exactly
criticality in this family. The pair differs only in the signal. -/
theorem signal_retained_iff (g : Nat) :
    Retained .signal g (1,0) (0,0) ↔ Critical .signal g := by
  rw [critical_iff]
  have e : ∀ n : Nat,
      distance (run .signal g (1,0) (n+1)) (run .signal g (0,0) (n+1)) = g^(n+1) := by
    intro n
    rw [difference]
    exact Nat.mul_one _
  simp only [Retained, e]
  exact bounded_iff g

/-- The correct joint statement: strong retention of the task contrast
is equivalent to transfer plus criticality, for this recurrent family. -/
theorem robust_transfer_iff (a : Axis) (g : Nat) (pos : 0 < g) :
    Retained a g (1,0) (0,0) ↔ Transfers a g ∧ Critical a g := by
  cases a
  · rw [signal_retained_iff]
    exact ⟨fun h => ⟨signal_transfers g pos,h⟩, fun h => h.2⟩
  · constructor
    · rintro ⟨k,h⟩
      have impossible := (h 0).1
      rw [difference] at impossible
      have z : gap (component .context (1,0)) (component .context (0,0)) = 0 := rfl
      rw [z, Nat.mul_zero, Nat.mul_zero] at impossible
      exact (Nat.not_succ_le_zero 1 impossible).elim
    · exact fun h => (context_never_transfers g h.1).elim

end Sensitivity

#print axioms class_transfer
#print axioms forced_iff
#print axioms parallel
#print axioms transfer_bound
#print axioms Linear.propagate
#print axioms Linear.new_value
#print axioms Figure8.novel_protocol
#print axioms Figure8.six_tasks
#print axioms Figure8.combination_unseen
#print axioms Figure8.combination_forced
#print axioms Figure8.same_data_free_head
#print axioms Sensitivity.component_along
#print axioms Sensitivity.state_power
#print axioms Sensitivity.gap_mul
#print axioms Sensitivity.distance_along
#print axioms Sensitivity.difference
#print axioms Sensitivity.gain
#print axioms Sensitivity.gain_unique
#print axioms Sensitivity.critical_iff
#print axioms Sensitivity.all_times
#print axioms Sensitivity.grows
#print axioms Sensitivity.weak_gain
#print axioms Sensitivity.large_gain
#print axioms Sensitivity.bounded_iff
#print axioms Sensitivity.decode_state
#print axioms Sensitivity.training_fit
#print axioms Sensitivity.signal_transfers
#print axioms Sensitivity.context_fails
#print axioms Sensitivity.context_never_transfers
#print axioms Sensitivity.transfer_iff
#print axioms Sensitivity.critical_not_sufficient
#print axioms Sensitivity.critical_not_necessary
#print axioms Sensitivity.signal_retained_iff
#print axioms Sensitivity.robust_transfer_iff

end Readouts
