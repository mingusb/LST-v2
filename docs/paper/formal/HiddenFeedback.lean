import Init

/-!
# A one-step self-connection on a hidden layer

The stored signal is the layer's own hidden activation. No prediction, label,
or target participates in the connection. One discrete tick is one update.

There are two logically separate results. Feedback has one definition for
arbitrary hidden layers. A uniform approximation theorem (UAT) for an open
three-layer network then gives a single recurrent network for an entire
bounded horizon. The UAT is an explicit hypothesis, not a new Lean axiom.
-/
namespace HiddenFeedback

/-- No readout appears in this definition. Both ends of the tap have type H. -/
def selfConnect {X H : Type} {U : Type} (drive : X → U) (tap : H → H)
    (update : U → H → H) (x : X) (previous : H) : H :=
  update (drive x) (tap previous)

/-- Advance in chronological order. The entire previous hidden vector is stored. -/
def run {X H : Type} (step : X → H → H) (h : H) : List X → H
  | [] => h
  | x :: xs => run step (step x h) xs

/-- An exact change of representation of the hidden output commutes with
adding the self-connection. No approximation theorem is required here. -/
theorem selfConnect_commutes {X H J : Type} (encode : H → J)
    (u : X → H) (v : X → J) (r : H → H) (s : J → J)
    (a : H → H → H) (b : J → J → J)
    (hu : ∀ x, encode (u x) = v x)
    (hr : ∀ h, encode (r h) = s (encode h))
    (ha : ∀ i j, encode (a i j) = b (encode i) (encode j)) :
    ∀ x h, encode (selfConnect u r a x h) = selfConnect v s b x (encode h) := by
  intro x h
  unfold selfConnect
  rw [ha, hu, hr]

/-- A commuting square for a single tick gives one for every finite run. -/
theorem run_commutes {X H J : Type} (encode : H → J) (f : X → H → H)
    (g : X → J → J) (step : ∀ x h, encode (f x h) = g x (encode h))
    (h : H) (xs : List X) : encode (run f h xs) = run g (encode h) xs := by
  induction xs generalizing h with
  | nil => rfl
  | cons x xs ih =>
    simp only [run, ih, step]

/-! ## Eliminating an intermediate activation

These are two particular cuts of a feedback path. They identify the shared
operation on hidden activations. They do not equate the two original clocks,
turn an equilibrium into an iterate, or postulate equal learned parameters.
-/

/-- If an intermediate activation is determined by the previous hidden
output, one can eliminate it exactly. The resulting map tap : H → H is
generally nonlinear even if the feedback weights themselves are linear. -/
theorem eliminate_intermediate {X U H Z : Type}
    (drive : X → U) (source : H → Z) (wire : H → Z → H)
    (mix : U → H → H) (x : X) (h next : H) :
    (∃ z, z = source h ∧ next = mix (drive x) (wire h z)) ↔
      next = selfConnect drive (fun prev => wire prev (source prev)) mix x h := by
  constructor
  · intro witness
    obtain ⟨z, eq, result⟩ := witness
    rw [eq] at result
    exact result
  · intro result
    exact ⟨source h, rfl, result⟩

/-- Mozer et al., equations (1)-(2). Fix the other positions and cache for
this update. d is the hidden destination activation, and deep d the source.
scaleBack includes the coefficient and the norm adjustment. The two d's on
the right denote the same destination before the residual update. -/
theorem mozer_destination {H Z : Type} [Add H]
    (deep : H → Z) (scaleBack : H → Z → H) (keep : H → H)
    (d next : H) :
    (∃ z, z = deep d ∧ next = scaleBack d z + keep d) ↔
    next = selfConnect keep (fun prev => scaleBack prev (deep prev))
      (fun base back => back + base) d d :=
  eliminate_intermediate keep deep scaleBack (fun base back => back + base) d d next

/-- O'Reilly, table 2, free phase. Hidden h and output o are reciprocal.
Eliminating o is exact at equilibrium. The equivalence makes no claim
about the integration schedule or convergence to this fixed point. -/
theorem generec_free_hidden {X H O : Type} [Add H]
    (drive : X → H) (output : H → O) (back : O → H)
    (act : H → H) (x : X) (h : H) :
    (∃ o, o = output h ∧ h = act (drive x + back o)) ↔
      h = selfConnect drive (fun prev => back (output prev))
        (fun base returned => act (base + returned)) x h :=
  eliminate_intermediate drive output (fun _ o => back o)
    (fun base returned => act (base + returned)) x h h

/-- In the clamped phase the fixed target replaces the free output. This
separate result records precisely which dependence on h disappears. -/
theorem generec_clamped {X H O : Type} [Add H]
    (drive : X → H) (back : O → H) (target : O) (act : H → H)
    (x : X) (h : H) :
    selfConnect drive (fun _ => back target)
      (fun base returned => act (base + returned)) x h = act (drive x + back target) := rfl

abbrev Vec (R : Type) (n : Nat) := Fin n → R
def vadd {R : Type} [Add R] {n : Nat} (u v : Vec R n) : Vec R n := fun i => u i + v i
def scale {R : Type} [Mul R] {n : Nat} (c : R) (u : Vec R n) : Vec R n := fun i => c * u i
def zero {R : Type} [OfNat R 0] (n : Nat) : Vec R n := fun _ => 0

/-- Weight matrices are represented by their action on finite vectors. -/
structure Linear (R : Type) [OfNat R 0] [Add R] [Mul R] (m n : Nat) where
  apply : Vec R m → Vec R n
  additive : ∀ u v, apply (vadd u v) = vadd (apply u) (apply v)
  homogeneous : ∀ c u, apply (scale c u) = scale c (apply u)
  preserves_zero : apply (zero m) = zero n

variable {R : Type} [OfNat R 0] [Add R] [Mul R] {p d m n : Nat}

def Linear.comp (B : Linear R n d) (A : Linear R m n) : Linear R m d where
  apply h := B.apply (A.apply h)
  additive u v := (congrArg B.apply (A.additive u v)).trans (B.additive _ _)
  homogeneous c u := (congrArg B.apply (A.homogeneous c u)).trans (B.homogeneous _ _)
  preserves_zero := (congrArg B.apply A.preserves_zero).trans B.preserves_zero

/-- Input (x,s), one hidden layer of arbitrary finite width, linear decoder D. -/
structure ThreeLayer (R : Type) [OfNat R 0] [Add R] [Mul R] (p d : Nat) where
  width : Nat
  Wx : Linear R p width
  Ws : Linear R d width
  bias : Vec R width
  D : Linear R width d

/-- The hidden output of this layer is fed back to that same layer. -/
structure SelfLayer (R : Type) [OfNat R 0] [Add R] [Mul R] (p m : Nat) where
  Wx : Linear R p m
  Whh : Linear R m m
  bias : Vec R m

def activate (σ : R → R) (bias a b : Vec R m) : Vec R m :=
  fun i => σ ((a i + b i) + bias i)

def SelfLayer.step (L : SelfLayer R p m) (σ : R → R) :
    Vec R p → Vec R m → Vec R m :=
  selfConnect L.Wx.apply L.Whh.apply (activate σ L.bias)

/-- The direct hidden-to-hidden edge, in coordinates. -/
theorem same_hidden_layer (L : SelfLayer R p m) (σ : R → R)
    (x : Vec R p) (h : Vec R m) (i : Fin m) :
    L.step σ x h i = σ ((L.Wx.apply x i + L.Whh.apply h i) + L.bias i) := rfl

def ThreeLayer.eval (B : ThreeLayer R p d) (σ : R → R)
    (x : Vec R p) (s : Vec R d) : Vec R d :=
  B.D.apply (activate σ B.bias (B.Wx.apply x) (B.Ws.apply s))

/-- Fold the observation map D into the state weights. The resulting
matrix is square on the SAME m-dimensional hidden layer. D is used in the
proof to read a representation. It need not be a node in the return path. -/
def ThreeLayer.close (B : ThreeLayer R p d) : SelfLayer R p B.width where
  Wx := B.Wx
  Whh := B.Ws.comp B.D
  bias := B.bias

theorem fold_weights (B : ThreeLayer R p d) (σ : R → R) (x : Vec R p) (h : Vec R B.width) :
    B.D.apply (B.close.step σ x h) = B.eval σ x (B.D.apply h) := rfl

theorem close_exact (B : ThreeLayer R p d) (σ : R → R) (h : Vec R B.width)
    (xs : List (Vec R p)) :
    B.D.apply (run (B.close.step σ) h xs) = run (B.eval σ) (B.D.apply h) xs :=
  run_commutes B.D.apply (B.close.step σ) (B.eval σ) (fold_weights B σ) h xs

/-! ## Uniform control of closed trajectories

Interpret Near k as a distance at most 2⁻ᵏ in the chosen norm. The three
fields below are all the distance facts needed by the proof. This allows
the same theorem to be used with other nested error budgets as well.
-/

structure Precision (S : Type) where
  Near : Nat → S → S → Prop
  refl : ∀ k a, Near k a a
  weaken : ∀ {j k a b}, k ≤ j → Near j a b → Near k a b
  join : ∀ {k a b c}, Near (k+1) a b → Near (k+1) b c → Near k a c

variable {X S : Type}

def Allowed (A : X → Prop) : List X → Prop
  | [] => True
  | x :: xs => A x ∧ Allowed A xs

def Close (P : Precision S) (A : X → Prop) (K : S → Prop)
    (F G : X → S → S) (j : Nat) : Prop :=
  ∀ x s, A x → K s → P.Near j (F x s) (G x s)

/-- Uniform continuity in the hidden argument, uniformly over allowed inputs.
The margin ensures that approximate states remain in the UAT domain. -/
structure Safe (P : Precision S) (A : X → Prop) (K : S → Prop)
    (F : X → S → S) : Prop where
  continuous : ∀ k, ∃ j, ∀ x s t, A x → K s → K t →
    P.Near j s t → P.Near k (F x s) (F x t)
  margin : ∃ r, ∀ x s u, A x → K s → P.Near r (F x s) u → K u

/-- A single open-step accuracy works for all inputs, all prefixes through
the chosen horizon and all close initial states. The two simulations each
use their own last state. The proof never substitutes a teacher's state. -/
theorem uniform_horizon (P : Precision S) (A : X → Prop) (K : S → Prop)
    (F : X → S → S) (safe : Safe P A K F) (horizon k : Nat) :
    ∃ j, ∀ G : X → S → S, Close P A K F G j →
      ∀ xs, Allowed A xs → xs.length ≤ horizon →
      ∀ s t, K s → K t → P.Near j s t →
        P.Near k (run F s xs) (run G t xs) := by
  induction horizon with
  | zero =>
    refine ⟨k, ?_⟩
    intro G _ xs _ hlen s t _ _ h
    cases xs with
    | nil => exact h
    | cons x xs => exact False.elim (Nat.not_succ_le_zero xs.length hlen)
  | succ n ih =>
    obtain ⟨need, advance⟩ := ih
    obtain ⟨prec, uc⟩ := safe.continuous (need+1)
    obtain ⟨rad, invariant⟩ := safe.margin
    let j := max (max k prec) (max rad (need+1))
    have hk : k ≤ j := Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_left _ _)
    have hp : prec ≤ j := Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_left _ _)
    have hr : rad ≤ j := Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
    have hn : need+1 ≤ j := Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)
    refine ⟨j, ?_⟩
    intro G approx xs good hlen s t ks kt h
    cases xs with
    | nil => exact P.weaken hk h
    | cons x xs =>
      have ax : A x := good.1
      have one := approx x t ax kt
      have u := uc x s t ax ks kt (P.weaken hp h)
      have next := P.join u (P.weaken hn one)
      have ks' := invariant x s (F x s) ax ks (P.refl rad _)
      have kt' := invariant x t (G x t) ax kt (P.weaken hr one)
      have enough : Close P A K F G need :=
        fun z a az ka => P.weaken (Nat.le_trans (Nat.le_succ need) hn) (approx z a az ka)
      exact advance G enough xs good.2 (Nat.le_of_succ_le_succ hlen)
        (F x s) (G x t) ks' kt' next

/-! ## The UAT and the hidden self-connection

For real scalars take A and K to specify compact boxes. Take C to be the
continuous functions on A × K. This is the usual uniform UAT in vector
form (obtainable by concatenating finite hidden layers for each output).
No recurrent or rollout approximation is assumed by this hypothesis.
-/

def UniformUAT (σ : R → R) (P : Precision (Vec R d))
    (A : Vec R p → Prop) (K : Vec R d → Prop)
    (C : (Vec R p → Vec R d → Vec R d) → Prop) : Prop :=
  ∀ F, C F → ∀ j, ∃ B : ThreeLayer R p d, Close P A K F (B.eval σ) j

/-- A transformer block can provide the drive and the local nonlinear
update. Its own previous hidden activation returns to the same block.
An input can include a fixed-length context. There is no readout here. -/
structure HiddenBlock (R : Type) [OfNat R 0] [Add R] [Mul R] (p d : Nat) where
  inputWidth : Nat
  drive : Vec R p → Vec R inputWidth
  Whh : Linear R d d
  update : Vec R inputWidth → Vec R d → Vec R d

def HiddenBlock.step (T : HiddenBlock R p d) : Vec R p → Vec R d → Vec R d :=
  selfConnect T.drive T.Whh.apply T.update

def SelfLayer.asBlock (L : SelfLayer R p m) (σ : R → R) : HiddenBlock R p m where
  inputWidth := m
  drive := L.Wx.apply
  Whh := L.Whh
  update := activate σ L.bias

/-- The architecture-specific implementations use literally the same
feedback operator. The equality is of wiring, with parameters supplied. -/
theorem identical_operator (L : SelfLayer R p m) (σ : R → R) :
    (L.asBlock σ).step = L.step σ := rfl

/-- One fixed recurrent three-layer net suffices simultaneously for every
input list of length at most N. Its hidden width and weights are chosen
before the input list. Both hidden layers start at zero. -/
theorem uat_self_connection {σ : R → R} {P : Precision (Vec R d)}
    {A : Vec R p → Prop} {K : Vec R d → Prop}
    {C : (Vec R p → Vec R d → Vec R d) → Prop}
    (uat : UniformUAT σ P A K C)
    (T : HiddenBlock R p d) (continuous : C T.step)
    (safe : Safe P A K T.step) (initial : K (zero d)) (N k : Nat) :
    ∃ B : ThreeLayer R p d,
      ∀ xs, Allowed A xs → xs.length ≤ N →
        P.Near k (run T.step (zero d) xs)
          (B.D.apply (run (B.close.step σ) (zero B.width) xs)) := by
  obtain ⟨j, lift⟩ := uniform_horizon P A K T.step safe N k
  obtain ⟨B, approx⟩ := uat T.step continuous j
  refine ⟨B, ?_⟩
  intro xs good len
  rw [close_exact, B.D.preserves_zero]
  exact lift (B.eval σ) approx xs good len (zero d) (zero d) initial initial (P.refl j _)

/-- A uniformly continuous downstream observation can be read from the
hidden representation. No output is sent to the hidden layer. -/
theorem readout_transfer {σ : R → R} {P : Precision (Vec R d)}
    {A : Vec R p → Prop} {K : Vec R d → Prop}
    {C : (Vec R p → Vec R d → Vec R d) → Prop}
    (uat : UniformUAT σ P A K C)
    (T : HiddenBlock R p d) (continuous : C T.step)
    (safe : Safe P A K T.step) (initial : K (zero d))
    {Y : Type} (Q : Precision Y) (readout : Vec R d → Y)
    (uc : ∀ k, ∃ j, ∀ a b, P.Near j a b → Q.Near k (readout a) (readout b))
    (N k : Nat) :
    ∃ B : ThreeLayer R p d,
      ∀ xs, Allowed A xs → xs.length ≤ N →
        Q.Near k (readout (run T.step (zero d) xs))
          (readout (B.D.apply (run (B.close.step σ) (zero B.width) xs))) := by
  obtain ⟨j, transfer⟩ := uc k
  obtain ⟨B, track⟩ := uat_self_connection uat T continuous safe initial N j
  exact ⟨B, fun xs good len => transfer _ _ (track xs good len)⟩

/-! ## The converse and equality of finite-horizon approximation classes

For the converse the chosen block class must include the feed-forward branch
of a padded residual block, with the attention update disabled. A token may
carry (x, s, 0), the feed-forward branch reads (x,s) and writes to the last
coordinates, and the residual contributes zero on these coordinates.
The final coordinates are the new hidden state. This is an architectural
condition, not a consequence of the UAT.
-/

def Linear.identity (R : Type) [OfNat R 0] [Add R] [Mul R] (n : Nat) :
    Linear R n n where
  apply h := h
  additive _ _ := rfl
  homogeneous _ _ := rfl
  preserves_zero := rfl

def residualBranch (σ : R → R) (B : ThreeLayer R p d) : HiddenBlock R p d where
  inputWidth := p
  drive x := x
  Whh := Linear.identity R d
  update x s := vadd (zero d) (B.eval σ x s)

theorem residual_exact (σ : R → R) (B : ThreeLayer R p d)
    (leftZero : ∀ a : R, 0 + a = a) (xs : List (Vec R p)) :
    run (residualBranch σ B).step (zero d) xs =
    B.D.apply (run (B.close.step σ) (zero B.width) xs) := by
  have h : (residualBranch σ B).step = B.eval σ := by
    funext x s i
    exact leftZero _
  rw [h, close_exact, B.D.preserves_zero]

/-- Uniform on every bounded horizon. The approximant is chosen after the
horizon and tolerance, before any input list is supplied. -/
def Closure (P : Precision S) (A : X → Prop)
    (family : (List X → S) → Prop) (f : List X → S) : Prop :=
  ∀ N k : Nat, ∃ g, family g ∧ ∀ xs, Allowed A xs → xs.length ≤ N → P.Near k (f xs) (g xs)

def BlockFamily (includesBlock : HiddenBlock R p d → Prop) (f : List (Vec R p) → Vec R d) : Prop :=
  ∃ T, includesBlock T ∧ f = run T.step (zero d)

def ShallowFamily (σ : R → R) (f : List (Vec R p) → Vec R d) : Prop :=
  ∃ B : ThreeLayer R p d, f = fun xs => B.D.apply (run (B.close.step σ) (zero B.width) xs)

/-- The class equality, parameterized by the particular block family.
The compact state box may depend on the block. None of the hypotheses
asserts a recurrent simulation or equality of the two closures. -/
theorem finite_horizon_equivalence
    {σ : R → R} {P : Precision (Vec R d)} {A : Vec R p → Prop}
    (includesBlock : HiddenBlock R p d → Prop)
    (box : (Vec R d → Prop) → Prop)
    (C : (Vec R d → Prop) → (Vec R p → Vec R d → Vec R d) → Prop)
    (uat : ∀ K, box K → UniformUAT σ P A K (C K))
    (regular : ∀ T, includesBlock T → ∃ K, box K ∧ C K T.step ∧ Safe P A K T.step ∧ K (zero d))
    (contains : ∀ B : ThreeLayer R p d, includesBlock (residualBranch σ B))
    (leftZero : ∀ a : R, 0 + a = a) :
    Closure P A (BlockFamily includesBlock) = Closure P A (ShallowFamily σ) := by
  funext f
  apply propext
  constructor
  · intro hf N k
    obtain ⟨g, ⟨T, ok, eq⟩, close⟩ := hf N (k+1)
    obtain ⟨K, good, ct, safe, init⟩ := regular T ok
    obtain ⟨B, approx⟩ := uat_self_connection (uat K good) T ct safe init N (k+1)
    refine ⟨_, ⟨B, rfl⟩, ?_⟩
    intro xs ax len
    rw [eq] at close
    exact P.join (close xs ax len) (approx xs ax len)
  · intro hf N k
    obtain ⟨g, ⟨B, eq⟩, close⟩ := hf N k
    refine ⟨_, ⟨residualBranch σ B, contains B, rfl⟩, ?_⟩
    intro xs ax len
    rw [residual_exact σ B leftZero]
    rw [eq] at close
    exact close xs ax len

/-! ## Four descriptions of one hidden recurrence

Use the hidden layer's own previous output as the argument of the
feedback matrix. A return path via an intermediate activation can serve
as an alternative implementation only when it realizes the same return.
A time index here denotes one invocation of the update.
-/
namespace Temporal

/-- A factored hidden return, with the auxiliary activity explicitly
eliminated. In the GeneRec free phase the two maps express the forward
projection to the output units and their reciprocal influence. -/
def factoredStep {O : Type} (L : SelfLayer R m d) (σ : R → R)
    (aux : Vec R d → O) (back : O → Vec R d) (x : Vec R m) (h : Vec R d) : Vec R d :=
  activate σ L.bias (L.Wx.apply x) (back (aux h))

theorem factor_hidden {O : Type} (L : SelfLayer R m d) (σ : R → R)
    (aux : Vec R d → O) (back : O → Vec R d)
    (factor : ∀ h, back (aux h) = L.Whh.apply h) :
    factoredStep L σ aux back = L.step σ := by
  funext x h
  unfold factoredStep
  rw [factor]
  rfl

/-- A residual destination update with unit coefficients. The source is
parameterized to emit an increment. No norm-ratio rescaling is assumed. -/
def residualStep [Add S] (source : X → S → S) (x : X) (h : S) : S :=
  source x h + h

def increment [Sub S] (F : X → S → S) (x : X) (h : S) : S :=
  F x h - h

theorem residual_step_eq [Add S] [Sub S] (cancel : ∀ a b : S, (a - b) + b = a)
    (F : X → S → S) : residualStep (increment F) = F := by
  funext x h
  exact cancel (F x h) h

/-- Exact return on fixed inputs, for the actual residual read and write
operations, including initial and zero-length runs. -/
def trace (F : X → S → S) (h : S) : List X → List S
  | [] => []
  | x :: xs => F x h :: trace F (F x h) xs

/-- Slot 0 holds the latest hidden output. Older slots are optional.
The update below writes only the new hidden output to the tap. -/
structure DelayLine (H : Type) where
  latest : H
  older : List H

def DelayLine.push (line : DelayLine S) (extra : Nat) (h : S) : DelayLine S :=
  ⟨h, (line.latest :: line.older).take extra⟩

def onTaps (extra : Nat) (F : X → S → S) (x : X) (line : DelayLine S) : DelayLine S :=
  line.push extra (F x line.latest)

def tappedTrace (extra : Nat) (F : X → S → S) (line : DelayLine S)
    (xs : List X) : List S :=
  (trace (onTaps extra F) line xs).map DelayLine.latest

theorem taps_exact (extra : Nat) (F : X → S → S) (line : DelayLine S)
    (xs : List X) : tappedTrace extra F line xs = trace F line.latest xs := by
  induction xs generalizing line with
  | nil => rfl
  | cons x xs ih =>
    change F x line.latest :: tappedTrace extra F (onTaps extra F x line) xs =
      F x line.latest :: trace F (F x line.latest) xs
    rw [ih]
    rfl

/-- One cell in the graph on which BPTT operates. The same F is reused at
each position. There are no independent per-time parameters. -/
structure Node (X H : Type) where
  input : X
  before : H
  after : H

def unroll (F : X → S → S) (h : S) : List X → List (Node X S)
  | [] => []
  | x :: xs => ⟨x,h,F x h⟩ :: unroll F (F x h) xs

theorem unroll_exact (F : X → S → S) (h : S) (xs : List X) :
    (unroll F h xs).map Node.after = trace F h xs := by
  induction xs generalizing h with
  | nil => rfl
  | cons x xs ih =>
    change F x h :: (unroll F (F x h) xs).map Node.after = F x h :: trace F (F x h) xs
    rw [ih]

/-- All four forward traces coincide, with a constructive residual source.
Only the most recent tap drives this single-delay recurrence. -/
theorem four_forward [Add S] [Sub S]
    (cancel : ∀ a b : S, (a - b) + b = a) (F : X → S → S)
    (h : S) (xs : List X) (extra : Nat) (older : List S) :
    let ys := trace F h xs
    trace (residualStep (increment F)) h xs = ys ∧
    tappedTrace extra F ⟨h,older⟩ xs = ys ∧
    (unroll F h xs).map Node.after = ys := by
  dsimp only
  rw [residual_step_eq cancel]
  exact ⟨rfl, taps_exact extra F ⟨h,older⟩ xs, unroll_exact F h xs⟩

/-! ## BPTT on the unrolled graph

The local derivatives are data. A and B are the state and shared-weight
Jacobians. q and r give the derivatives of this tick's scalar loss with
respect to the new hidden state and directly with respect to the weights.
Forward and reverse propagation below are independent recursive programs.
The algebra uses linear pullbacks, so it is independent of a basis.
-/

/-- The scalar rules used to collect contributions to a common parameter. -/
class SumRules (R : Type) [OfNat R 0] [Add R] : Prop where
  zero_add : ∀ a : R, 0 + a = a
  add_zero : ∀ a : R, a + 0 = a
  assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  comm : ∀ a b : R, a + b = b + a

variable [SumRules R]

theorem exchange (a b c d : R) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [SumRules.assoc, ← SumRules.assoc b c d, SumRules.comm b c,
      SumRules.assoc c b d, SumRules.assoc a c (b + d)]

structure Form (R : Type) [OfNat R 0] [Add R] (n : Nat) where
  apply : Vec R n → R
  additive : ∀ a b, apply (vadd a b) = apply a + apply b
  atZero : apply (zero n) = 0

def Form.empty (R : Type) [OfNat R 0] [Add R] [SumRules R] (n : Nat) : Form R n where
  apply _ := 0
  additive _ _ := (SumRules.zero_add 0).symm
  atZero := rfl

private theorem congrPair {A B C : Type} (f : A → B → C) {x x' : A} {y y' : B}
    (h : x = x') (k : y = y') : f x y = f x' y' := by
  cases h
  cases k
  rfl

def Form.plus (u v : Form R n) : Form R n where
  apply a := u.apply a + v.apply a
  additive a b := by
    exact (congrPair (fun x y : R => x + y) (u.additive a b) (v.additive a b)).trans
      (exchange _ _ _ _)
  atZero := by
    exact (congrPair (fun x y : R => x + y) u.atZero v.atZero).trans (SumRules.zero_add _)

/-- Composition with a Jacobian is multiplication by its transpose in
column coordinates. -/
def Form.pull (u : Form R n) (A : Linear R m n) : Form R m where
  apply v := u.apply (A.apply v)
  additive a b := (congrArg u.apply (A.additive a b)).trans (u.additive _ _)
  atZero := (congrArg u.apply A.preserves_zero).trans u.atZero

structure Local (R : Type) [OfNat R 0] [Add R] [Mul R] (d p : Nat) where
  A : Linear R d d
  B : Linear R p d
  q : Form R d
  r : Form R p

def Local.tangent (c : Local R d p) (u : Vec R d) (v : Vec R p) : Vec R d :=
  vadd (c.A.apply u) (c.B.apply v)

/-- Forward directional differentiation of the time-distributed sum of
losses. v is the same shared-weight perturbation at every tick. -/
def forwardDiff (v : Vec R p) (u : Vec R d) : List (Local R d p) → R
  | [] => 0
  | c :: cs => c.q.apply (c.tangent u v) + (c.r.apply v + forwardDiff v (c.tangent u v) cs)

/-- The reverse sweep first obtains the tail adjoints. It then carries
the state adjoint one step back and accumulates parameter contributions. -/
def bptt : List (Local R d p) → Form R d × Form R p
  | [] => (Form.empty R d, Form.empty R p)
  | c :: cs =>
    let tail := bptt cs
    let a := c.q.plus tail.1
    (a.pull c.A, (a.pull c.B).plus (c.r.plus tail.2))

/-- Telescoping adjoint identity for arbitrary local Jacobians, including
zero-length sequences and losses at every time. No truncation. -/
theorem bptt_exact (cells : List (Local R d p)) (u : Vec R d) (v : Vec R p) :
    forwardDiff v u cells =
      (bptt cells).1.apply u + (bptt cells).2.apply v := by
  induction cells generalizing u with
  | nil =>
    exact (SumRules.zero_add (0 : R)).symm
  | cons c cs ih =>
    let a := c.q.plus (bptt cs).1
    let du := c.tangent u v
    let rest := (bptt cs).2.apply v
    change c.q.apply du + (c.r.apply v + forwardDiff v du cs) =
      a.apply (c.A.apply u) + (a.apply (c.B.apply v) + (c.r.apply v + rest))
    rw [ih du]
    change c.q.apply du + (c.r.apply v + ((bptt cs).1.apply du + rest)) = _
    rw [← SumRules.assoc (c.r.apply v), SumRules.comm (c.r.apply v),
        SumRules.assoc ((bptt cs).1.apply du), ← SumRules.assoc]
    change a.apply (vadd (c.A.apply u) (c.B.apply v)) + (c.r.apply v + rest) = _
    rw [a.additive, SumRules.assoc]

theorem bptt_weights (cells : List (Local R d p)) (v : Vec R p) :
    (bptt cells).2.apply v = forwardDiff v (zero d) cells := by
  rw [bptt_exact, (bptt cells).1.atZero, SumRules.zero_add]

/-- Construct the residual branch for the complete parameterized family,
not just for the particular parameter where the derivative is measured. -/
def residualFamily {Θ : Type} [Add S] [Sub S] (F : Θ → X → S → S)
    (w : Θ) : X → S → S := residualStep (increment (F w))

theorem residual_family_eq {Θ : Type} [Add S] [Sub S]
    (cancel : ∀ a b : S, (a - b) + b = a) (F : Θ → X → S → S) :
    residualFamily F = F := by
  funext w
  exact residual_step_eq cancel (F w)

/-- We keep the scalar operations explicit so the proof only needs Init. -/
local instance vecAdd {R : Type} [Add R] {d : Nat} : Add (Vec R d) where
  add := vadd

local instance vecSub {R : Type} [Sub R] {d : Nat} : Sub (Vec R d) where
  sub a b i := a i - b i

/-- The primary recurrence is always the direct m-input, d-hidden
self-connection. A factored return must implement its hidden matrix for
every relevant parameter, not just for one input pattern. L attaches
the local Jacobians to each unrolled node. Derivatives agree for all
shared-weight directions. The tap carries the previous hidden output.
The unnormalized residual implementation uses the increment F(x,h)-h. -/
theorem four_formulations {O : Type} [Sub R]
    (cancel : ∀ a b : R, (a - b) + b = a)
    (G : Vec R p → SelfLayer R m d) (σ : R → R)
    (aux : Vec R p → Vec R d → O) (back : Vec R p → O → Vec R d)
    (factor : ∀ θ h, back θ (aux θ h) = (G θ).Whh.apply h)
    (L : (Vec R p → Vec R m → Vec R d → Vec R d) → Vec R p →
      Node (Vec R m) (Vec R d) → Local R d p)
    (w : Vec R p) (h : Vec R d) (xs : List (Vec R m)) (extra : Nat)
    (older : List (Vec R d)) :
    let F := fun θ => (G θ).step σ
    let J := fun θ => factoredStep (G θ) σ (aux θ) (back θ)
    let M := residualFamily F
    let ys := trace (F w) h xs
    let tape := unroll (M w) h xs
    trace (J w) h xs = ys ∧
    trace (M w) h xs = ys ∧
    tappedTrace extra (F w) ⟨h,older⟩ xs = ys ∧
    tape.map Node.after = ys ∧
    ∀ v, (bptt (tape.map (L M w))).2.apply v =
      forwardDiff v (zero d) ((unroll (J w) h xs).map (L J w)) := by
  have cv : ∀ a b : Vec R d, (a - b) + b = a := by
    intro a b
    funext i
    exact cancel (a i) (b i)
  have fj : (fun θ => factoredStep (G θ) σ (aux θ) (back θ)) =
      (fun θ => (G θ).step σ) := by
    funext θ
    exact factor_hidden (G θ) σ (aux θ) (back θ) (factor θ)
  dsimp only
  rw [residual_family_eq cv, fj]
  rw [factor_hidden (G w) σ (aux w) (back w) (factor w)]
  exact ⟨rfl, rfl, taps_exact extra ((G w).step σ) ⟨h,older⟩ xs,
    unroll_exact ((G w).step σ) h xs, fun v => bptt_weights _ v⟩

end Temporal

/-! ## Classic Leabra, O'Reilly (2001), equations A.8, A.9, A.13 and A.14

A contrastive signal is measured first. Hold its phase statistics fixed
while taking a step. The proof below derives a quadratic local objective,
then applies the actual reverse recursion from Temporal.bptt. The task
loss through an unconstrained recurrent trajectory is a different objective.
-/
namespace Leabra

open Temporal

/-- Elementary scalar identities used in the polynomial calculation. -/
class ScalarRules (R : Type) [OfNat R 0] [OfNat R 1] [Add R] [Sub R] [Mul R] : Prop where
  mul_add : ∀ a b c : R, a * (b + c) = a * b + a * c
  add_mul : ∀ a b c : R, (a + b) * c = a * c + b * c
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, 1 * a = a
  mul_one : ∀ a : R, a * 1 = a
  zero_mul : ∀ a : R, 0 * a = 0
  mul_zero : ∀ a : R, a * 0 = 0
  minus_minus : ∀ a b c : R, a - (b - c) = (a - b) + c
  neg_mul_neg : ∀ a b : R, (0 - a) * (0 - b) = a * b
  sub_zero : ∀ a : R, a - 0 = a
  sub_self : ∀ a : R, a - a = 0

variable [OfNat R 1] [Sub R] [SumRules R] [ScalarRules R]

/-- Sums of fixed multiples of (target - weight)^2 / 2. -/
inductive Quadratic (R : Type) where
  | towards (target : R)
  | times (factor : R) (term : Quadratic R)
  | plus (a b : Quadratic R)

/-- Twice the loss, to keep the identities free of division. -/
def twice (w : R) : Quadratic R → R
  | .towards a => (a - w) * (a - w)
  | .times c term => c * twice w term
  | .plus a b => twice w a + twice w b

def descent (w : R) : Quadratic R → R
  | .towards a => a - w
  | .times c term => c * descent w term
  | .plus a b => descent w a + descent w b

def curvature : Quadratic R → R
  | .towards _ => 1
  | .times c term => c * curvature term
  | .plus a b => curvature a + curvature b

/-- Exact Taylor identity. On real scalars the linear coefficient at
w - u proves that descent is the negative derivative of half of twice.
The remainder is exactly quadratic, with no limiting approximation. -/
theorem expansion (w u : R) (e : Quadratic R) :
    twice (w-u) e = twice w e +
      ((descent w e * u + descent w e * u) + curvature e * (u*u)) := by
  induction e with
  | towards a =>
    simp only [twice, descent, curvature, ScalarRules.one_mul, ScalarRules.minus_minus]
    rw [ScalarRules.add_mul, ScalarRules.mul_add, ScalarRules.mul_add u,
        ScalarRules.mul_comm u (a-w), SumRules.assoc,
        ← SumRules.assoc ((a-w)*u)]
  | times c e ih =>
    simp only [twice, descent, curvature, ih, ScalarRules.mul_add, ScalarRules.mul_assoc]
  | plus a b ha hb =>
    simp only [twice, descent, curvature, ha, hb, ScalarRules.add_mul]
    rw [exchange (twice w a) _ (twice w b), exchange (_ + _) _ (_ + _),
        exchange (descent w a * u) (descent w a * u) (descent w b * u)]

/-- One synapse, with all four activities saved before the weight update. -/
structure Phases (R : Type) where
  xPlus : R
  yPlus : R
  xMinus : R
  yMinus : R

def contrast (z : Phases R) : R :=
  z.xPlus * z.yPlus - z.xMinus * z.yMinus

variable [LT R] [DecidableRel (fun a b : R => a < b)]

def positive (a : R) : R := if 0 < a then a else 0
def negative (a : R) : R := if a < 0 then a else 0

/-- A.13, retaining the sign of the negative part as in the paper. -/
def bounded (w e : R) : R :=
  positive e * (1 - w) + negative e * w

/-- The unscaled Leabra change. Multiply by the learning rate for A.14. -/
def change (w k : R) (z : Phases R) : R :=
  k * (z.yPlus * (z.xPlus - w)) + (1 - k) * bounded w (contrast z)

/-- Phase measurements are constants in this quadratic. Its only
differentiated variable is w. -/
def localLoss (k : R) (z : Phases R) : Quadratic R :=
  .plus (.times k (.times z.yPlus (.towards z.xPlus)))
    (.times (1 - k)
      (.plus (.times (positive (contrast z)) (.towards 1))
             (.times (0 - negative (contrast z)) (.towards 0))))

theorem local_gradient (w k : R) (z : Phases R) :
    descent w (localLoss k z) = change w k z := by
  simp only [localLoss, descent, change, bounded, ScalarRules.neg_mul_neg]

def slopeForm (g : R) : Form R 1 where
  apply v := (0 - g) * v 0
  additive a b := ScalarRules.mul_add _ (a 0) (b 0)
  atZero := ScalarRules.mul_zero _

def downhill (R : Type) [OfNat R 0] [OfNat R 1] [Sub R] : Vec R 1 := fun _ => 0 - 1

/-- The state dynamics can have arbitrary local Jacobians. The state
dependence of this auxiliary objective is detached at the measured
phases. This is the direct derivative with respect to one weight. -/
structure Event (R : Type) [OfNat R 0] [Add R] [Mul R] (d : Nat) where
  state : Linear R d d
  weight : Linear R 1 d
  saved : Phases R

def freeze (w k : R) (e : Event R d) : Local R d 1 where
  A := e.state
  B := e.weight
  q := Form.empty R d
  r := slopeForm (descent w (localLoss k e.saved))

def totalChange (w k : R) : List (Event R d) → R
  | [] => 0
  | e :: es => change w k e.saved + totalChange w k es

theorem frozen_direction (w k : R) (events : List (Event R d)) (u : Vec R d) :
    forwardDiff (downhill R) u (events.map (freeze w k)) = totalChange w k events := by
  induction events generalizing u with
  | nil => rfl
  | cons e es ih =>
    change 0 + ((0 - descent w (localLoss k e.saved)) * (0 - 1) +
           forwardDiff (downhill R) ((freeze w k e).tangent u (downhill R))
             (es.map (freeze w k))) = change w k e.saved + totalChange w k es
    rw [SumRules.zero_add, ScalarRules.neg_mul_neg, ScalarRules.mul_one, local_gradient, ih]

/-- Reverse mode on the sum of the local objectives, evaluated at the
same pre-update w, yields precisely the sum of A.14 updates. Applying this
to a singleton is one online step. A second online step must refresh w. -/
theorem bptt_leabra (w k rate : R) (events : List (Event R d)) :
    rate * (bptt (events.map (freeze w k))).2.apply (downhill R) =
      rate * totalChange w k events := by
  rw [bptt_weights, frozen_direction]

/-- A task loss with zero first derivative at this observation. -/
def stationaryTask (e : Event R d) : Local R d 1 where
  A := e.state
  B := e.weight
  q := Form.empty R d
  r := Form.empty R 1

/-- Equal unit activities in both phases with w=0. The contrast vanishes
but the Hebbian contribution survives. The ordinary stationary task has
zero reverse derivative, for all state and parameter Jacobians. -/
theorem equal_phases (A : Linear R d d) (B : Linear R 1 d) (k rate : R)
    (not_pos : ¬ ((0 : R) < 0)) :
    let e : Event R d := ⟨A,B,⟨1,1,1,1⟩⟩
    rate * change 0 k e.saved = rate * k ∧
      rate * (bptt [stationaryTask e]).2.apply (downhill R) = 0 := by
  constructor
  · simp only [change, bounded, contrast, positive, negative, ScalarRules.sub_self,
      if_neg not_pos, ScalarRules.sub_zero, ScalarRules.one_mul, ScalarRules.mul_one,
      ScalarRules.zero_mul, ScalarRules.mul_zero, SumRules.add_zero]
  · rw [bptt_weights]
    change rate * (0 + (0 + 0)) = 0
    rw [SumRules.zero_add, SumRules.zero_add, ScalarRules.mul_zero]

theorem task_update_differs (A : Linear R d d) (B : Linear R 1 d) (k rate : R)
    (not_pos : ¬ ((0 : R) < 0)) (nz : rate * k ≠ 0) :
    let e : Event R d := ⟨A,B,⟨1,1,1,1⟩⟩
    rate * change 0 k e.saved ≠ rate * (bptt [stationaryTask e]).2.apply (downhill R) := by
  have h := equal_phases A B k rate not_pos
  exact fun eq => nz (h.1.symm.trans (eq.trans h.2))

/-! A UAT is about representability. This lemma spells out the extra
density condition needed for an actual training procedure. The two
procedures may return different weights or networks of different widths.
-/

def TrainedFit (σ : R → R) (P : Precision (Vec R d))
    (A : Vec R p → Prop) (K : Vec R d → Prop)
    (reachable : ThreeLayer R p d → Prop)
    (F : Vec R p → Vec R d → Vec R d) : Prop :=
  ∀ k, ∃ B : ThreeLayer R p d, reachable B ∧ Close P A K F (B.eval σ) k

def DenseTraining (σ : R → R) (P : Precision (Vec R d))
    (A : Vec R p → Prop) (K : Vec R d → Prop)
    (reachable : ThreeLayer R p d → Prop) : Prop :=
  ∀ B : ThreeLayer R p d, TrainedFit σ P A K reachable (B.eval σ)

theorem trained_approximation {σ : R → R} {P : Precision (Vec R d)}
    {A : Vec R p → Prop} {K : Vec R d → Prop}
    {C : (Vec R p → Vec R d → Vec R d) → Prop}
    {reachable : ThreeLayer R p d → Prop}
    (uat : UniformUAT σ P A K C)
    (training : DenseTraining σ P A K reachable)
    (F : Vec R p → Vec R d → Vec R d) (regular : C F) :
    TrainedFit σ P A K reachable F := by
  intro k
  obtain ⟨B, uniform⟩ := uat F regular (k+1)
  obtain ⟨B', reachable', trained⟩ := training B (k+1)
  exact ⟨B', reachable', fun x s ax ks => P.join (uniform x s ax ks) (trained x s ax ks)⟩

/-- Equality of attainable approximation classes within C when *both*
training procedures can approximate the underlying shallow family. The
two reachability statements are named assumptions, not conclusions of
the UAT. No assumption of matching gradients is made. -/
theorem trained_equivalence {σ : R → R} {P : Precision (Vec R d)}
    {A : Vec R p → Prop} {K : Vec R d → Prop}
    {C : (Vec R p → Vec R d → Vec R d) → Prop}
    {byBPTT byLeabra : ThreeLayer R p d → Prop}
    (uat : UniformUAT σ P A K C)
    (bp : DenseTraining σ P A K byBPTT)
    (lr : DenseTraining σ P A K byLeabra) :
    (fun F => C F ∧ TrainedFit σ P A K byBPTT F) =
    (fun F => C F ∧ TrainedFit σ P A K byLeabra F) := by
  funext F
  apply propext
  constructor
  · exact fun h => ⟨h.1, trained_approximation uat lr F h.1⟩
  · exact fun h => ⟨h.1, trained_approximation uat bp F h.1⟩

end Leabra

/-! ## Reservoirs, sparse hidden connectivity and output taps -/
namespace Reservoir

/-- g i j permits an edge FROM unit j TO unit i. No distribution of
graphs is assumed. -/
abbrev Graph (n : Nat) := Fin n → Fin n → Bool

def mask (g : Graph d) (W : Fin d → Fin d → R) (i j : Fin d) : R :=
  if g i j then W i j else 0

def Supported (g : Graph d) (W : Fin d → Fin d → R) : Prop :=
  ∀ i j, g i j = false → W i j = 0

/-- Exact condition for a graph restriction to preserve a weight matrix. -/
theorem mask_iff (g : Graph d) (W : Fin d → Fin d → R) :
    mask g W = W ↔ Supported g W := by
  constructor
  · intro eq i j denied
    have e := congrFun (congrFun eq i) j
    simpa only [mask, denied, Bool.false_eq_true, if_false] using e.symm
  · intro legal
    funext i j
    cases h : g i j with
    | false => simp [mask,h,legal i j h]
    | true => simp [mask,h]

theorem allowed_in_supergraph (g g' : Graph d) (W : Fin d → Fin d → R)
    (sub : ∀ i j, g i j = true → g' i j = true) (ok : Supported g W) :
    mask g' W = W := by
  apply (mask_iff g' W).mpr
  intro i j denied
  cases h : g i j with
  | false => exact ok i j h
  | true =>
    have e := sub i j h
    rw [denied] at e
    contradiction

def basis {R : Type} [OfNat R 0] [OfNat R 1] {n : Nat} (j : Fin n) : Vec R n :=
  fun i => if i = j then 1 else 0

def entries [OfNat R 1] (W : Linear R d d) (i j : Fin d) : R := W.apply (basis j) i

/-- A sampled liquid may carry extra state such as voltages, refractory
counters or synapse variables. A particular sample interval is part of tick. -/
structure Liquid (X H Y : Type) where
  tick : X → H → H
  read : H → Y

def responses {Y : Type} (L : Liquid X S Y) (h : S) (xs : List X) : List Y :=
  (Temporal.trace L.tick h xs).map L.read

/-- Match a sampled liquid to another hidden representation through a
state projection. The projection need not be invertible. -/
theorem liquid_transfer {H Y : Type} (L : Liquid X S Y) (E : Liquid X H Y)
    (project : S → H)
    (tick : ∀ x s, project (L.tick x s) = E.tick x (project s))
    (read : ∀ s, L.read s = E.read (project s)) (h : S) (xs : List X) :
    responses L h xs = responses E (project h) xs := by
  induction xs generalizing h with
  | nil => rfl
  | cons x xs ih =>
    change L.read (L.tick x h) :: responses L (L.tick x h) xs =
      E.read (E.tick x (project h)) :: responses E (E.tick x (project h)) xs
    rw [read, ih, tick]

/-- The present is index 0. Index t+1 is the time immediately before t. -/
def Solution (F : X → S → S) (u : Nat → X) (h : Nat → S) : Prop :=
  ∀ t, h t = F (u t) (h (t+1))

def Echo (F : X → S → S) (admissible : (Nat → X) → Prop) : Prop :=
  ∀ u, admissible u → ∃ h, Solution F u h ∧ ∀ g, Solution F u g → g = h

/-- A fixed rate reservoir with a linear observation and an explicit echo
state condition. Freezing its weights changes the trainable parameters,
not its forward equation. -/
structure EchoNet (R : Type) [OfNat R 0] [OfNat R 1] [Add R] [Mul R]
    (m d p : Nat) where
  core : SelfLayer R m d
  act : R → R
  graph : Graph d
  supported : Supported graph (entries core.Whh)
  read : Linear R d p
  admissible : (Nat → Vec R m) → Prop
  unique : Echo (core.step act) admissible

def EchoNet.liquid [OfNat R 1] (E : EchoNet R m d p) :
    Liquid (Vec R m) (Vec R d) (Vec R p) :=
  ⟨E.core.step E.act, E.read.apply⟩

/-- One joint theorem for a projected liquid, a sparse echo state network,
a direct self-connection, a delay line, and the unrolled forward graph. -/
theorem same_observations [OfNat R 1] (E : EchoNet R m d p)
    (L : Liquid (Vec R m) S (Vec R p)) (project : S → Vec R d)
    (tick : ∀ x s, project (L.tick x s) = E.core.step E.act x (project s))
    (read : ∀ s, L.read s = E.read.apply (project s))
    (h : S) (xs : List (Vec R m)) (extra : Nat) :
    let F := E.core.step E.act
    let s := project h
    let out := responses L h xs
    out = responses E.liquid s xs ∧
    out = (Temporal.tappedTrace extra F ⟨s,[]⟩ xs).map E.read.apply ∧
    out = ((Temporal.unroll F s xs).map Temporal.Node.after).map E.read.apply := by
  have eq := liquid_transfer L E.liquid project tick read h xs
  dsimp only
  rw [Temporal.taps_exact, Temporal.unroll_exact]
  exact ⟨eq,eq,eq⟩

/-- A projected history of the liquid is the unique echo history. -/
theorem same_history [OfNat R 1] (E : EchoNet R m d p)
    (L : Liquid (Vec R m) S (Vec R p)) (project : S → Vec R d)
    (tick : ∀ x s, project (L.tick x s) = E.core.step E.act x (project s))
    (u : Nat → Vec R m) (adm : E.admissible u)
    (l : Nat → S) (sol : Solution L.tick u l) (h : Nat → Vec R d)
    (hs : Solution (E.core.step E.act) u h) :
    (fun t => project (l t)) = h := by
  obtain ⟨_, _, unique⟩ := E.unique u adm
  have mapped : Solution (E.core.step E.act) u (fun t => project (l t)) := by
    intro t
    change project (l t) = E.core.step E.act (u t) (project (l (t+1)))
    rw [sol t, tick]
  exact (unique _ mapped).trans (unique _ hs).symm

/-! ## A sparse ESN that is exactly a shift register

For a window of n+1 samples the required graph is just a directed path.
Unused edges in a larger graph can have zero weight. This construction
does not require universal approximation or a random choice of weights.
-/

open Temporal Leabra
variable [OfNat R 1] [Sub R] [SumRules R] [ScalarRules R]

def previous (i : Fin (n+1)) : Fin (n+1) :=
  ⟨i.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) i.isLt⟩

def inputMatrix (R : Type) [OfNat R 0] [OfNat R 1] [Add R] [Mul R] [Sub R]
    [SumRules R] [ScalarRules R] (n : Nat) : Linear R 1 (n+1) where
  apply x i := if i.val = 0 then x 0 else 0
  additive x y := by
    funext i
    by_cases a : i.val = 0 <;> simp [a, vadd, SumRules.zero_add]
  homogeneous c x := by
    funext i
    by_cases a : i.val = 0 <;> simp [a, scale, ScalarRules.mul_zero]
  preserves_zero := by
    funext i
    simp [zero]

def shiftMatrix (R : Type) [OfNat R 0] [OfNat R 1] [Add R] [Mul R] [Sub R]
    [SumRules R] [ScalarRules R] (n : Nat) : Linear R (n+1) (n+1) where
  apply s i := if i.val = 0 then 0 else s (previous i)
  additive x y := by
    funext i
    by_cases a : i.val = 0 <;> simp [a, vadd, SumRules.zero_add]
  homogeneous c x := by
    funext i
    by_cases a : i.val = 0 <;> simp [a, scale, ScalarRules.mul_zero]
  preserves_zero := by
    funext i
    simp [zero]

def lineCore (R : Type) [OfNat R 0] [OfNat R 1] [Add R] [Mul R] [Sub R]
    [SumRules R] [ScalarRules R] (n : Nat) : SelfLayer R 1 (n+1) :=
  ⟨inputMatrix R n, shiftMatrix R n, zero (n+1)⟩

def Chain (g : Graph (n+1)) : Prop :=
  ∀ i : Fin (n+1), i.val ≠ 0 → g i (previous i) = true

theorem chain_support (g : Graph (n+1)) (path : Chain g) :
    Supported g (entries (shiftMatrix R n)) := by
  intro i j denied
  by_cases a : i.val = 0
  · simp [entries,shiftMatrix,a]
  · have ne : previous i ≠ j := by
      intro e
      have ok := path i a
      rw [e,denied] at ok
      contradiction
    simp [entries,shiftMatrix,a,basis,ne]

theorem shift_step (x : Vec R 1) (s : Vec R (n+1)) (i : Fin (n+1)) :
    (lineCore R n).step id x s i = if i.val = 0 then x 0 else s (previous i) := by
  rw [same_hidden_layer]
  by_cases a : i.val = 0 <;>
    simp [lineCore, inputMatrix, shiftMatrix, zero, a, SumRules.zero_add, SumRules.add_zero]

def window (n : Nat) (u : Nat → Vec R 1) (t : Nat) : Vec R (n+1) :=
  fun i => u (t+i.val) 0

theorem window_solves (u : Nat → Vec R 1) :
    Solution ((lineCore R n).step id) u (window n u) := by
  intro t
  funext i
  rw [shift_step]
  rcases i with ⟨k, bound⟩
  cases k with
  | zero => rfl
  | succ k =>
    change u (t+(k+1)) 0 = u ((t+1)+k) 0
    rw [Nat.add_assoc t 1 k, Nat.add_comm 1 k]

theorem unique_window (u : Nat → Vec R 1) (h : Nat → Vec R (n+1))
    (sol : Solution ((lineCore R n).step id) u h) : h = window n u := by
  have coord : ∀ k : Nat, ∀ b : k < n+1, ∀ t, h t ⟨k,b⟩ = u (t+k) 0 := by
    intro k
    induction k with
    | zero =>
      intro b t
      rw [sol t, shift_step]
      rfl
    | succ k ih =>
      intro b t
      rw [sol t, shift_step]
      change h (t+1) ⟨k,Nat.lt_of_succ_lt b⟩ = u (t+(k+1)) 0
      rw [ih _ (t+1), Nat.add_assoc t 1 k, Nat.add_comm 1 k]
  funext t i
  exact coord i.val i.isLt t

def delayESN (R : Type) [OfNat R 0] [OfNat R 1] [Add R] [Mul R] [Sub R]
    [SumRules R] [ScalarRules R] (g : Graph (n+1)) (path : Chain g) : EchoNet R 1 (n+1) (n+1) where
  core := lineCore R n
  act := id
  graph := g
  supported := chain_support g path
  read := Linear.identity R (n+1)
  admissible _ := True
  unique u _ := ⟨window n u, window_solves u, unique_window u⟩

/-- Every readout of the sparse reservoir sees the actual tapped window
at every time. The readout is allowed to use ALL the taps. -/
theorem delay_ESN_exact (g : Graph (n+1)) (path : Chain g) (u : Nat → Vec R 1)
    (h : Nat → Vec R (n+1)) (s : Solution ((delayESN R g path).core.step id) u h)
    {Y : Type} (read : Vec R (n+1) → Y) (t : Nat) :
    read (h t) = read (fun i => u (t+i.val) 0) := by
  rw [unique_window u h s]
  rfl

/-- A liquid can have many internal coordinates. It suffices to recover
the shift coordinates and to preserve their transitions under projection. -/
theorem liquid_window {Y : Type} (g : Graph (n+1)) (path : Chain g)
    (L : Liquid (Vec R 1) S Y) (project : S → Vec R (n+1))
    (tick : ∀ x s, project (L.tick x s) = (delayESN R g path).core.step id x (project s))
    (u : Nat → Vec R 1) (h : Nat → S) (sol : Solution L.tick u h)
    (t : Nat) : project (h t) = window n u t := by
  have e : (fun i => project (h i)) = window n u := by
    have projected : Solution ((lineCore R n).step id) u (fun i => project (h i)) := by
      intro i
      change project (h i) = (lineCore R n).step id (u i) (project (h (i+1)))
      rw [sol i]
      exact tick _ _
    exact unique_window u _ projected
  exact congrFun e t

/-- A collision matters only if the task separates the two histories.
No readout on one identical state can approximate both separated labels. -/
theorem collision {Y : Type} (P : Precision Y) (k : Nat) (a b : Y)
    (symm : ∀ i u v, P.Near i u v → P.Near i v u)
    (separate : ¬ P.Near k a b) (read : S → Y) (s t : S) (eq : s = t) :
    ¬ (P.Near (k+1) a (read s) ∧ P.Near (k+1) b (read t)) := by
  intro both
  have right := both.2
  rw [← eq] at right
  exact separate (P.join both.1 (symm _ _ _ right))

/-- Uniform insensitivity to sufficiently remote samples. This finite
tail criterion is used together with a UAT for continuous finite windows. -/
def Fading {Y : Type} (P : Precision Y) (A : (Nat → Vec R 1) → Prop)
    (F : (Nat → Vec R 1) → Y) : Prop :=
  ∀ k, ∃ n, ∀ u v, A u → A v → window n u 0 = window n v 0 → P.Near k (F u) (F v)

/-- A single readout on a finite reservoir suffices for every admissible
history. Extend supplies an admissible history for each observed window.
The finite readout theorem is a hypothesis about the resulting finite
function. It contains no assertion about recurrent approximation. -/
theorem fading_to_reservoir {Y : Type} (P : Precision Y)
    (A : (Nat → Vec R 1) → Prop) (F : (Nat → Vec R 1) → Y)
    (fade : Fading P A F)
    (extend : ∀ n, Vec R (n+1) → Nat → Vec R 1)
    (valid : ∀ n u, A u → A (extend n (window n u 0)))
    (agrees : ∀ n u, A u → window n (extend n (window n u 0)) 0 = window n u 0)
    (family : ∀ n, (Vec R (n+1) → Y) → Prop)
    (uat : ∀ n k, ∃ read, family n read ∧ ∀ u, A u →
      P.Near k (F (extend n (window n u 0))) (read (window n u 0))) :
    ∀ k, ∃ n read, family n read ∧ ∀ g : Graph (n+1), ∀ path : Chain g,
      ∀ u, A u → ∀ h, Solution ((delayESN R g path).core.step id) u h →
      P.Near k (F u) (read (h 0)) := by
  intro k
  obtain ⟨n, tail⟩ := fade (k+1)
  obtain ⟨read, ok, approx⟩ := uat n (k+1)
  refine ⟨n,read,ok,?_⟩
  intro g path u au h sol
  have first := tail u _ au (valid n u au) (agrees n u au).symm
  rw [unique_window u h sol]
  exact P.join first (approx u au)

attribute [local instance] Temporal.vecAdd Temporal.vecSub

/-- Link the four-form theorem to a fixed sparse echo state network and a
sampled liquid. Holding the reservoir fixed concerns evaluation at w.
The derivative is for the parameter family G evaluated at w. It does
not imply that a reservoir-training algorithm updates these weights. -/
theorem six_formulations {O : Type}
    (cancel : ∀ a b : R, (a - b) + b = a)
    (G : Vec R p → SelfLayer R m d) (w : Vec R p) (E : EchoNet R m d n)
    (same : G w = E.core)
    (aux : Vec R p → Vec R d → O) (back : Vec R p → O → Vec R d)
    (factor : ∀ θ h, back θ (aux θ h) = (G θ).Whh.apply h)
    (J : (Vec R p → Vec R m → Vec R d → Vec R d) → Vec R p →
      Node (Vec R m) (Vec R d) → Local R d p)
    (L : Liquid (Vec R m) S (Vec R n)) (project : S → Vec R d)
    (tick : ∀ x s, project (L.tick x s) = E.core.step E.act x (project s))
    (read : ∀ s, L.read s = E.read.apply (project s))
    (initial : S) (xs : List (Vec R m)) (extra : Nat) (older : List (Vec R d)) :
    let s := project initial
    let F := fun θ => (G θ).step E.act
    let M := residualFamily F
    let C := fun θ => factoredStep (G θ) E.act (aux θ) (back θ)
    let out := responses L initial xs
    let obs := List.map E.read.apply
    let graph := unroll (M w) s xs
    out = responses E.liquid s xs ∧
    out = obs (trace (C w) s xs) ∧
    out = obs (trace (M w) s xs) ∧
    out = obs (tappedTrace extra (F w) ⟨s,older⟩ xs) ∧
    out = obs (graph.map Node.after) ∧
    ∀ v, (bptt (graph.map (J M w))).2.apply v =
      forwardDiff v (zero d) ((unroll (C w) s xs).map (J C w)) := by
  have eq := liquid_transfer L E.liquid project tick read initial xs
  have base : responses L initial xs =
      (trace ((G w).step E.act) (project initial) xs).map E.read.apply := by
    rw [same]
    exact eq
  obtain ⟨e₁,e₂,e₃,e₄,grad⟩ := four_formulations cancel G E.act aux back factor J
    w (project initial) xs extra older
  exact ⟨eq, base.trans (congrArg (List.map E.read.apply) e₁.symm),
    base.trans (congrArg (List.map E.read.apply) e₂.symm),
    base.trans (congrArg (List.map E.read.apply) e₃.symm),
    base.trans (congrArg (List.map E.read.apply) e₄.symm),grad⟩

end Reservoir

#print axioms selfConnect_commutes
#print axioms run_commutes
#print axioms eliminate_intermediate
#print axioms mozer_destination
#print axioms generec_free_hidden
#print axioms generec_clamped
#print axioms same_hidden_layer
#print axioms fold_weights
#print axioms close_exact
#print axioms uniform_horizon
#print axioms identical_operator
#print axioms uat_self_connection
#print axioms readout_transfer
#print axioms residual_exact
#print axioms finite_horizon_equivalence
#print axioms Temporal.factor_hidden
#print axioms Temporal.residual_step_eq
#print axioms Temporal.taps_exact
#print axioms Temporal.unroll_exact
#print axioms Temporal.four_forward
#print axioms Temporal.exchange
#print axioms Temporal.bptt_exact
#print axioms Temporal.bptt_weights
#print axioms Temporal.residual_family_eq
#print axioms Temporal.four_formulations
#print axioms Leabra.expansion
#print axioms Leabra.local_gradient
#print axioms Leabra.frozen_direction
#print axioms Leabra.bptt_leabra
#print axioms Leabra.equal_phases
#print axioms Leabra.task_update_differs
#print axioms Leabra.trained_approximation
#print axioms Leabra.trained_equivalence
#print axioms Reservoir.mask_iff
#print axioms Reservoir.allowed_in_supergraph
#print axioms Reservoir.liquid_transfer
#print axioms Reservoir.same_observations
#print axioms Reservoir.same_history
#print axioms Reservoir.chain_support
#print axioms Reservoir.shift_step
#print axioms Reservoir.window_solves
#print axioms Reservoir.unique_window
#print axioms Reservoir.delay_ESN_exact
#print axioms Reservoir.liquid_window
#print axioms Reservoir.collision
#print axioms Reservoir.fading_to_reservoir
#print axioms Reservoir.six_formulations
end HiddenFeedback
