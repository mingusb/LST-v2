import Init

/-!
# Streaming inference in the Liquid State Transformer

The two-layer inference path of src/lrt/model.py and src/lrt/attention.py.
Each step reads the current token plus at most three previous positions.
The lists here are newest first. Reversing the lists gives storage order.
The functions that generate a key/value pair and apply a layer are kept
abstract. They can use absolute position, learned weights and rotary codes.

The results concern the equations of the model. They do not assume any
particular activation values, distribution of inputs or successful training.
-/
namespace LiquidState

variable {X H A B Y : Type}

/-- A cache item contains the key and value for one step and all heads. -/
structure Layer (H A : Type) where
  write : Nat → H → A
  read : Nat → H → List A → H

/-- The gate uses the previous source output and the current observation.
An optional additive drive is folded into the deterministic input function.
An independently computed controller state must itself be included when
analysing a closed-loop controlled system. -/
structure Model (X H A B Y : Type) where
  encode : X → H
  enabled : Bool
  gate : Nat → H → H → H
  drive : Nat → X → H → H
  first : Layer H A
  second : Layer H B
  predict : X → H → Y

structure State (H A B : Type) where
  previous : Option H
  cache1 : List A
  cache2 : List B

def empty : State H A B := ⟨none,[],[]⟩

def destination (m : Model X H A B Y) (t : Nat) (x : X) (prev : Option H) : H :=
  let b := m.encode x
  m.drive t x (match m.enabled, prev with
    | true, some h => m.gate t b h
    | _, _ => b)

def update (layer : Layer H A) (t : Nat) (h : H) (cache : List A) : H × List A :=
  let entries := layer.write t h :: cache.take 3
  (layer.read t h entries, entries)

def store (enabled : Bool) (h : H) : Option H :=
  if enabled then some h else none

/-- The prediction is emitted separately. Only the upper layer output
and the two caches cross the step boundary. -/
def step (m : Model X H A B Y) (t : Nat) (x : X) (s : State H A B) :
    Y × State H A B :=
  let z := destination m t x s.previous
  let low := update m.first t z s.cache1
  let high := update m.second t low.1 s.cache2
  (m.predict x high.1, ⟨store m.enabled high.1,low.2,high.2⟩)

def before (m : Model X H A B Y) (x : Nat → X) : Nat → State H A B
  | 0 => empty
  | t+1 => (step m t (x t) (before m x t)).2

def forecast (m : Model X H A B Y) (x : Nat → X) (t : Nat) :=
  (step m t (x t) (before m x t)).1

/-- The most recent r items strictly before time t, newest first. -/
def recent (x : Nat → A) : Nat → Nat → List A
  | 0, _ => []
  | _+1, 0 => []
  | r+1, t+1 => x t :: recent x r t

theorem shorten (x : Nat → A) (r t : Nat) :
    (recent x (r+1) t).take r = recent x r t := by
  induction r generalizing t with
  | zero => simp [recent]
  | succ r ih =>
    cases t with
    | zero => rfl
    | succ t => simp [recent, ih]

def keys (layer : Layer H A) (u : Nat → H) (t : Nat) := layer.write t (u t)

/-- A declarative layer attending to the four most recent inputs,
including its current input. No incremental cache is used in this formula. -/
def layerAt (layer : Layer H A) (u : Nat → H) (t : Nat) :=
  layer.read t (u t) (recent (keys layer u) 4 (t+1))

theorem update_eq (layer : Layer H A) (u : Nat → H) (t : Nat) :
    update layer t (u t) (recent (keys layer u) 4 t) =
      (layerAt layer u t, recent (keys layer u) 4 (t+1)) := by
  unfold update
  rw [shorten (keys layer u) 3 t]
  rfl

variable (m : Model X H A B Y) (x : Nat → X)

def gated (t : Nat) := destination m t (x t) (before m x t).previous
def lower := layerAt m.first (gated m x)
def upper := layerAt m.second (lower m x)

def cacheOK (t : Nat) :=
  (before m x t).cache1 = recent (keys m.first (gated m x)) 4 t ∧
  (before m x t).cache2 = recent (keys m.second (lower m x)) 4 t

theorem two_layers (t : Nat) (h : cacheOK m x t) :
    step m t (x t) (before m x t) =
      (m.predict (x t) (upper m x t),
        ⟨store m.enabled (upper m x t),recent (keys m.first (gated m x)) 4 (t+1),
         recent (keys m.second (lower m x)) 4 (t+1)⟩) := by
  unfold step
  rw [h.1, h.2]
  change (let low := update m.first t (gated m x t) (recent (keys m.first (gated m x)) 4 t)
          let high := update m.second t low.1 (recent (keys m.second (lower m x)) 4 t)
          (m.predict (x t) high.1, State.mk (store m.enabled high.1) low.2 high.2)) = _
  rw [update_eq]
  change (let high := update m.second t (lower m x t) (recent (keys m.second (lower m x)) 4 t)
          (m.predict (x t) high.1,
           State.mk (store m.enabled high.1) (recent (keys m.first (gated m x)) 4 (t+1)) high.2)) = _
  rw [update_eq]
  rfl

theorem caches (t : Nat) : cacheOK m x t := by
  induction t with
  | zero => exact ⟨rfl,rfl⟩
  | succ t ih =>
    unfold cacheOK
    rw [before, two_layers m x t ih]
    exact ⟨rfl,rfl⟩

theorem previous_slot (t : Nat) :
    (before m x (t+1)).previous = store m.enabled (upper m x t) := by
  rw [before, two_layers m x t (caches m x t)]

theorem returned_output (on : m.enabled = true) (t : Nat) :
    (before m x (t+1)).previous = some (upper m x t) := by
  rw [previous_slot, on]
  rfl

theorem disabled_slot (off : m.enabled = false) (t : Nat) :
    (before m x (t+1)).previous = none := by
  rw [previous_slot, off]
  rfl

theorem next_prediction (t : Nat) :
    forecast m x t = m.predict (x t) (upper m x t) := by
  rw [forecast, two_layers m x t (caches m x t)]

theorem first_observation :
    gated m x 0 = m.drive 0 (x 0) (m.encode (x 0)) := by
  unfold gated destination
  cases m.enabled <;> rfl

/-- A delay of one returns the preceding upper activation. -/
theorem tap (on : m.enabled = true) (t : Nat) :
    gated m x (t+1) =
      m.drive (t+1) (x (t+1)) (m.gate (t+1) (m.encode (x (t+1))) (upper m x t)) := by
  unfold gated destination
  rw [returned_output m x on, on]

/-- Window equality for arbitrary positions includes the short initial
prefix. There is no left padding by invented tokens. -/
theorem same_window {U : Type} (u v : Nat → U) (r t : Nat)
    (h : ∀ i, i < t → t ≤ i+r → u i = v i) :
    recent u r t = recent v r t := by
  induction r generalizing t with
  | zero => rfl
  | succ r ih =>
    cases t with
    | zero => rfl
    | succ t =>
      rw [recent,recent,h t (by omega) (by omega)]
      exact congrArg (List.cons (v t)) (ih t (fun i a b => h i (by omega) (by omega)))

theorem one_layer (layer : Layer H A) (u v : Nat → H) (t : Nat)
    (h : ∀ i, i ≤ t → t ≤ i+3 → u i = v i) :
    layerAt layer u t = layerAt layer v t := by
  have e : recent (keys layer u) 4 (t+1) = recent (keys layer v) 4 (t+1) := by
    apply same_window
    intro i a b
    unfold keys
    rw [h i (by omega) (by omega)]
  unfold layerAt
  rw [e,h t (by omega) (by omega)]

/-- Two layers of width four can use only the last seven observations
when the return path is disabled. All positions are compared at the
same clock. The supplied input includes any exogenous drive. -/
theorem seven_observations (y : Nat → X) (off : m.enabled = false) (t : Nat)
    (h : ∀ i, i ≤ t → t ≤ i+6 → x i = y i) :
    upper m x t = upper m y t ∧ forecast m x t = forecast m y t := by
  have eq : upper m x t = upper m y t := by
    apply one_layer
    intro i a b
    apply one_layer
    intro j c d
    unfold gated destination
    rw [off,h j (by omega) (by omega)]
  refine ⟨eq,?_⟩
  rw [next_prediction, next_prediction, eq, h t (by omega) (by omega)]

/-- Future observations or labels cannot affect the streaming state.
This assumes that each supplied input, including any drive, is causal. -/
theorem prefix_only (y : Nat → X) (t : Nat) (h : ∀ i, i < t → x i = y i) :
    before m x t = before m y t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [before, before, ih (fun i hi => h i (by omega)), h t (by omega)]

theorem causal (y : Nat → X) (t : Nat) (h : ∀ i, i ≤ t → x i = y i) :
    forecast m x t = forecast m y t := by
  unfold forecast
  rw [prefix_only m x y t (fun i hi => h i (by omega)), h t (Nat.le_refl _)]

namespace Angles

variable {R : Type} [Add R] [Sub R] [LE R] [DecidableRel (fun a b : R => a ≤ b)]

/-- t is the directed angular displacement from one of a pair of
antipodes in the interval [0,2p]. p is a half-turn. -/
def firstError (p t : R) := if t ≤ p then t else p + p - t
def secondError (p t : R) := if t ≤ p then p-t else t-p

/-- The two scalar identities hold in every additive commutative group. -/
theorem antipodes (cancel : ∀ a b : R, a + (b-a) = b)
    (path : ∀ a b c : R, (a-b) + (b-c) = a-c)
    (drop : ∀ a : R, a+a-a = a) (p t : R) :
    firstError p t + secondError p t = p := by
  unfold firstError secondError
  by_cases h : t ≤ p
  · rw [if_pos h, if_pos h, cancel]
  · rw [if_neg h, if_neg h, path, drop]

/-- In particular the paired mean is 90 degrees for an identical
suffix in the two-layer model with no delayed return. -/
theorem no_return_error (y : Nat → X) (off : m.enabled = false) (t : Nat)
    (same : ∀ i, i ≤ t → t ≤ i+6 → x i = y i)
    (cancel : ∀ a b : R, a + (b-a) = b)
    (path : ∀ a b c : R, (a-b) + (b-c) = a-c)
    (drop : ∀ a : R, a+a-a = a) (p : R) (relative : Y → R) :
    firstError p (relative (forecast m x t)) +
      secondError p (relative (forecast m y t)) = p := by
  rw [(seven_observations m x y off t same).2]
  exact antipodes cancel path drop p _

end Angles

/-! ## A concrete strict separation of memory lengths

The following two layers use the same cache interface as above.
These examples concern possible causal layer functions. No claim is
made that a finite-logit softmax picks a single position exactly.
-/
namespace Examples

def pass : Layer Nat Nat := ⟨fun _ h => h, fun _ h _ => h⟩
def lag3 : Layer Nat Nat := ⟨fun _ h => h, fun _ _ cache =>
  match cache with
  | _ :: _ :: _ :: fourth :: _ => fourth
  | _ => 0⟩

def recall (on : Bool) (layer : Layer Nat Nat) : Model Nat Nat Nat Nat Nat where
  encode := id
  enabled := on
  gate := fun _ _ prev => prev
  drive := fun _ _ h => h
  first := layer
  second := layer
  predict := fun _ h => h

def pulse (v : Nat) (t : Nat) := if t = 0 then v else 0

theorem six_not_enough :
    (∀ i : Nat, i ≤ 6 → 6 ≤ i+5 → pulse 1 i = pulse 0 i) ∧
    forecast (recall false lag3) (pulse 1) 6 ≠ forecast (recall false lag3) (pulse 0) 6 := by
  constructor
  · intro i _ h
    unfold pulse
    rw [if_neg (show i ≠ 0 by omega), if_neg (show i ≠ 0 by omega)]
  · decide

theorem indefinite (x : Nat → Nat) (t : Nat) :
    forecast (recall true pass) x t = x 0 := by
  have eq : ∀ i, upper (recall true pass) x i = x 0 := by
    intro i
    induction i with
    | zero => rfl
    | succ i ih =>
      change gated (recall true pass) x (i+1) = x 0
      rw [tap (recall true pass) x rfl]
      exact ih
  rw [next_prediction,eq]
  rfl

theorem no_finite_cutoff (n : Nat) :
    (∀ i : Nat, i ≤ n+1 → n+1 ≤ i+n → pulse 1 i = pulse 0 i) ∧
    forecast (recall true pass) (pulse 1) (n+1) ≠
      forecast (recall true pass) (pulse 0) (n+1) := by
  constructor
  · intro i _ h
    unfold pulse
    rw [if_neg (show i ≠ 0 by omega), if_neg (show i ≠ 0 by omega)]
  · rw [indefinite,indefinite]
    decide

end Examples

/-! ## The normalized gate

The encoder, the choice of channel weights and the vector norm are
explicit arguments. For the base model channel weights are obtained
from the normalized concatenation, a multilayer perceptron, a sigmoid
and the cap and ramp on alpha. We compare the two implementations of
the mixing operation given these same values.
-/
namespace Gate

variable {J R : Type} [Add R] [Mul R] [Div R]
abbrev Channels (J R : Type) := J → R

def rescale (norm : Channels J R → R) (eps : R)
    (v b : Channels J R) : Channels J R :=
  fun i => v i * (norm b / (norm v + eps))

def normalized (norm : Channels J R → R) (eps : R)
    (weights : Nat → Channels J R → Channels J R → Channels J R × Channels J R)
    (t : Nat) (b h : Channels J R) : Channels J R :=
  let w := weights t h b
  let mix := fun i => w.2 i * b i + w.1 i * rescale norm eps h b i
  rescale norm eps mix b

/-- Index form of the adaptive vector gate with both norm adjustments. -/
theorem channel (norm : Channels J R → R) (eps : R)
    (weights : Nat → Channels J R → Channels J R → Channels J R × Channels J R)
    (t : Nat) (b h alpha beta : Channels J R) (w : weights t h b = (alpha,beta))
    (i : J) :
    normalized norm eps weights t b h i =
      (let u := fun j => beta j * b j + alpha j * (h j * (norm b / (norm h + eps)))
       u i * (norm b / (norm u + eps))) := by
  unfold normalized
  rw [w]
  rfl

end Gate

/-! ## Partial and full sensitivity

The comparison applies to the separate controlled variant. With the
current input, controller action and previous caches fixed, the two
linear layers give a constant partial map. A whole-state perturbation
also travels through caches, and through any adaptive controller.
-/
namespace Sensitivity

/-- An additive map between hidden vectors. -/
structure Additive (H : Type) [Add H] where
  apply : H → H
  map_add : ∀ u v, apply (u+v) = apply u + apply v

variable [Add H]

def controlled (delayed first second : Additive H) (b c₁ c₂ h : H) :=
  second.apply (first.apply (delayed.apply h + b) + c₁) + c₂

/-- Exact finite differences for an affine update. delayed implements
alpha times W. b contains the driven observation. c₁ and c₂ denote
retrieval terms. Only the previous hidden output is varied. -/
theorem fixed_partial (assoc : ∀ x y z : H, (x+y)+z = x+(y+z))
    (comm : ∀ x y : H, x+y = y+x)
    (delayed first second : Additive H) (b c₁ c₂ h d : H) :
    controlled delayed first second b c₁ c₂ (h+d) =
      controlled delayed first second b c₁ c₂ h +
        second.apply (first.apply (delayed.apply d)) := by
  have push : ∀ x y z : H, x + y + z = x + z + y := by
    intro x y z
    rw [assoc,comm y z,←assoc]
  unfold controlled
  rw [delayed.map_add h d, push (delayed.apply h),
      first.map_add _ (delayed.apply d), push (first.apply (delayed.apply h+b)),
      second.map_add _ (first.apply (delayed.apply d)), push]

/-- A block Jacobian on hidden output and cache. Its blocks may change
at every time. -/
structure Blocks (H : Type) where
  hh : H → H
  hc : H → H
  ch : H → H
  cc : H → H

def advance (J : Blocks H) (z : H × H) : H × H :=
  (J.hh z.1 + J.hc z.2, J.ch z.1 + J.cc z.2)

theorem two_updates (zero : H) (right : ∀ x : H, x + zero = x)
    (J K : Blocks H) (hc : J.hc zero = zero) (cc : J.cc zero = zero) (d : H) :
    (advance K (advance J (d,zero))).1 = K.hh (J.hh d) + K.hc (J.ch d) := by
  simp only [advance,hc,cc,right]

/-- Two distinct cache laws with identical direct hidden response.
Here exact natural numbers represent nonnegative directions, so the
example also embeds in linear maps on real vectors. -/
def silent : Blocks Nat := ⟨id,id,fun _ => 0,fun _ => 0⟩
def mirror : Blocks Nat := ⟨id,id,id,id⟩

def iterate (J : Blocks Nat) (v : Nat × Nat) : Nat → Nat × Nat
  | 0 => v
  | n+1 => advance J (iterate J v n)

theorem constant (n : Nat) : iterate silent (1,0) n = (1,0) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [iterate,ih]
    rfl

theorem doubling (n : Nat) : iterate mirror (1,0) (n+1) = (2^n,2^n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [iterate,ih]
    change (2^n + 2^n,2^n + 2^n) = _
    rw [Nat.pow_succ,Nat.mul_two]

theorem same_partial_different_memory :
    silent.hh = mirror.hh ∧
    ∀ n, (iterate silent (1,0) (n+1)).1 = 1 ∧ (iterate mirror (1,0) (n+1)).1 = 2^n := by
  refine ⟨rfl,?_⟩
  intro n
  rw [constant,doubling]
  exact ⟨rfl,rfl⟩

end Sensitivity

#print axioms shorten
#print axioms update_eq
#print axioms two_layers
#print axioms caches
#print axioms previous_slot
#print axioms returned_output
#print axioms disabled_slot
#print axioms next_prediction
#print axioms first_observation
#print axioms tap
#print axioms same_window
#print axioms one_layer
#print axioms seven_observations
#print axioms prefix_only
#print axioms causal
#print axioms Angles.antipodes
#print axioms Angles.no_return_error
#print axioms Examples.six_not_enough
#print axioms Examples.indefinite
#print axioms Examples.no_finite_cutoff
#print axioms Gate.channel
#print axioms Sensitivity.fixed_partial
#print axioms Sensitivity.two_updates
#print axioms Sensitivity.constant
#print axioms Sensitivity.doubling
#print axioms Sensitivity.same_partial_different_memory

end LiquidState
