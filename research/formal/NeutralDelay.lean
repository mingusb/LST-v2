import Init

/-!
# Exact boundary for a four-tap cue register

The state is represented by integer numerators. After n ticks a common
denominator is d^n. There is no rounding. Weights are nonnegative. A positive
cue starts at +1 in all four coordinates. A negative cue starts at −1 and
therefore has the same magnitudes. New packet symbols can vary freely in a
separate subspace, as in CodedMemory.

The memory test requires an arbitrarily delayed answer with one positive
noise radius for every delay, and one finite bound on amplitude. A sign
without a noise margin, or an unbounded signal, is a different test.
-/
namespace NeutralDelay

structure Taps where
  d : Nat
  a : Nat
  b : Nat
  c : Nat
  e : Nat

structure State where
  x : Nat
  y : Nat
  z : Nat
  u : Nat

def flat (h : Nat) : State := ⟨h,h,h,h⟩
def mass (w : Taps) := w.a + w.b + w.c + w.e

def scale (w : Taps) : Nat → Nat
  | 0 => 1
  | n+1 => w.d * scale w n

def tick (w : Taps) (v : State) : State :=
  ⟨w.a*v.x + w.b*v.y + w.c*v.z + w.e*v.u,w.d*v.x,w.d*v.y,w.d*v.z⟩

def run (w : Taps) (v : State) : Nat → State
  | 0 => v
  | n+1 => tick w (run w v n)

def response (w : Taps) := run w (flat 1)

def Limit (v : State) (r : Nat) :=
  v.x ≤ r ∧ v.y ≤ r ∧ v.z ≤ r ∧ v.u ≤ r

/-- Sharp sup-norm amplification from all four coordinates to the returned
value. A nonnegative linear map has its maximum at the positive corner.
Measure every horizon, so a passive delay alone cannot pass. -/
def Critical (w : Taps) :=
  ∀ n, (∀ r v, Limit v r → (run w v n).x ≤ scale w n*r) ∧
    (∃ v, Limit v 1 ∧ (run w v n).x = scale w n)

theorem positive (w : Taps) (d : 0 < w.d) (n : Nat) : 0 < scale w n := by
  induction n with
  | zero => exact Nat.lt_succ_self _
  | succ n ih => exact Nat.mul_pos d ih

theorem first_bound (w : Taps) (r : Nat) (v : State) (h : Limit v r) :
    (tick w v).x ≤ mass w * r := by
  simp only [mass,Nat.add_mul,tick]
  exact Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.mul_le_mul_left _ h.1) (Nat.mul_le_mul_left _ h.2.1))
    (Nat.mul_le_mul_left _ h.2.2.1)) (Nat.mul_le_mul_left _ h.2.2.2)

theorem neutral_upper (w : Taps) (unit : mass w = w.d) (v : State) (r : Nat)
    (h : Limit v r) (n : Nat) : Limit (run w v n) (scale w n*r) := by
  induction n with
  | zero => simpa only [run,scale,Nat.one_mul] using h
  | succ n ih =>
    rw [run,scale,Nat.mul_assoc]
    have top := first_bound w _ _ ih
    rw [unit] at top
    exact ⟨top,Nat.mul_le_mul_left _ ih.1,Nat.mul_le_mul_left _ ih.2.1,
      Nat.mul_le_mul_left _ ih.2.2.1⟩

theorem neutral_corner (w : Taps) (unit : mass w = w.d) (n : Nat) :
    response w n = flat (scale w n) := by
  unfold response
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [run,ih,scale]
    simp only [flat,tick]
    congr 1
    have id := congrArg (fun a => a * scale w n) unit
    simp only [mass,Nat.add_mul] at id
    exact id

theorem boundary (w : Taps) : Critical w ↔ mass w = w.d := by
  constructor
  · intro h
    have top := (h 1).1 1 (flat 1) (by unfold Limit flat; decide)
    obtain ⟨x,hx,hit⟩ := (h 1).2
    have bound := first_bound w 1 x hx
    change (tick w x).x = w.d * 1 at hit
    simp only [Nat.mul_one] at bound hit
    simp only [run,flat,scale,tick,Nat.mul_one] at top
    rw [hit] at bound
    exact Nat.le_antisymm top bound
  · intro h n
    exact ⟨fun r v cap => (neutral_upper w h v r cap n).1,
      flat 1,by unfold Limit flat; decide,congrArg State.x (neutral_corner w h n)⟩

/-- Shifted weights telescope when one more tap is written. -/
def energy (w : Taps) (v : State) :=
  w.d*v.x + (w.b+w.c+w.e)*v.y + (w.c+w.e)*v.z + w.e*v.u

theorem balance (w : Taps) (v : State) :
    energy w (tick w v) + w.d * (w.d*v.x) =
      w.d * energy w v + w.d * (mass w * v.x) := by
  simp only [energy,tick,mass,Nat.add_mul,Nat.mul_add]
  ac_rfl

theorem decay (w : Taps) (low : mass w < w.d) (v : State) :
    energy w (tick w v) + w.d*v.x ≤ w.d * energy w v := by
  have l := Nat.mul_le_mul_left w.d (Nat.mul_le_mul_right v.x low)
  change w.d*((mass w+1)*v.x) ≤ w.d*(w.d*v.x) at l
  rw [Nat.add_mul,Nat.one_mul,Nat.mul_add] at l
  have eq := balance w v
  omega

theorem growth (w : Taps) (high : w.d < mass w) (v : State) :
    w.d * energy w v + w.d*v.x ≤ energy w (tick w v) := by
  have l := Nat.mul_le_mul_left w.d (Nat.mul_le_mul_right v.x high)
  change w.d*((w.d+1)*v.x) ≤ w.d*(mass w*v.x) at l
  rw [Nat.add_mul,Nat.one_mul,Nat.mul_add] at l
  have eq := balance w v
  omega

/-- A single strictly positive lower bound in unscaled units. -/
def Margin (w : Taps) (a : Nat) :=
  ∀ n, scale w n < a*(response w n).x

def Bounded (w : Taps) (b : Nat) :=
  ∀ n, (response w n).x ≤ b*scale w n

theorem bounded_register (w : Taps) (b : Nat) (bound : Bounded w b) (n : Nat) :
    Limit (response w n) (b*scale w n) := by
  induction n with
  | zero =>
    have h := bound 0
    exact ⟨h,h,h,h⟩
  | succ n ih =>
    have r : b*scale w (n+1) = w.d*(b*scale w n) := by rw [scale]; ac_rfl
    refine ⟨bound _,?_⟩
    rw [r]
    exact ⟨Nat.mul_le_mul_left _ ih.1,Nat.mul_le_mul_left _ ih.2.1,
      Nat.mul_le_mul_left _ ih.2.2.1⟩

theorem cap (w : Taps) (b : Nat) (bound : Bounded w b) (n : Nat) :
    energy w (response w n) ≤ energy w (flat 1)*(b*scale w n) := by
  have h := bounded_register w b bound n
  simp only [energy,flat,Nat.mul_one,Nat.add_mul]
  exact Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.mul_le_mul_left _ h.1) (Nat.add_le_add (Nat.add_le_add
      (Nat.mul_le_mul_left _ h.2.1) (Nat.mul_le_mul_left _ h.2.1))
      (Nat.mul_le_mul_left _ h.2.1)))
      (Nat.add_le_add (Nat.mul_le_mul_left _ h.2.2.1) (Nat.mul_le_mul_left _ h.2.2.1)))
    (Nat.mul_le_mul_left _ h.2.2.2)

/-- Under a uniform margin a contracting register spends a positive amount
of its initial weighted signal at every tick. -/
theorem finite_budget (w : Taps) (a : Nat) (margin : Margin w a) (low : mass w < w.d)
    (n : Nat) : a*energy w (response w n) + n*scale w n ≤ a*energy w (flat 1)*scale w n := by
  induction n with
  | zero => simp [response,run,scale]
  | succ n ih =>
    let v := response w n
    have next : response w (n+1) = tick w v := rfl
    have cost := Nat.mul_le_mul_left a (decay w low v)
    have paid := Nat.mul_le_mul_left w.d (Nat.le_of_lt (margin n))
    have account : a*energy w (tick w v) + w.d*scale w n ≤ w.d*(a*energy w v) := by
      calc
        _ ≤ a*energy w (tick w v) + w.d*(a*v.x) := Nat.add_le_add_left paid _
        _ = a*(energy w (tick w v) + w.d*v.x) := by rw [Nat.mul_add]; ac_rfl
        _ ≤ a*(w.d*energy w v) := cost
        _ = _ := by ac_rfl
    rw [next,scale,Nat.succ_mul]
    calc
      _ = a*energy w (tick w v) + w.d*scale w n + w.d*(n*scale w n) := by ac_rfl
      _ ≤ w.d*(a*energy w v) + w.d*(n*scale w n) := Nat.add_le_add_right account _
      _ = w.d*(a*energy w v + n*scale w n) := (Nat.mul_add _ _ _).symm
      _ ≤ w.d*(a*energy w (flat 1)*scale w n) := Nat.mul_le_mul_left _ ih
      _ = _ := by ac_rfl

/-- Above unit total gain a uniform margin forces unbounded amplitude. -/
theorem growing_budget (w : Taps) (a : Nat) (margin : Margin w a) (high : w.d < mass w)
    (n : Nat) : n*scale w n ≤ a*energy w (response w n) := by
  induction n with
  | zero => simp
  | succ n ih =>
    let v := response w n
    have next : response w (n+1) = tick w v := rfl
    rw [next,scale,Nat.succ_mul]
    calc
      _ = w.d*(n*scale w n + scale w n) := by rw [Nat.mul_add]; ac_rfl
      _ ≤ w.d*(a*energy w v + a*v.x) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add ih (Nat.le_of_lt (margin n)))
      _ = a*(w.d*energy w v + w.d*v.x) := by rw [Nat.mul_add,Nat.mul_add]; ac_rfl
      _ ≤ a*energy w (tick w v) := Nat.mul_le_mul_left a (growth w high v)

theorem forced (w : Taps) (d : 0 < w.d) (a b : Nat) (margin : Margin w a)
    (bound : Bounded w b) : mass w = w.d := by
  have impossible (n k : Nat) (hi : k < n)
      (bad : n*scale w n ≤ k*scale w n) : False :=
    Nat.not_le_of_gt (Nat.mul_lt_mul_of_pos_right hi (positive w d n)) bad
  by_cases low : mass w < w.d
  · let k := a*energy w (flat 1)
    have budget := finite_budget w a margin low (k+1)
    exact False.elim (impossible (k+1) k (by omega)
      (Nat.le_trans (Nat.le_add_left _ _) budget))
  by_cases high : w.d < mass w
  · let k := a*energy w (flat 1)*b
    have budget := growing_budget w a margin high (k+1)
    have too : (k+1)*scale w (k+1) ≤ k*scale w (k+1) := by
      calc
        _ ≤ a*energy w (response w (k+1)) := budget
        _ ≤ a*(energy w (flat 1)*(b*scale w (k+1))) :=
          Nat.mul_le_mul_left _ (cap w b bound (k+1))
        _ = _ := by simp only [k,Nat.mul_assoc]
    exact False.elim (impossible (k+1) k (by omega) too)
  omega

/-! ## The two answers

The first answer must use the sign of the stored amplitude. The second
uses the current input. Training displays the two matching pairs. Transfer
includes the unseen pairs as well as every delay and every allowed error.
-/
structure Readout where
  old : Bool → Bool
  current : Bool → Bool

def Fit (g : Readout) := ∀ b, g.old b = b ∧ g.current b = b

def sense (b : Bool) (mag : Nat) (noise : Int) : Bool :=
  decide (0 < (if b then (mag:Int) else -(mag:Int)) + noise)

def Small (r : Nat) (noise : Int) := -(r:Int) ≤ noise ∧ noise ≤ (r:Int)

def Transfer (w : Taps) (a : Nat) :=
  ∀ g : Readout, Fit g → ∀ (t : Nat) (b packet : Bool) (noise : Int), Small (scale w t) noise →
    g.old (sense b (a*(response w t).x) noise) = b ∧ g.current packet = packet

theorem transfer_iff (w : Taps) (a : Nat) : Transfer w a ↔ Margin w a := by
  constructor
  · intro h t
    have at_edge := (h ⟨id,id⟩ (fun _ => ⟨rfl,rfl⟩) t true false (-(scale w t : Int))
      (by unfold Small; omega)).1
    simp [sense] at at_edge
    omega
  · intro h g fit t b packet noise allowed
    have fresh := (fit packet).2
    have gap := h t
    have correct : sense b (a*(response w t).x) noise = b := by
      unfold Small at allowed
      cases b <;> simp [sense] <;> omega
    rw [correct]
    exact ⟨(fit b).1,fresh⟩

/-- Extrageneralization with a single positive error tolerance for every
delay, under one finite amplitude bound. The tolerance is 1/a. -/
def StableTransfer (w : Taps) :=
  ∃ a b, 0 < a ∧ Transfer w a ∧ Bounded w b

theorem iff_critical (w : Taps) (d : 0 < w.d) : StableTransfer w ↔ Critical w := by
  rw [boundary]
  constructor
  · rintro ⟨a,b,_,tr,cap⟩
    exact forced w d a b ((transfer_iff w a).mp tr) cap
  · intro unit
    refine ⟨2,1,by decide,(transfer_iff w 2).mpr ?_,?_⟩
    · intro n
      rw [neutral_corner _ unit]
      have h := positive w d n
      simp only [flat]
      omega
    · intro n
      rw [neutral_corner _ unit,Nat.one_mul]
      exact Nat.le_refl _

def clocked : Taps := ⟨64,7,19,19,19⟩

theorem calibrated : Critical clocked ∧ StableTransfer clocked := by
  have exact_gain := (boundary clocked).mpr (by decide)
  exact ⟨exact_gain,(iff_critical clocked (by decide)).mpr exact_gain⟩

theorem original_gain_required (n : Nat) :
    StableTransfer ⟨64,n,19,19,19⟩ ↔ n = 7 := by
  rw [iff_critical ⟨64,n,19,19,19⟩ (show 0 < (64:Nat) by decide),boundary]
  simp only [mass]
  omega

/-! ## Strict behaviour on either side of the boundary

After four ticks the old register has been completely overwritten. The
following bounds give the geometric factor on each block. They apply to
integer numerators. The denominator per block is d^4.
-/

def Floor (v : State) (r : Nat) := r ≤ v.x ∧ r ≤ v.y ∧ r ≤ v.z ∧ r ≤ v.u

def block (w : Taps) := w.d * (w.d * (w.d * mass w))

theorem first_floor (w : Taps) (r : Nat) (v : State) (h : Floor v r) :
    mass w * r ≤ (tick w v).x := by
  simp only [mass,Nat.add_mul,tick]
  exact Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.mul_le_mul_left _ h.1) (Nat.mul_le_mul_left _ h.2.1))
    (Nat.mul_le_mul_left _ h.2.2.1)) (Nat.mul_le_mul_left _ h.2.2.2)

theorem low_tick (w : Taps) (slow : mass w ≤ w.d) (r : Nat) (v : State)
    (h : Limit v r) : Limit (tick w v) (w.d*r) :=
  ⟨Nat.le_trans (first_bound w r v h) (Nat.mul_le_mul_right r slow),
   Nat.mul_le_mul_left _ h.1,Nat.mul_le_mul_left _ h.2.1,Nat.mul_le_mul_left _ h.2.2.1⟩

theorem high_tick (w : Taps) (fast : w.d ≤ mass w) (r : Nat) (v : State)
    (h : Floor v r) : Floor (tick w v) (w.d*r) :=
  ⟨Nat.le_trans (Nat.mul_le_mul_right r fast) (first_floor w r v h),
   Nat.mul_le_mul_left _ h.1,Nat.mul_le_mul_left _ h.2.1,Nat.mul_le_mul_left _ h.2.2.1⟩

theorem low_cycle (w : Taps) (slow : mass w ≤ w.d) (r : Nat) (v : State)
    (h : Limit v r) : Limit (tick w (tick w (tick w (tick w v)))) (block w*r) := by
  have a := low_tick w slow _ _ h
  have b := low_tick w slow _ _ a
  have c := low_tick w slow _ _ b
  have x := first_bound w _ _ c
  have y := Nat.mul_le_mul_left w.d (first_bound w _ _ b)
  have z := Nat.mul_le_mul_left w.d (Nat.mul_le_mul_left w.d (first_bound w _ _ a))
  have u := Nat.mul_le_mul_left w.d (Nat.mul_le_mul_left w.d
    (Nat.mul_le_mul_left w.d (first_bound w _ _ h)))
  refine ⟨?_,?_,?_,?_⟩
  · exact Nat.le_trans x (Nat.le_of_eq (by unfold block; ac_rfl))
  · exact Nat.le_trans y (Nat.le_of_eq (by unfold block; ac_rfl))
  · exact Nat.le_trans z (Nat.le_of_eq (by unfold block; ac_rfl))
  · exact Nat.le_trans u (Nat.le_of_eq (by unfold block; ac_rfl))

theorem high_cycle (w : Taps) (fast : w.d ≤ mass w) (r : Nat) (v : State)
    (h : Floor v r) : Floor (tick w (tick w (tick w (tick w v)))) (block w*r) := by
  have a := high_tick w fast _ _ h
  have b := high_tick w fast _ _ a
  have c := high_tick w fast _ _ b
  have x := first_floor w _ _ c
  have y := Nat.mul_le_mul_left w.d (first_floor w _ _ b)
  have z := Nat.mul_le_mul_left w.d (Nat.mul_le_mul_left w.d (first_floor w _ _ a))
  have u := Nat.mul_le_mul_left w.d (Nat.mul_le_mul_left w.d
    (Nat.mul_le_mul_left w.d (first_floor w _ _ h)))
  refine ⟨?_,?_,?_,?_⟩
  · exact Nat.le_trans (Nat.le_of_eq (by unfold block; ac_rfl)) x
  · exact Nat.le_trans (Nat.le_of_eq (by unfold block; ac_rfl)) y
  · exact Nat.le_trans (Nat.le_of_eq (by unfold block; ac_rfl)) z
  · exact Nat.le_trans (Nat.le_of_eq (by unfold block; ac_rfl)) u

theorem contracts (w : Taps) (slow : mass w < w.d) (v : State) (r : Nat)
    (h : Limit v r) (n : Nat) :
    Limit (run w v (4*n)) (r*block w^n) := by
  induction n with
  | zero => simpa [run] using h
  | succ n ih =>
    rw [Nat.mul_succ,Nat.pow_succ,show r*(block w^n*block w) = block w*(r*block w^n) by ac_rfl]
    exact low_cycle w (Nat.le_of_lt slow) _ _ ih

theorem expands (w : Taps) (fast : w.d < mass w) (n : Nat) :
    Floor (response w (4*n)) (block w^n) := by
  induction n with
  | zero => exact ⟨Nat.le_refl _,Nat.le_refl _,Nat.le_refl _,Nat.le_refl _⟩
  | succ n ih =>
    rw [Nat.mul_succ,Nat.pow_succ,Nat.mul_comm (block w^n)]
    exact high_cycle w (Nat.le_of_lt fast) _ _ ih

theorem strict_sides (w : Taps) (d : 0 < w.d) :
    (mass w < w.d → block w < scale w 4) ∧ (w.d < mass w → scale w 4 < block w) := by
  have k : scale w 4 = w.d*(w.d*(w.d*w.d)) := by simp [scale]
  rw [k]
  constructor <;> intro h <;> exact Nat.mul_lt_mul_of_pos_left
    (Nat.mul_lt_mul_of_pos_left (Nat.mul_lt_mul_of_pos_left h d) d) d

#print axioms positive
#print axioms first_bound
#print axioms neutral_upper
#print axioms neutral_corner
#print axioms boundary
#print axioms balance
#print axioms decay
#print axioms growth
#print axioms bounded_register
#print axioms cap
#print axioms finite_budget
#print axioms growing_budget
#print axioms forced
#print axioms transfer_iff
#print axioms iff_critical
#print axioms calibrated
#print axioms original_gain_required
#print axioms first_floor
#print axioms low_tick
#print axioms high_tick
#print axioms low_cycle
#print axioms high_cycle
#print axioms contracts
#print axioms expands
#print axioms strict_sides

end NeutralDelay
