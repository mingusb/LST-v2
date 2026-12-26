import Init

/-!
# Maintaining a cue while transmitting arbitrary new bits

Each of 32 positions has three channels. Two have the same background
and opposite pulses at exactly one position. The third has its own
background. The position advances independently of the input.

This is the integer closed-loop reduction of the example in clocked.py.
The matrix implementation and the floating point measurement functions
are checked separately by scripts/coded_certificate.py.
-/
namespace CodedMemory

abbrev Slot := Fin 32
abbrev Bank := Option Bool
abbrev Channel := Slot × Bank
abbrev Word := Fin 8 → Bool
abbrev Vector := Channel → Int
abbrev Window := Fin 8 → Vector
abbrev Pattern := Slot → Int
abbrev Profile := Pattern × Pattern

def part (f : Profile) : Bank → Pattern
  | none => f.1
  | some _ => f.2

def ahead (t : Nat) (i : Slot) : Slot := ⟨(i.val + t) % 32, by omega⟩
def back (t : Nat) (i : Slot) : Slot := ahead (32 - t % 32) i

theorem back_ahead (t : Nat) (i : Slot) : back t (ahead t i) = i := by
  apply Fin.ext
  simp only [back,ahead]
  omega

theorem ahead_back (t : Nat) (i : Slot) : ahead t (back t i) = i := by
  apply Fin.ext
  simp only [back,ahead]
  omega

theorem advance (t k : Nat) (i : Slot) : back (t+k) (ahead t i) = back k i := by
  apply Fin.ext
  simp only [back,ahead]
  omega

/-- A periodic difference can realize any zero-sum integer background. -/
def carrier (f : Pattern) (i : Slot) := f (ahead 1 i) - f i

def pulse (a : Int) (bit : Bool) : Bank → Int
  | none => 0
  | some side => if side = bit then a else -a

def signal (f : Profile) (a : Int) (t : Nat) (bit : Bool) : Vector := fun i =>
  let j := back t i.1
  carrier (part f i.2) j + if j.val = 0 then pulse a bit i.2 else 0

def row (f : Profile) (a cue : Int) (t : Nat) (bit : Bool) : Vector :=
  fun i => cue + signal f a t bit i

def window (f : Profile) (a cue : Int) (t : Nat) (w : Word) : Window :=
  fun k => row f a cue (t+k.val) (w k)

def blank : Word := fun _ => false

def choose (w : Word) (i : Slot) :=
  if h : i.val < 8 then w ⟨i.val,h⟩ else false

def toggle (swap : Bool) : Bank → Bank
  | none => none
  | some b => some (if swap then !b else b)

theorem part_toggle (f : Profile) (s : Bool) (b : Bank) : part f (toggle s b) = part f b := by
  cases b <;> rfl

theorem pulse_toggle (a : Int) (b : Bool) (s : Bank) :
    pulse a b (toggle b s) = pulse a false s := by
  cases s with
  | none => rfl
  | some c => cases b <;> cases c <;> rfl

theorem twice (s : Bool) (b : Bank) : toggle s (toggle s b) = b := by
  cases b with
  | none => rfl
  | some c => cases s <;> cases c <;> rfl

/-- A single permutation for the entire window. A later payload never
rewrites a channel that has already carried a pulse in this window. -/
def relabel (t : Nat) (w : Word) (i : Channel) : Channel :=
  (ahead t i.1,toggle (choose w i.1) i.2)

def inverse (t : Nat) (w : Word) (i : Channel) : Channel :=
  (back t i.1,toggle (choose w (back t i.1)) i.2)

theorem inverse_left (t : Nat) (w : Word) (i : Channel) :
    inverse t w (relabel t w i) = i := by
  simp only [inverse,relabel,back_ahead,twice]

theorem inverse_right (t : Nat) (w : Word) (i : Channel) :
    relabel t w (inverse t w i) = i := by
  simp only [inverse,relabel,ahead_back,twice]

theorem unique_slot (i : Slot) (k : Fin 8) :
    (back k.val i).val = 0 ↔ i.val = k.val := by
  simp only [back,ahead]
  omega

theorem same_columns (f : Profile) (a cue : Int) (t : Nat) (w : Word)
    (k : Fin 8) (i : Channel) :
    window f a cue t w k (relabel t w i) = window f a cue 0 blank k i := by
  simp only [window,row,signal,relabel,advance,Nat.zero_add,blank,part_toggle]
  by_cases hit : (back k.val i.1).val = 0
  · have eq := (unique_slot _ _).mp hit
    have hi : i.1.val < 8 := by omega
    have ch : choose w i.1 = w k := by
      simp only [choose,dif_pos hi]
      rw [show (⟨i.1.val,hi⟩ : Fin 8) = k from Fin.ext eq]
    rw [ch,if_pos hit,if_pos hit]
    rw [pulse_toggle]
  · rw [if_neg hit,if_neg hit]
/-- Sum n consecutive integers beginning at the cursor p. -/
def total (f : Nat → Int) (p : Nat) : Nat → Int
  | 0 => 0
  | n+1 => total f p n + f (p+n)

theorem advance_sum (f : Nat → Int) (p n : Nat) :
    total f (p+1) n = total f p n + f (p+n) - f p := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    rw [total,total,ih,show p+1+n = p+(n+1) by omega]
    omega

theorem shift_sum (f : Nat → Int) (p n : Nat) (cycle : ∀ j, f (j+n) = f j) :
    total f p n = total f 0 n := by
  induction p with
  | zero => rfl
  | succ p ih => rw [advance_sum,cycle,ih]; omega

theorem total_eq (g f : Nat → Int) (n s : Nat)
    (same : ∀ j, g (j+s) = f j) : total g s n = total f 0 n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total,total,ih,Nat.add_comm s n,same,Nat.zero_add]


/-- A linear head reads the mean and a second head compares the banks. -/
def slot (j : Nat) : Slot := ⟨j % 32,by omega⟩
def entry (v : Vector) (s : Bank) (j : Nat) := v (slot j,s)
def bank (v : Vector) (s : Bank) := total (entry v s) 0 32

def term (f : Pattern) (cue amp : Int) (j : Nat) :=
  cue + (f (slot (j+1)) - f (slot j)) + (if j % 32 = 0 then amp else 0)

theorem sum_terms (f : Pattern) (cue amp : Int) (n : Nat) (len : n ≤ 32) :
    total (term f cue amp) 0 n = (n:Int)*cue + (f (slot n) - f (slot 0)) +
      (if n = 0 then 0 else amp) := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    rw [total,ih (by omega),Nat.zero_add]
    unfold term
    rw [show (↑(n+1) : Int) = (n:Int)+1 by omega,Int.add_mul,Int.one_mul]
    rw [Nat.mod_eq_of_lt (show n < 32 by omega),if_neg (Nat.succ_ne_zero n)]
    by_cases h : n = 0
    · rw [if_pos h,if_pos h]; omega
    · rw [if_neg h,if_neg h]; omega

theorem bank_value (f : Profile) (a cue : Int) (t : Nat) (b : Bool) (s : Bank) :
    bank (row f a cue t b) s = 32*cue + pulse a b s := by
  let g := entry (row f a cue t b) s
  have per : ∀ j, g (j+32) = g j := by
    intro j
    simp only [g,entry,slot,show (j+32)%32 = j%32 by omega]
  have sh : ∀ j, g (j+t) = term (part f s) cue (pulse a b s) j := by
    intro j
    have p : slot (j+t) = ahead t (slot j) := by
      apply Fin.ext
      simp only [slot,ahead]
      omega
    have q : ahead 1 (slot j) = slot (j+1) := by
      apply Fin.ext
      simp only [slot,ahead]
      omega
    simp only [g,entry,row,signal,p,back_ahead,carrier,q,term]
    rw [Int.add_assoc]
    rfl
  unfold bank
  rw [← shift_sum g t 32 per,total_eq _ _ 32 t sh,sum_terms _ _ _ _ (by decide)]
  rw [show slot 32 = slot 0 from rfl]
  simp

def mean (v : Vector) : Int := (bank v none + bank v (some false) + bank v (some true)) / 96
def contrast (v : Vector) := bank v (some true) - bank v (some false)
def decode (v : Vector) := decide (0 < contrast v)

theorem old_answer (f : Profile) (a cue : Int) (t : Nat) (b : Bool) :
    mean (row f a cue t b) = cue := by
  unfold mean
  rw [bank_value,bank_value,bank_value]
  cases b <;> simp [pulse] <;> omega

theorem new_contrast (f : Profile) (a cue : Int) (t : Nat) (b : Bool) :
    contrast (row f a cue t b) = if b then a+a else -(a+a) := by
  unfold contrast
  rw [bank_value,bank_value]
  cases b <;> simp [pulse] <;> omega

theorem new_answer (f : Profile) (a cue : Int) (t : Nat) (b : Bool) (pos : 0 < a) :
    decode (row f a cue t b) = b := by
  unfold decode
  rw [new_contrast]
  cases b <;> simp <;> omega

theorem distinct_words (f : Profile) (a cue : Int) (t : Nat) (v w : Word)
    (pos : 0 < a) (equal : window f a cue t v = window f a cue t w) : v = w := by
  funext k
  have hi := congrArg decode (congrFun equal k)
  simp only [window,new_answer _ _ _ _ _ pos] at hi
  exact hi

/-! ## The causal return and its cache

The first two linear maps cancel the encoded rotation. At fixed command
the gate retains 7/64 of the incoming cue. The three old cue values receive
weight 19/64 each. The following arithmetic is expressed in units of 1/256.
On registered trajectories division is exact.
-/
structure State where
  h : Vector
  x : Int
  y : Int
  z : Int

def filled (cue : Int) (h : Vector) : State := ⟨h,cue,cue,cue⟩

def command (f : Profile) (a : Int) (t : Nat) (b : Bool) (v : Vector) : Vector :=
  fun i => 64 * signal f a t b i - 7 * (v i - mean v)

def step (f : Profile) (a : Int) (t : Nat) (b : Bool) (s : State) : State :=
  let d := command f a t b s.h
  ⟨fun i => (d i + 7 * s.h i + 19 * (s.x + s.y + s.z)) / 64,mean s.h,s.x,s.y⟩

theorem one_step (f : Profile) (a cue : Int) (t : Nat) (b : Bool)
    (v : Vector) (ready : mean v = cue) :
    step f a t b (filled cue v) = filled cue (row f a cue t b) := by
  simp only [step,command,filled,ready]
  congr 1
  funext i
  unfold row
  omega

/-- The initial cue is used once. No later step is given the label. -/
def run (f : Profile) (a : Int) (bits : Nat → Bool) (s : State) : Nat → State
  | 0 => s
  | t+1 => step f a t (bits t) (run f a bits s t)

def start (f : Profile) (a cue : Int) := filled cue (row f a cue 31 false)

theorem trajectory (f : Profile) (a cue : Int) (bits : Nat → Bool) (t : Nat) :
    run f a bits (start f a cue) (t+1) = filled cue (row f a cue t (bits t)) := by
  induction t with
  | zero => exact one_step _ _ _ _ _ _ (old_answer _ _ _ _ _)
  | succ t ih =>
    rw [run,ih]
    exact one_step _ _ _ _ _ _ (old_answer _ _ _ _ _)

theorem both_answers (f : Profile) (a cue : Int) (bits : Nat → Bool) (t : Nat)
    (pos : 0 < a) :
    let v := (run f a bits (start f a cue) (t+1)).h
    mean v = cue ∧ decode v = bits t := by
  simp only [trajectory,filled,old_answer,new_answer _ _ _ _ _ pos,and_self]

def history (f : Profile) (a cue : Int) (bits : Nat → Bool) (t : Nat) : Window :=
  fun k => (run f a bits (start f a cue) (t+k.val+1)).h

theorem sliding (f : Profile) (a cue : Int) (bits : Nat → Bool) (t : Nat) :
    history f a cue bits t = window f a cue t (fun k => bits (t+k.val)) := by
  funext k
  simp only [history,trajectory,window,filled]


/-! ## Sensitivity of the whole register, including delayed values -/
def Within (r x y : Int) := x - y ≤ r ∧ y - x ≤ r

def Near (r : Int) (s t : State) :=
  (∀ i, Within r (s.h i) (t.h i)) ∧ Within r s.x t.x ∧ Within r s.y t.y ∧ Within r s.z t.z

theorem sum_bound (r : Int) (f g : Nat → Int) (n : Nat)
    (localBound : ∀ i, Within r (f i) (g i)) :
    Within ((n:Int)*r) (total f 0 n) (total g 0 n) := by
  induction n with
  | zero => simp [Within,total]
  | succ n ih =>
    have d := localBound n
    rw [total,total,Nat.zero_add,show (↑(n+1) : Int) = (n:Int)+1 by omega,Int.add_mul,Int.one_mul]
    unfold Within at d ih ⊢
    omega

theorem mean_bound (r : Int) (v w : Vector) (close : ∀ i, Within r (v i) (w i)) :
    Within r (mean v) (mean w) := by
  have a := sum_bound r (entry v (some false)) (entry w (some false)) 32
    (fun i => close (slot i,some false))
  have b := sum_bound r (entry v (some true)) (entry w (some true)) 32
    (fun i => close (slot i,some true))
  have c := sum_bound r (entry v none) (entry w none) 32 (fun i => close (slot i,none))
  unfold mean bank
  unfold Within at a b c ⊢
  omega

theorem step_bound (f : Profile) (a r : Int) (t : Nat) (b : Bool) (s u : State)
    (h : Near r s u) : Near r (step f a t b s) (step f a t b u) := by
  obtain ⟨hh,hx,hy,hz⟩ := h
  have hm := mean_bound r s.h u.h hh
  refine ⟨?_,hm,hx,hy⟩
  intro i
  simp only [step,command]
  unfold Within at hm hx hy hz ⊢
  omega

theorem nonexpanding (f : Profile) (a r : Int) (bits : Nat → Bool) (s u : State)
    (initial : Near r s u) (t : Nat) :
    Near r (run f a bits s t) (run f a bits u t) := by
  induction t with
  | zero => exact initial
  | succ t ih => exact step_bound _ _ _ _ _ _ _ ih

/-- A perturbation in the cue direction survives every step with unit gain. -/
theorem retained (f : Profile) (a c d : Int) (bits : Nat → Bool) (t : Nat) (i : Channel) :
    (run f a bits (start f a c) t).h i - (run f a bits (start f a d) t).h i = c-d := by
  cases t with
  | zero => simp only [run,start,filled,row]; omega
  | succ t => simp only [trajectory,filled,row]; omega

/-- The best possible uniform bound for the two registered initial states
is exactly their initial distance, at every horizon including zero. -/
theorem exact_gain (f : Profile) (a r c d : Int) (bits : Nat → Bool) (t : Nat) :
    Near r (run f a bits (start f a c) t) (run f a bits (start f a d) t) ↔ Within r c d := by
  constructor
  · intro h
    have k := h.1 (0,none)
    have eq := retained f a c d bits t (0,none)
    unfold Within at k ⊢
    omega
  · intro h
    apply nonexpanding
    refine ⟨?_,h,h,h⟩
    intro i
    simp only [start,filled,row]
    unfold Within at h ⊢
    omega

/-- If each earlier coordinate is perturbed by at most r and |cue| > r,
the sign of the readout stays correct for arbitrarily many later packets. -/
theorem robust_memory (f : Profile) (a r c : Int) (bits : Nat → Bool) (t : Nat)
    (u : State) (noise : Near r u (start f a c)) (margin : c < -r ∨ r < c) :
    (0 < mean (run f a bits u t).h) ↔ 0 < c := by
  have h := nonexpanding f a r bits _ _ noise t
  have m := mean_bound r (run f a bits u t).h (run f a bits (start f a c) t).h h.1
  have eq : mean (run f a bits (start f a c) t).h = c := by
    cases t with
    | zero => exact old_answer _ _ _ _ _
    | succ t => rw [trajectory]; exact old_answer _ _ _ _ _
  rw [eq] at m
  unfold Within at m
  omega

/-- Exact minimax radius for recalling a cue of either sign. For r ≥ m, the
zero-cue register is consistent with both labels and the same observations. -/
def signed (m : Int) (b : Bool) := if b then m else -m

theorem radius_iff (f : Profile) (a m r : Int) (bits : Nat → Bool) (t : Nat)
    (positive : 0 < m) :
    (∃ read : Vector → Bool, ∀ b u, Near r u (start f a (signed m b)) →
      read (run f a bits u t).h = b) ↔ r < m := by
  constructor
  · intro h
    obtain ⟨read,ok⟩ := h
    apply Int.lt_of_not_ge
    intro high
    have both (b : Bool) : Near r (start f a 0) (start f a (signed m b)) := by
      have h1 : Within r 0 (signed m b) := by cases b <;> simp [Within,signed] <;> omega
      refine ⟨?_,h1,h1,h1⟩
      intro i
      simp only [start,filled,row]
      unfold Within at h1 ⊢
      omega
    have impossible := (ok false _ (both false)).symm.trans (ok true _ (both true))
    contradiction
  · intro small
    refine ⟨fun v => decide (0 < mean v),?_⟩
    intro b u noise
    have mgn : signed m b < -r ∨ r < signed m b := by
      cases b <;> simp [signed] <;> omega
    have ch := robust_memory f a r _ bits t u noise mgn
    cases b <;> simp [signed] at ch ⊢ <;> omega

/-- Training observes only matching cue and current input, at one time. The
readouts are restricted to the mean and the sign of the bank contrast. -/
def Fit (f : Profile) (a m : Int) (old : Int → Bool) (fresh : Bool → Bool) :=
  ∀ b : Bool, let v := (run f a (fun _ => b) (start f a (signed m b)) 1).h
              old (mean v) = b ∧ fresh (decode v) = b

theorem realizable (f : Profile) (a m : Int) (pos : 0 < a) (high : 0 < m) :
    Fit f a m (fun x => decide (0 < x)) id := by
  intro b
  simp only [trajectory,filled,old_answer,new_answer _ _ _ _ _ pos,id_eq]
  cases b <;> simp [signed,high] <;> omega

/-- Every fit on the two diagonal cases answers both questions on every
combination, at every later time and for every intervening input sequence. -/
theorem extrageneralization (f : Profile) (a m : Int) (pos : 0 < a)
    (old : Int → Bool) (fresh : Bool → Bool) (fit : Fit f a m old fresh)
    (b : Bool) (bits : Nat → Bool) (t : Nat) :
    let v := (run f a bits (start f a (signed m b)) (t+1)).h
    old (mean v) = b ∧ fresh (decode v) = bits t := by
  have learn (c : Bool) : old (signed m c) = c ∧ fresh c = c := by
    have p := fit c
    simp only [trajectory,filled,old_answer,new_answer _ _ _ _ _ pos] at p
    exact p
  simp only [trajectory,filled,old_answer,new_answer _ _ _ _ _ pos]
  exact ⟨(learn b).1,(learn (bits t)).2⟩

/-! ## Why the physical channel ordering works

The first, second and third channels at location zero have addresses
0, 1 and 65. Advance the clock by j ↦ 13 j + 3 modulo 96. Multiplication
by 65 modulo 96 swaps the last two banks, fixing the first.
-/
def origin : Bank → Nat
  | none => 0
  | some true => 1
  | some false => 65

def turn (x : Nat) := (13*x+3)%96
def reflect (x : Nat) := (65*x)%96

def codeAt (s : Bank) : Nat → Nat
  | 0 => origin s
  | j+1 => turn (codeAt s j)

def address (i : Channel) := codeAt i.2 i.1.val

theorem range96 (s : Bank) (j : Nat) : codeAt s j < 96 := by
  cases j with
  | zero =>
    cases s with
    | none => decide
    | some b => cases b <;> decide
  | succ j => rw [codeAt,turn]; omega

theorem period (s : Bank) : codeAt s 32 = origin s := by
  cases s with
  | none => decide
  | some b => cases b <;> decide

theorem no_short_period (s : Bank) (n : Nat) (small : n < 32) (same : codeAt s n = origin s) :
    n = 0 := by
  have ok : ∀ j : Fin 32, codeAt s j.val = origin s → j.val = 0 := by
    cases s with
    | none => decide
    | some b => cases b <;> decide
  exact ok ⟨n,small⟩ same

theorem orbit_injective (s : Bank) (j k : Nat) (hj : j < 32) (hk : k < 32)
    (same : codeAt s j = codeAt s k) : j = k := by
  induction j generalizing k with
  | zero => exact (no_short_period s k hk same.symm).symm
  | succ j ih =>
    cases k with
    | zero => exact no_short_period s (j+1) hj same
    | succ k =>
      have a := range96 s j
      have b := range96 s k
      simp only [codeAt] at same
      unfold turn at same
      have back (x : Nat) : 37*((13*x+3)%96)%96 = (x+15)%96 := by omega
      have equality := congrArg (fun x => 37*x%96) same
      dsimp only at equality
      rw [back,back] at equality
      exact congrArg Nat.succ (ih k (by omega) (by omega) (by omega))

theorem residue (s : Bank) (k : Nat) : codeAt s k % 3 = origin s % 3 := by
  induction k with
  | zero => rfl
  | succ k ih => rw [codeAt,turn]; omega

theorem address_injective (i j : Channel) (same : address i = address j) : i = j := by
  obtain ⟨u,s⟩ := i
  obtain ⟨v,t⟩ := j
  have prev : ∀ x y, origin x % 3 = origin y % 3 → x = y := by
    intro x y
    cases x with
    | none =>
      cases y with
      | none => decide
      | some b => cases b <;> decide
    | some a =>
      cases y with
      | none => cases a <;> decide
      | some b => cases a <;> cases b <;> decide
  change codeAt s u.val = codeAt t v.val at same
  have st := prev s t (by rw [← residue s u.val,same,residue])
  subst t
  rw [Fin.ext (orbit_injective s _ _ u.isLt v.isLt same)]

def forward (i : Channel) : Channel := (ahead 1 i.1,i.2)
def cross (i : Channel) : Channel := (i.1,toggle true i.2)

theorem address_forward (i : Channel) : address (forward i) = turn (address i) := by
  change codeAt i.2 ((i.1.val+1)%32) = turn (codeAt i.2 i.1.val)
  by_cases e : i.1.val+1 < 32
  · rw [Nat.mod_eq_of_lt e,codeAt]
  · rw [show (i.1.val+1)%32 = 0 by omega,show i.1.val = 31 by omega]
    exact (period i.2).symm

theorem address_cross (i : Channel) : address (cross i) = reflect (address i) := by
  have all (s : Bank) (j : Nat) : codeAt (toggle true s) j = reflect (codeAt s j) := by
    induction j with
    | zero =>
      cases s with
      | none => decide
      | some b => cases b <;> decide
    | succ j ih =>
      simp only [codeAt,ih]
      unfold reflect turn
      omega
  exact all _ _

/-- Each frequency remapping has an inverse modulo 96. -/
theorem units (k : Nat) :
    (37*((13*k)%96))%96 = k%96 ∧ (65*((65*k)%96))%96 = k%96 := by
  omega

/-- The two permutations preserve the pairing of positive and negative
frequencies and fix the endpoints of the real half-spectrum. -/
theorem pairs (k : Nat) (hk : k ≤ 96) :
    ((13*(96-k))%96 + (13*k)%96)%96 = 0 ∧
    ((65*(96-k))%96 + (65*k)%96)%96 = 0 ∧
    13*48%96 = 48 ∧ 65*48%96 = 48 := by
  omega

/-! ## From channel symmetries to a fixed point -/
def Symmetric {V : Type} (summary : Window → V) :=
  ∀ x y : Window, ∀ p q : Channel → Channel,
    (∀ i, q (p i) = i) → (∀ i, p (q i) = i) →
    (∀ k i, x k (p i) = y k i) → summary x = summary y

def Unchanged {V : Type} (measure : Vector → V) (p : Channel → Channel) :=
  ∀ x y : Vector, (∀ i, x (p i) = y i) → measure x = measure y

theorem advance_row (f : Profile) (a cue : Int) (t : Nat) (b : Bool) (i : Channel) :
    row f a cue (t+1) b (forward i) = row f a cue t b i := by
  have h : back (t+1) (ahead 1 i.1) = back t i.1 := by
    rw [Nat.add_comm t 1,advance]
  simp only [row,signal,forward,h]

theorem flip_row (f : Profile) (a cue : Int) (t : Nat) (i : Channel) :
    row f a cue t true (cross i) = row f a cue t false i := by
  simp only [row,signal,cross,part_toggle,pulse_toggle]

theorem spatial {V : Type} (measure : Vector → V) (first : Unchanged measure forward)
    (second : Unchanged measure cross) (f : Profile) (a cue : Int) (t : Nat) (b : Bool) :
    measure (row f a cue t b) = measure (row f a cue 0 false) := by
  induction t with
  | zero =>
    cases b with
    | false => rfl
    | true => exact second _ _ (flip_row _ _ _ _)
  | succ t ih => exact (first _ _ (advance_row _ _ _ _ _)).trans ih

/-- A window statistic invariant under common column permutations and a
spatial statistic invariant under the two affine permutations may be
combined arbitrarily. The first complete window serves as the reference.
Neither the bits in the reference nor the measured bits are constrained. -/
theorem record_constant {V S Y : Type} (summary : Window → V) (symm : Symmetric summary)
    (power : Vector → S) (clock : Unchanged power forward) (pair : Unchanged power cross)
    (combine : V → S → Y) (f : Profile) (a cue : Int)
    (bits burn : Nat → Bool) (t : Nat) :
    let before := history f a cue burn 0
    let later := history f a cue bits t
    combine (summary later) (power (later 7)) =
      combine (summary before) (power (before 7)) := by
  have invariant (u : Nat → Bool) (n : Nat) :
      combine (summary (history f a cue u n)) (power (history f a cue u n 7)) =
        combine (summary (window f a cue 0 blank)) (power (row f a cue 0 false)) := by
    let word : Word := fun k => u (n+k.val)
    have first := symm (window f a cue n word) (window f a cue 0 blank)
      (relabel n word) (inverse n word) (inverse_left _ _) (inverse_right _ _)
      (same_columns _ _ _ _ _)
    rw [sliding]
    change combine (summary (window f a cue n word)) (power (window f a cue n word 7)) = _
    rw [first,show power (window f a cue n word 7) = power (row f a cue 0 false)
      from spatial _ clock pair f a cue _ _]
  exact (invariant bits t).trans (invariant burn 0).symm

/-- The same construction supports the three actual linear projections.
The expressions give outputs in the integer grid before division by 32. -/
def axes (v : Vector) :=
  let p := bank v none
  let q := bank v (some true)
  let r := bank v (some false)
  (2*(q+r), 3*(q-r), 2*p-q-r)

theorem projections (f : Profile) (a cue : Int) (t : Nat) (b : Bool) :
    axes (row f a cue t b) = (128*cue, if b then 6*a else -(6*a), 0) := by
  cases b <;> simp [axes,bank_value,pulse] <;> omega

theorem readout (f : Profile) (a cue : Int) (u : Nat → Bool) (t : Nat) :
    axes (run f a u (start f a cue) (t+1)).h =
      (128*cue, if u t then 6*a else -(6*a), 0) := by
  rw [trajectory]
  exact projections _ _ _ _ _

/-- The exact local, fixed-command coefficient is 7/64. Closing the loop
on all stored cue coordinates gives gain one in their common direction. -/
theorem cue_update (c : Int) : 7*c + 19*(c+c+c) = 64*c := by omega

/-! ## Computing with a returning hidden bit

Each observation can apply any chosen transition to the pulse already in
the hidden output. A direction instrument is a special case. A half turn
toggles the sign. Other observations can leave it alone. There is no
separate digital state passed from one call to the next.
-/
namespace Feedback

def previous : Nat → Nat
  | 0 => 31
  | t+1 => t

/-- Read the two channels that were changed by the last pulse. -/
def contact (t : Nat) (h : Vector) : Int :=
  h (slot t,some true) - h (slot t,some false)

theorem pulse_difference (f : Profile) (a cue : Int) (t : Nat) (b : Bool) :
    contact t (row f a cue t b) = if b then a+a else -(a+a) := by
  have place : slot t = ahead t (slot 0) := by
    apply Fin.ext
    simp [slot,ahead]
  unfold contact row signal
  rw [place]
  simp only [back_ahead]
  cases b <;> simp [slot,part,pulse] <;> omega

/-- A new local reading error at each comparison. Neither the previous
state nor the cue tap is replaced by a disturbed state. -/
def Accurate (a : Int) (error : Nat → Int) :=
  ∀ n, -(a+a) < error n ∧ error n < a+a

def read (t : Nat) (h : Vector) (e : Int) : Bool :=
  decide (0 < contact t h + e)

theorem read_iff (f : Profile) (a cue e : Int) (t : Nat) :
    (∀ b, read t (row f a cue t b) e = b) ↔ -(a+a) < e ∧ e ≤ a+a := by
  unfold read
  constructor
  · intro h
    have yes := h true
    have no := h false
    simp [pulse_difference] at yes no
    omega
  · intro bound b
    cases b <;> simp [pulse_difference] <;> omega

/-- The largest symmetric error radius on the contrast is 2a - 1. -/
theorem contact_radius (f : Profile) (a cue r : Int) (t : Nat) (nonneg : 0 ≤ r) :
    (∀ e, -r ≤ e → e ≤ r → ∀ b, read t (row f a cue t b) e = b) ↔ r < a+a := by
  constructor
  · intro h
    have good := (read_iff f a cue (-r) t).mp (h (-r) (by omega) (by omega))
    omega
  · intro h e lo hi
    exact (read_iff _ _ _ _ _).mpr (by omega)

variable {X : Type}

def state (rule : Bool → X → Bool) (initial : Bool) (u : Nat → X) : Nat → Bool
  | 0 => initial
  | n+1 => rule (state rule initial u n) (u n)

def closed (f : Profile) (a m : Int) (rule : Bool → X → Bool)
    (initial : Bool) (u : Nat → X) (error : Nat → Int) : Nat → State
  | 0 => filled (signed m initial) (row f a (signed m initial) 31 initial)
  | n+1 =>
    let s := closed f a m rule initial u error n
    let last := read (previous n) s.h (error n)
    step f a n (rule last (u n)) s

/-- A hidden self-connection implements the transition for an arbitrary
input alphabet. Reading errors within the allowed range never accumulate. -/
theorem implements (f : Profile) (a m : Int) (rule : Bool → X → Bool)
    (b : Bool) (u : Nat → X) (error : Nat → Int) (ok : Accurate a error) (n : Nat) :
    closed f a m rule b u error n =
      filled (signed m b) (row f a (signed m b) (previous n) (state rule b u n)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have reading := (read_iff f a (signed m b) (error n) (previous n)).mpr
      ⟨(ok n).1,Int.le_of_lt (ok n).2⟩
    simp only [closed,ih,filled,reading]
    exact one_step f a (signed m b) n (rule (state rule b u n) (u n)) _
      (old_answer f a (signed m b) (previous n) (state rule b u n))

def outputs (rule : Bool → X → Bool) (b : Bool) (u : Nat → X) (n : Nat) :=
  state rule b u (n+1)

theorem equivalent (f : Profile) (a m : Int) (rule : Bool → X → Bool)
    (b : Bool) (u : Nat → X) (error : Nat → Int) (ok : Accurate a error) (n : Nat) :
    closed f a m rule b u error (n+1) =
      run f a (outputs rule b u) (start f a (signed m b)) (n+1) := by
  rw [implements _ _ _ _ _ _ _ ok,trajectory]
  rfl

theorem fitted (f : Profile) (a m : Int) (pos : 0 < a) (rule : Bool → X → Bool)
    (old : Int → Bool) (current : Bool → Bool) (fit : Fit f a m old current)
    (b : Bool) (u : Nat → X) (error : Nat → Int) (ok : Accurate a error) (n : Nat) :
    let v := (closed f a m rule b u error (n+1)).h
    old (mean v) = b ∧ current (decode v) = state rule b u (n+1) := by
  rw [equivalent _ _ _ _ _ _ _ ok]
  exact extrageneralization f a m pos old current fit b (outputs rule b u) n

def span (f : Profile) (a m : Int) (rule : Bool → X → Bool) (b : Bool)
    (u : Nat → X) (error : Nat → Int) (t : Nat) : Window :=
  fun k => (closed f a m rule b u error (t+k.val+1)).h

theorem reduced (f : Profile) (a m : Int) (rule : Bool → X → Bool) (b : Bool)
    (u : Nat → X) (error : Nat → Int) (ok : Accurate a error) (t : Nat) :
    span f a m rule b u error t = history f a (signed m b) (outputs rule b u) t := by
  funext k
  simp only [span,history,equivalent _ _ _ _ _ _ _ ok]

theorem measurements {V S Y : Type} (summary : Window → V) (symm : Symmetric summary)
    (power : Vector → S) (clock : Unchanged power forward) (pair : Unchanged power cross)
    (combine : V → S → Y) (f : Profile) (a m : Int) (rule : Bool → X → Bool)
    (b : Bool) (u : Nat → X) (error : Nat → Int) (ok : Accurate a error)
    (burn : Nat → Bool) (t : Nat) :
    let first := history f a (signed m b) burn 0
    let last := span f a m rule b u error t
    combine (summary last) (power (last 7)) = combine (summary first) (power (first 7)) := by
  rw [reduced _ _ _ _ _ _ _ ok]
  exact record_constant summary symm power clock pair combine f a (signed m b)
    (outputs rule b u) burn t

/-- Direction on a two-position circle. The observation records a half
turn, not the position and not the desired answer. -/
def rotate (side changed : Bool) := if changed then !side else side

def oppositeFirst (u : Nat → Bool) : Nat → Bool
  | 0 => !(u 0)
  | t+1 => u (t+1)

theorem commute (s x : Bool) : rotate (!s) x = !(rotate s x) := by
  cases x <;> rfl

theorem antipodes (b : Bool) (u : Nat → Bool) (n : Nat) :
    state rotate (!b) u n = !(state rotate b u n) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [state,state,ih,commute]

theorem first_matters (b : Bool) (u : Nat → Bool) (n : Nat) :
    outputs rotate b (oppositeFirst u) n = !(outputs rotate b u n) := by
  induction n with
  | zero =>
    simp only [outputs,state,oppositeFirst]
    cases u 0 <;> simp [rotate]
  | succ n ih =>
    change rotate (outputs rotate b (oppositeFirst u) n) (u (n+1)) =
      !(rotate (outputs rotate b u n) (u (n+1)))
    rw [ih,commute]

def suffix (u : Nat → Bool) (n : Nat) : Fin n → Bool :=
  fun i => u (i.val+1)

/-- Even a reader given the initial cue in addition to the final n inputs
cannot solve both histories. They disagree only on the first increment. -/
theorem no_finite_suffix (b : Bool) (u : Nat → Bool) (n : Nat)
    (guess : Bool → (Fin n → Bool) → Bool) :
    ¬(guess b (suffix u n) = outputs rotate b u n ∧
      guess b (suffix (oppositeFirst u) n) = outputs rotate b (oppositeFirst u) n) := by
  have same : suffix (oppositeFirst u) n = suffix u n := by
    funext i
    rfl
  rw [same,first_matters]
  rintro ⟨p,q⟩
  have bad := p.symm.trans q
  have absurd_bit (x : Bool) : x ≠ !x := by cases x <;> decide
  exact absurd_bit _ bad

/-- Any desired sequence of signs can arise from a sequence of turns. -/
def changes (initial : Bool) (out : Nat → Bool) : Nat → Bool
  | 0 => decide (initial ≠ out 0)
  | t+1 => decide (out t ≠ out (t+1))

theorem to_destination (x y : Bool) : rotate x (decide (x ≠ y)) = y := by
  cases x <;> cases y <;> rfl

theorem all_streams (b : Bool) (out : Nat → Bool) (t : Nat) :
    outputs rotate b (changes b out) t = out t := by
  induction t with
  | zero => exact to_destination b (out 0)
  | succ t ih =>
    unfold outputs at ih ⊢
    rw [state,changes,ih,to_destination]

end Feedback

/-! ## A three-layer circuit with no clock input

The following exact implementation uses four possible conjunctions at
each of 32 sites, each taking a difference of two ReLU activations.
The first bank carries a marker at the next writing site. The difference
of the other banks at the old site carries the previous binary answer.
This is a feedforward function of one observation and the stored state.
-/
namespace Relay

open Feedback

/-- The chosen first background has a peak of 1061 at slot 1.
Every other entry is at most 1043. These are the only size conditions. -/
def Marker (f : Profile) :=
  carrier f.1 (slot 1) = 1061 ∧ ∀ i, i ≠ slot 1 → carrier f.1 i ≤ 1043

def ramp (x : Int) := if 0 < x then x else 0
def pulseGate (x : Int) := ramp (2*x+1) - ramp (2*x-1)

theorem plateau (x : Int) : (1 ≤ x → pulseGate x = 2) ∧ (x ≤ -1 → pulseGate x = 0) := by
  unfold pulseGate ramp
  split <;> split <;> omega

theorem pass (x : Int) : ramp x - ramp (-x) = x := by
  unfold ramp
  split <;> split <;> omega

def mark (h : Vector) (j : Nat) :=
  32 * h (slot (j+1),none) - bank h none - 32*1061

theorem at_next (f : Profile) (a m : Int) (t : Nat) (b : Bool) (j : Nat) :
    mark (row f a m t b) j =
      32*carrier f.1 (back t (slot (j+1))) - 32*1061 := by
  unfold mark
  rw [bank_value]
  simp only [pulse,row,signal,part,ite_self]
  omega

theorem marker_bound (f : Profile) (good : Marker f) (m : Int) (t : Nat) (b : Bool)
    (j : Nat) : let v := row f 172 m t b
                (j%32 = t%32 → mark v j = 0) ∧
                (j%32 ≠ t%32 → mark v j ≤ -576) := by
  dsimp only
  rw [at_next]
  have site : back t (slot (j+1)) = slot 1 ↔ j%32 = t%32 := by
    constructor
    · intro h
      have r := congrArg Fin.val h
      simp only [slot,back,ahead] at r
      omega
    · intro h
      apply Fin.ext
      simp only [slot,back,ahead]
      omega
  constructor
  · intro h
    rw [site.mpr h,good.1]
    decide
  · intro h
    have small := good.2 _ (fun e => h (site.mp e))
    omega

theorem contact_at (f : Profile) (m : Int) (t : Nat) (b : Bool) (j : Nat) :
    contact j (row f 172 m t b) =
      if j%32 = t%32 then signed 344 b else 0 := by
  by_cases h : j%32 = t%32
  · have e : slot j = slot t := Fin.ext h
    have eq (x : Vector) : contact j x = contact t x := by unfold contact; rw [e]
    rw [if_pos h,eq,pulse_difference]
    cases b <;> decide
  · have off : (back t (slot j)).val ≠ 0 := by
      simp only [back,ahead,slot]
      omega
    simp [h,contact,row,signal,part,off]

/-- The input sign is represented by ±344. For each fixed pair of
candidate signs (p,q), this score is affine in the observed input and h. -/
def score (h : Vector) (j : Nat) (p q bit : Bool) :=
  mark h j + signed (contact j h) p + signed (signed 344 bit) q - 344

def Drift := Nat → Bool → Bool → Int
def Budget (noise : Drift) := ∀ j p q, -343 ≤ noise j p q ∧ noise j p q ≤ 343

theorem detect (f : Profile) (good : Marker f) (m : Int) (t : Nat) (b bit : Bool)
    (noise : Drift) (safe : Budget noise) (j : Nat) (p q : Bool) :
    pulseGate (score (row f 172 m t b) j p q bit + noise j p q) =
      if j%32 = t%32 ∧ p = b ∧ q = bit then 2 else 0 := by
  have gate := plateau (score (row f 172 m t b) j p q bit + noise j p q)
  have err := safe j p q
  have k := marker_bound f good m t b j
  dsimp only at k
  by_cases same : j%32 = t%32
  · have eq := k.1 same
    have dx := contact_at f m t b j
    have signal : signed (contact j (row f 172 m t b)) p =
        if p = b then 344 else -344 := by
      rw [dx,if_pos same]
      cases p <;> cases b <;> decide
    have token : signed (signed 344 bit) q = if q = bit then 344 else -344 := by
      cases q <;> cases bit <;> decide
    by_cases both : p = b ∧ q = bit
    · rw [if_pos ⟨same,both⟩]
      apply gate.1
      unfold score
      rw [eq,signal,token,if_pos both.1,if_pos both.2]
      omega
    · rw [if_neg (fun h => both h.2)]
      apply gate.2
      unfold score
      rw [eq,signal,token]
      split <;> split <;> first | exact False.elim (both ⟨by assumption,by assumption⟩) | omega
  · have small := k.2 same
    rw [if_neg (fun h => same h.1)]
    apply gate.2
    unfold score
    rw [contact_at,if_neg same]
    have token : signed (signed 344 bit) q ≤ 344 := by
      cases q <;> cases bit <;> decide
    have zero : signed 0 p = 0 := by cases p <;> decide
    rw [zero]
    omega

/-- The two tasks use identical input features. Only the table of
outgoing linear coefficients depends on the chosen Boolean transition. -/
def twiceOutput (f : Profile) (rule : Bool → Bool → Bool)
    (h : Vector) (bit : Bool) (noise : Drift) (i : Channel) (j : Nat) : Int :=
  let term := fun p q => pulseGate (score h j p q bit + noise j p q) *
        signal f 172 (j+1) (rule p q) i
  term false false + term false true + term true false + term true true

def carrierNet (f : Profile) (rule : Bool → Bool → Bool) (h : Vector)
    (bit : Bool) (noise : Drift) : Vector := fun i =>
  total (twiceOutput f rule h bit noise i) 0 32 / 2

theorem per_site (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (m : Int) (t : Nat) (b bit : Bool) (noise : Drift) (safe : Budget noise)
    (i : Channel) (j : Nat) :
    twiceOutput f rule (row f 172 m t b) bit noise i j =
      if j%32 = t%32 then 2 * signal f 172 (t+1) (rule b bit) i else 0 := by
  simp only [twiceOutput,detect f good m t b bit noise safe]
  by_cases matchSlot : j%32 = t%32
  · have shift (a : Bool) : signal f 172 (j+1) a i = signal f 172 (t+1) a i := by
      have same : back (j+1) i.1 = back (t+1) i.1 := by
        apply Fin.ext
        simp only [back,ahead]
        omega
      simp only [signal,same]
    cases b <;> cases bit <;> simp [matchSlot,shift]
  · simp [matchSlot]

theorem accumulate (v : Nat → Int) (z : Int) (t : Nat)
    (entry : ∀ j, v j = if j%32 = t%32 then z else 0)
    (n : Nat) (limit : n ≤ 32) :
    total v 0 n = if t%32 < n then z else 0 := by
  induction n with
  | zero => rw [total,if_neg (by omega)]
  | succ n ih =>
    rw [total,ih (by omega),Nat.zero_add,entry,Nat.mod_eq_of_lt (show n < 32 by omega)]
    split <;> split <;> split <;> omega

theorem next_carrier (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (m : Int) (t : Nat) (b bit : Bool) (noise : Drift) (safe : Budget noise) :
    carrierNet f rule (row f 172 m t b) bit noise = signal f 172 (t+1) (rule b bit) := by
  funext i
  unfold carrierNet
  rw [accumulate _ _ _ (per_site f good rule m t b bit noise safe i) _ (by decide),
      if_pos (Nat.mod_lt t (by decide))]
  omega

/-- Carry a signed scalar exactly using an ordinary pair of ReLU units.
The mean and the three taps use eight hidden units together. -/
def carry (x : Int) := ramp x - ramp (-x)

def update (f : Profile) (rule : Bool → Bool → Bool)
    (s : State) (bit : Bool) (noise : Drift) : State :=
  let h := carrierNet f rule s.h bit noise
  let m := carry (mean s.h)
  let x := carry s.x
  let y := carry s.y
  let z := carry s.z
  let cue := (7*m+19*(x+y+z))/64
  ⟨fun i => h i + cue,m,x,y⟩

theorem exact_step (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (m : Int) (t : Nat) (b bit : Bool) (noise : Drift) (safe : Budget noise) :
    update f rule (filled m (row f 172 m t b)) bit noise =
      filled m (row f 172 m (t+1) (rule b bit)) := by
  simp only [update,filled,next_carrier f good rule m t b bit noise safe,
    old_answer,carry,pass,cue_update]
  have div : (64*m)/64=m := by omega
  simp only [div,row,Int.add_comm]
  rfl

def network (f : Profile) (rule : Bool → Bool → Bool) (m : Int) (b : Bool)
    (u : Nat → Bool) (error : Nat → Drift) : Nat → State
  | 0 => filled (signed m b) (row f 172 (signed m b) 31 b)
  | n+1 => update f rule (network f rule m b u error n) (u n) (error n)

theorem steps (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (m : Int) (b : Bool) (u : Nat → Bool) (error : Nat → Drift)
    (safe : ∀ n, Budget (error n)) (n : Nat) :
    network f rule m b u error n =
      filled (signed m b) (row f 172 (signed m b) (previous n) (state rule b u n)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [network,ih,exact_step _ good _ _ _ _ _ _ (safe n)]
    have phase (t : Nat) (v : Bool) (c : Int) :
        row f 172 c (previous t + 1) v = row f 172 c t v := by
      funext i
      have same : back (previous t + 1) i.1 = back t i.1 := by
        apply Fin.ext
        cases t <;> simp [back,ahead,previous] <;> omega
      simp only [row,signal,same]
    rw [phase]
    rfl

theorem quiet : Accurate 172 (fun _ => 0) := by
  intro _n
  change -(172+172 : Int) < 0 ∧ (0:Int) < 172+172
  decide

/-- Equality for all sequence lengths, with the phase and previous answer
reconstructed by a shallow network from its own previous hidden output. -/
theorem sequence (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (m : Int) (b : Bool) (u : Nat → Bool) (error : Nat → Drift)
    (safe : ∀ n, Budget (error n)) (n : Nat) :
    network f rule m b u error n = closed f 172 m rule b u (fun _ => 0) n := by
  rw [steps _ good _ _ _ _ _ safe,
      implements _ _ _ _ _ _ _ quiet]

theorem transfer (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (m : Int) (b : Bool) (u : Nat → Bool) (error : Nat → Drift)
    (safe : ∀ n, Budget (error n)) (n : Nat)
    (old : Int → Bool) (current : Bool → Bool) (fit : Fit f 172 m old current) :
    let h := (network f rule m b u error (n+1)).h
    old (mean h) = b ∧ current (decode h) = state rule b u (n+1) := by
  rw [sequence _ good _ _ _ _ _ safe]
  exact fitted _ _ _ (by decide) _ _ _ fit _ _ _ quiet _

/-- At an error of -344 the correct conjunction can output half its
prescribed pulse. No wider symmetric interval preserves every selector. -/
theorem endpoint : pulseGate (344-344) = 1 ∧ pulseGate (-344+344) = 1 := by decide

end Relay

/-! ## Recovering after a new disturbance on every return

All 96 hidden channels, three delayed means and the current input can
each be perturbed independently in integer units of 1/256. The ordinary
linear carry is replaced by a continuous piecewise linear repair. The
repair agrees with the identity near each clean mean. Its two plateaus
map all other admissible grid points back to the appropriate clean value.
-/
namespace Refresh

open Feedback Relay

/-- Twice a triangular displacement. The denominator parameter lets us
state and prove its exact local slope on every rational grid. -/
def lobe (d a : Int) :=
  ramp (2*d-2*a) - 2*ramp (2*d-a) + 2*ramp (2*d+a) - ramp (2*d+2*a)

theorem linear (d a : Int) (ha : 0 < a) (h : Within a (2*d) 0) :
    lobe d a = 2*d := by
  unfold Within at h
  unfold lobe ramp
  split <;> split <;> split <;> split <;> omega

theorem outside (d a : Int) (ha : 0 < a) (h : a ≤ d ∨ d ≤ -a) :
    lobe d a = 0 := by
  unfold lobe ramp
  split <;> split <;> split <;> split <;> omega

theorem on_grid (d : Int) : lobe d 1 = 0 := by
  by_cases h : d = 0
  · rw [h]; decide
  exact outside d 1 (by decide) (by omega)

/-- x/a is the sum of channels, or 96 times a tap. The centre is 96*307.
The returned value is scaled by 2a. Twelve ReLU units suffice per scalar. -/
def repair (x a : Int) :=
  let t := 29472*a
  2*(ramp (2*x) - ramp (2*x-t) - ramp (-2*x) + ramp (-2*x-t)) +
    lobe (x-t) a + lobe (x+t) a

theorem positive (x a : Int) (ha : 0 < a) (hx : 29472*a ≤ 2*x) :
    repair x a = 58944*a + lobe (x-29472*a) a := by
  have far := outside (x+29472*a) a ha (by omega)
  simp only [repair,far,ramp]
  split <;> split <;> split <;> split <;> omega

theorem negative (x a : Int) (ha : 0 < a) (hx : 2*x ≤ -29472*a) :
    repair x a = -58944*a + lobe (x+29472*a) a := by
  have far := outside (x-29472*a) a ha (by omega)
  simp only [repair,far,ramp]
  split <;> split <;> split <;> split <;> omega

/-- The cleaner is exactly linear within half a sum unit on either side
of each reference. The shift and the four original taps have local gain one
along a constant common-mode displacement. -/
theorem local_identity (x a : Int) (sign : Bool) (ha : 0 < a)
    (near : Within a (2*x) (signed (58944*a) sign)) : repair x a = 2*x := by
  cases sign <;> simp [signed,Within] at near
  · rw [negative x a ha (by omega),linear _ a ha (by unfold Within; omega)]
    omega
  · rw [positive x a ha (by omega),linear _ a ha (by unfold Within; omega)]
    omega

def restore (x : Int) := repair x 1 / 192

theorem reset (x : Int) (b : Bool) (near : Within 480 x (96*signed 307 b)) :
    repair x 1 = 192*signed 307 b := by
  cases b <;> simp [Within,signed] at near ⊢
  · rw [negative x 1 (by decide) (by omega),on_grid] <;> decide
  · rw [positive x 1 (by decide) (by omega),on_grid] <;> decide

theorem restored (x : Int) (b : Bool) (near : Within 480 x (96*signed 307 b)) :
    restore x = signed 307 b := by
  unfold restore
  rw [reset x b near]
  omega

def mass (h : Vector) := bank h none + bank h (some false) + bank h (some true)

theorem hidden (f : Profile) (s b : Bool) (t : Nat) (v : Vector)
    (near : ∀ i, Within 5 (v i) (row f 172 (signed 307 s) t b i)) :
    restore (mass v) = signed 307 s := by
  apply restored
  have small (k : Bank) : Within 160 (bank v k) (32*signed 307 s + pulse 172 b k) := by
    rw [← bank_value f 172 (signed 307 s) t b k]
    exact sum_bound 5 (entry v k) (entry (row f 172 (signed 307 s) t b) k) 32
      (fun i => near (slot i,k))
  have x := small none
  have y := small (some false)
  have z := small (some true)
  cases b <;> simp [mass,Within,pulse] at x y z ⊢ <;> omega

theorem lag (x : Int) (s : Bool) (near : Within 5 x (signed 307 s)) :
    restore (96*x) = signed 307 s := by
  apply restored
  unfold Within at near ⊢
  omega

/-- Relate physical channel errors to the selector scores in Relay. -/
def actual (e : Int) : Drift := fun _ _ q => signed e q

def difference (u v : Vector) (bit : Bool) (e : Int) : Drift :=
  fun j p q => score v j p q bit + signed e q - score u j p q bit

theorem score_budget (u v : Vector) (bit : Bool) (e : Int)
    (near : ∀ i, Within 5 (v i) (u i)) (small : Within 5 e 0) :
    Budget (difference u v bit e) := by
  intro j p q
  have a := near (slot (j+1),none)
  have x := near (slot j,some true)
  have y := near (slot j,some false)
  have totalA : Within 160 (bank v none) (bank u none) :=
    sum_bound 5 (entry v none) (entry u none) 32 (fun i => near (slot i,none))
  unfold Within at a x y totalA small
  cases p <;> cases q <;> simp [difference,score,signed,mark,contact] <;> omega

theorem carrier_eq (f : Profile) (rule : Bool → Bool → Bool)
    (u v : Vector) (bit : Bool) (e : Int) :
    carrierNet f rule v bit (actual e) =
      carrierNet f rule u bit (difference u v bit e) := by
  have same (j : Nat) (p q : Bool) : score u j p q bit + difference u v bit e j p q =
      score v j p q bit + actual e j p q := by
    unfold difference actual
    omega
  have table (i : Channel) : twiceOutput f rule v bit (actual e) i =
      twiceOutput f rule u bit (difference u v bit e) i := by
    funext j
    simp only [twiceOutput,same]
  funext i
  unfold carrierNet
  rw [table]

/-- This rule takes only the disturbed state and disturbed input.
The ideal state is used solely in the correctness proof. -/
def clean (f : Profile) (rule : Bool → Bool → Bool)
    (v : State) (bit : Bool) (e : Int) : State :=
  let h := carrierNet f rule v.h bit (actual e)
  let m := restore (mass v.h)
  let x := restore (96*v.x)
  let y := restore (96*v.y)
  let z := restore (96*v.z)
  let cue := (7*m+19*(x+y+z))/64
  ⟨fun i => h i + cue,m,x,y⟩

theorem correct (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (s b bit : Bool) (t : Nat) (v : State) (e : Int)
    (near : Near 5 v (filled (signed 307 s) (row f 172 (signed 307 s) t b)))
    (small : Within 5 e 0) :
    clean f rule v bit e =
      Relay.update f rule (filled (signed 307 s) (row f 172 (signed 307 s) t b))
        bit (fun _ _ _ => 0) := by
  have quietScore : Budget (fun _ _ _ => 0) := by intro _ _ _; change (-343:Int) ≤ 0 ∧ (0:Int) ≤ 343; decide
  rw [exact_step _ good _ _ _ _ _ _ quietScore]
  rcases near with ⟨hh,hx,hy,hz⟩
  let u := row f 172 (signed 307 s) t b
  have safe := score_budget u v.h bit e hh small
  have recovered : carrierNet f rule v.h bit (actual e) = signal f 172 (t+1) (rule b bit) := by
    rw [carrier_eq f rule u]
    exact next_carrier f good rule _ t b bit _ safe
  simp only [clean,recovered,hidden f s b t v.h hh,lag v.x s hx,lag v.y s hy,lag v.z s hz,
    cue_update]
  have div (m : Int) : 64*m/64=m := by omega
  simp only [div,filled,row,Int.add_comm]
  rfl

/-- The corruption can change on each return and depend on the state. -/
def iterate (f : Profile) (rule : Bool → Bool → Bool) (s : Bool) (u : Nat → Bool)
    (fault : Nat → State → State) (e : Nat → Int) : Nat → State
  | 0 => filled (signed 307 s) (row f 172 (signed 307 s) 31 s)
  | n+1 => clean f rule (fault n (iterate f rule s u fault e n)) (u n) (e n)

theorem recovery (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (s : Bool) (u : Nat → Bool) (fault : Nat → State → State) (e : Nat → Int)
    (bounded : ∀ n v, Near 5 (fault n v) v) (input : ∀ n, Within 5 (e n) 0) (n : Nat) :
    iterate f rule s u fault e n =
      network f rule 307 s u (fun _ _ _ _ => 0) n := by
  have safe : ∀ _n : Nat, Budget (fun _ _ _ => 0) := by intro _ _ _ _; change (-343:Int) ≤ 0 ∧ (0:Int) ≤ 343; decide
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [iterate,network,ih,steps f good rule 307 s u _ safe n]
    exact correct f good rule _ _ _ _ _ _ (bounded n _) (input n)

theorem answers (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (s : Bool) (u : Nat → Bool) (fault : Nat → State → State) (e : Nat → Int)
    (bounded : ∀ n v, Near 5 (fault n v) v) (input : ∀ n, Within 5 (e n) 0) (n : Nat)
    (old : Int → Bool) (fresh : Bool → Bool) (fit : Fit f 172 307 old fresh) :
    let h := (iterate f rule s u fault e (n+1)).h
    old (mean h) = s ∧ fresh (decode h) = state rule s u (n+1) := by
  have safe : ∀ _n : Nat, Budget (fun _ _ _ => 0) := by intro _ _ _ _; change (-343:Int) ≤ 0 ∧ (0:Int) ≤ 343; decide
  rw [recovery f good rule s u fault e bounded input]
  exact transfer f good rule 307 s u _ safe n old fresh fit

theorem measurements {V S Y : Type} (summary : Window → V) (symm : Symmetric summary)
    (power : Vector → S) (clock : Unchanged power forward) (pair : Unchanged power cross)
    (combine : V → S → Y) (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool)
    (s : Bool) (u : Nat → Bool) (fault : Nat → State → State) (e : Nat → Int)
    (bounded : ∀ n v, Near 5 (fault n v) v) (input : ∀ n, Within 5 (e n) 0)
    (burn : Nat → Bool) (t : Nat) :
    let first := history f 172 (signed 307 s) burn 0
    let last : Window := fun k => (iterate f rule s u fault e (t+k.val+1)).h
    combine (summary last) (power (last 7)) = combine (summary first) (power (first 7)) := by
  have safe : ∀ _n : Nat, Budget (fun _ _ _ => 0) := by intro _ _ _ _; change (-343:Int) ≤ 0 ∧ (0:Int) ≤ 343; decide
  have same : (fun k : Fin 8 => (iterate f rule s u fault e (t+k.val+1)).h) =
      span f 172 307 rule s u (fun _ => 0) t := by
    funext k
    simp only [span,recovery f good rule s u fault e bounded input,
      Relay.sequence f good rule 307 s u _ safe]
  rw [same]
  exact Feedback.measurements summary symm power clock pair combine f 172 307 rule
    s u _ quiet burn t

/-- A uniform integer radius of six is impossible for this network.
At phase zero, reduce the winning A marker by six. Raise the other
31 A entries by six. Leave all pulse channels, taps and input alone. -/
def damage (h : Vector) : Vector := fun i =>
  if i.2 = none then h i + (if i.1 = slot 1 then -6 else 6) else h i

theorem bounded_damage (h : Vector) (i : Channel) : Within 6 (damage h i) (h i) := by
  unfold Within damage
  split <;> try split
  all_goals omega

theorem damaged_bank (h : Vector) : bank (damage h) none = bank h none + 180 := by
  have partialSum (n : Nat) (len : n ≤ 32) :
      total (entry (damage h) none) 0 n =
        total (entry h none) 0 n + 6*(n:Int) - (if 1<n then 12 else 0) := by
    induction n with
    | zero => simp [total]
    | succ n ih =>
      rw [total,total,ih (by omega),Nat.zero_add]
      have index : slot n = slot 1 ↔ n = 1 := by
        constructor
        · intro eq
          have same := congrArg Fin.val eq
          simp only [slot] at same
          omega
        · intro k
          rw [k]
      simp only [entry,damage,ite_true,index]
      split <;> split <;> split <;> omega
  unfold bank
  rw [partialSum 32 (by decide)]
  omega

theorem dark (f : Profile) (good : Marker f) (j : Nat) (p q : Bool) :
    pulseGate (score (damage (row f 172 307 0 true)) j p q true) = 0 := by
  let h := row f 172 307 0 true
  have bound := marker_bound f good 307 0 true j
  dsimp only at bound
  have delta : mark (damage h) j = mark h j +
      (if j%32 = 0%32 then -372 else 12) := by
    have loc : slot (j+1) = slot 1 ↔ j%32 = 0%32 := by
      constructor
      · intro eq
        have same := congrArg Fin.val eq
        simp only [slot] at same
        omega
      · intro k
        apply Fin.ext
        simp only [slot]
        omega
    unfold mark
    rw [damaged_bank]
    simp only [damage,ite_true,loc]
    split <;> omega
  have same : contact j (damage h) = contact j h := by simp [damage,contact]
  apply (plateau _).2
  unfold score
  rw [delta,same]
  simp only [h,contact_at]
  by_cases hit : j%32 = 0%32
  · rw [if_pos hit,bound.1 hit,if_pos hit]
    cases p <;> cases q <;> decide
  · have away := bound.2 hit
    rw [if_neg hit,if_neg hit]
    cases p <;> cases q <;> simp [signed] <;> omega

theorem erased (f : Profile) (good : Marker f) (rule : Bool → Bool → Bool) :
    let v := filled 307 (damage (row f 172 307 0 true))
    Near 6 v (filled 307 (row f 172 307 0 true)) ∧
    (clean f rule v true 0).h ≠ row f 172 307 1 (rule true true) := by
  dsimp only
  constructor
  · exact ⟨bounded_damage _, by simp [Within,filled], by simp [Within,filled], by simp [Within,filled]⟩
  · have zero : carrierNet f rule (damage (row f 172 307 0 true)) true (actual 0)
        = (fun _ => 0) := by
      have table (i : Channel) (j : Nat) :
          twiceOutput f rule (damage (row f 172 307 0 true)) true (actual 0) i j = 0 := by
        have z (p q : Bool) : actual 0 j p q = 0 := by cases q <;> simp [actual,signed]
        simp only [twiceOutput,z,Int.add_zero,dark f good,Int.zero_mul]
      funext i
      unfold carrierNet
      rw [accumulate _ 0 0 (fun j => by rw [table,ite_self]) _ (by decide)]
      simp
    intro eq
    have reading := congrArg (contact 1) eq
    rw [contact_at,if_pos rfl] at reading
    simp only [clean,filled,zero,contact] at reading
    cases eqb : rule true true <;> simp [eqb,signed] at reading

/-- Use the same detectors with a second decoder to recover the entire
previous register before applying any function of the register and input.
The old pulse is written with the phase advance undone. -/
def rebuild (f : Profile) (v : State) (bit : Bool) (e : Int) : State :=
  let g := carrierNet f (fun old _ => old) v.h bit (actual e)
  let m := restore (mass v.h)
  ⟨fun i => m + g (forward i),restore (96*v.x),restore (96*v.y),restore (96*v.z)⟩

theorem decoded (f : Profile) (good : Marker f) (s b bit : Bool) (t : Nat)
    (v : State) (e : Int)
    (near : Near 5 v (filled (signed 307 s) (row f 172 (signed 307 s) t b)))
    (small : Within 5 e 0) :
    rebuild f v bit e = filled (signed 307 s) (row f 172 (signed 307 s) t b) := by
  rcases near with ⟨hh,hx,hy,hz⟩
  let u := row f 172 (signed 307 s) t b
  have safe := score_budget u v.h bit e hh small
  have g : carrierNet f (fun old _ => old) v.h bit (actual e) = signal f 172 (t+1) b := by
    rw [carrier_eq f _ u]
    exact next_carrier f good (fun old _ => old) _ t b bit _ safe
  have shifted : (fun i => signed 307 s + signal f 172 (t+1) b (forward i)) = u := by
    funext i
    exact advance_row f 172 (signed 307 s) t b i
  change rebuild f v bit e = filled (signed 307 s) u
  simpa only [rebuild,g,hidden f s b t v.h hh,lag v.x s hx,lag v.y s hy,lag v.z s hz,
    filled] using congrArg (filled (signed 307 s)) shifted

theorem same_step {Y : Type} (next : State → Bool → Y)
    (f : Profile) (good : Marker f) (s b bit : Bool) (t : Nat) (v : State) (e : Int)
    (near : Near 5 v (filled (signed 307 s) (row f 172 (signed 307 s) t b)))
    (small : Within 5 e 0) :
    next (rebuild f v bit e) (decide (0 < signed 344 bit + e)) =
      next (filled (signed 307 s) (row f 172 (signed 307 s) t b)) bit := by
  have input : decide (0 < signed 344 bit + e) = bit := by
    unfold Within at small
    cases bit <;> simp [signed] <;> omega
  rw [decoded f good s b bit t v e near small,input]

end Refresh

#print axioms back_ahead
#print axioms ahead_back
#print axioms advance
#print axioms part_toggle
#print axioms pulse_toggle
#print axioms twice
#print axioms inverse_left
#print axioms inverse_right
#print axioms unique_slot
#print axioms same_columns
#print axioms advance_sum
#print axioms shift_sum
#print axioms total_eq
#print axioms sum_terms
#print axioms bank_value
#print axioms old_answer
#print axioms new_contrast
#print axioms new_answer
#print axioms distinct_words
#print axioms one_step
#print axioms trajectory
#print axioms both_answers
#print axioms sliding
#print axioms sum_bound
#print axioms mean_bound
#print axioms step_bound
#print axioms nonexpanding
#print axioms retained
#print axioms exact_gain
#print axioms robust_memory
#print axioms radius_iff
#print axioms realizable
#print axioms extrageneralization
#print axioms range96
#print axioms period
#print axioms no_short_period
#print axioms orbit_injective
#print axioms residue
#print axioms address_injective
#print axioms address_forward
#print axioms address_cross
#print axioms units
#print axioms pairs
#print axioms advance_row
#print axioms flip_row
#print axioms spatial
#print axioms record_constant
#print axioms projections
#print axioms readout
#print axioms cue_update
#print axioms Feedback.pulse_difference
#print axioms Feedback.read_iff
#print axioms Feedback.contact_radius
#print axioms Feedback.implements
#print axioms Feedback.equivalent
#print axioms Feedback.fitted
#print axioms Feedback.reduced
#print axioms Feedback.measurements
#print axioms Feedback.commute
#print axioms Feedback.antipodes
#print axioms Feedback.first_matters
#print axioms Feedback.no_finite_suffix
#print axioms Feedback.to_destination
#print axioms Feedback.all_streams
#print axioms Relay.plateau
#print axioms Relay.pass
#print axioms Relay.at_next
#print axioms Relay.marker_bound
#print axioms Relay.contact_at
#print axioms Relay.detect
#print axioms Relay.per_site
#print axioms Relay.accumulate
#print axioms Relay.next_carrier
#print axioms Relay.exact_step
#print axioms Relay.steps
#print axioms Relay.quiet
#print axioms Relay.sequence
#print axioms Relay.transfer
#print axioms Relay.endpoint
#print axioms Refresh.linear
#print axioms Refresh.outside
#print axioms Refresh.on_grid
#print axioms Refresh.positive
#print axioms Refresh.negative
#print axioms Refresh.local_identity
#print axioms Refresh.reset
#print axioms Refresh.restored
#print axioms Refresh.hidden
#print axioms Refresh.lag
#print axioms Refresh.score_budget
#print axioms Refresh.carrier_eq
#print axioms Refresh.correct
#print axioms Refresh.recovery
#print axioms Refresh.answers
#print axioms Refresh.measurements
#print axioms Refresh.bounded_damage
#print axioms Refresh.damaged_bank
#print axioms Refresh.dark
#print axioms Refresh.erased
#print axioms Refresh.decoded
#print axioms Refresh.same_step

end CodedMemory
