import Init

/-!
# Why the spatial power measurement is invariant

A permutation of channels generally changes a Fourier spectrum. Here
both allowed channel transformations are affine permutations of the
cyclic group of order 96. We prove that they just permute the 49 real
frequency representatives. Translation cancels in the phase difference
of each pair of channels. The final sum can include normalization by
total power and the regularizers in the measurement.

No analytic property of a logarithm or cosine is required. Write real
power as a double sum with the pair term x_i x_j cos(2π r/96), where r
is the unsigned cyclic difference of the two phases. The proof works
for any such function of two values and the unsigned difference.
-/
namespace PowerSpectrum

structure Perm (n : Nat) (p q : Nat → Nat) : Prop where
  forward : ∀ i, i < n → p i < n
  backward : ∀ i, i < n → q i < n
  left : ∀ i, i < n → q (p i) = i
  right : ∀ i, i < n → p (q i) = i

theorem reverse {n : Nat} {p q : Nat → Nat} (h : Perm n p q) : Perm n q p :=
  ⟨h.backward,h.forward,h.right,h.left⟩

/-- Only the stated addition laws enter finite reindexing. -/
class SumLaws (R : Type) [OfNat R 0] [Add R] : Prop where
  empty : ∀ x : R, x+0 = x
  assoc : ∀ x y z : R, (x+y)+z = x+(y+z)
  swap : ∀ x y : R, x+y = y+x

variable {R : Type} [OfNat R 0] [Add R]

def total (v : Nat → R) : Nat → R
  | 0 => 0
  | n+1 => total v n + v n

theorem agree (v w : Nat → R) (n : Nat) (eq : ∀ i, i < n → v i = w i) :
    total v n = total w n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [total,total,ih (fun i hi => eq i (by omega)),eq n (by omega)]

variable [SumLaws R]

theorem zero_total (n : Nat) : total (fun _ => (0:R)) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total,ih,SumLaws.empty]

theorem linear (v w : Nat → R) (n : Nat) :
    total (fun i => v i + w i) n = total v n + total w n := by
  induction n with
  | zero => exact (SumLaws.empty 0).symm
  | succ n ih =>
    simp only [total,ih]
    rw [SumLaws.assoc,← SumLaws.assoc (total w n),SumLaws.swap (total w n) (v n),
        SumLaws.assoc (v n),← SumLaws.assoc]

theorem transpose (v : Nat → Nat → R) (m n : Nat) :
    total (fun i => total (v i) n) m =
      total (fun j => total (fun i => v i j) m) n := by
  induction n with
  | zero => exact zero_total m
  | succ n ih =>
    simp only [total]
    rw [linear,ih]

theorem single (v : Nat → R) (j n : Nat) :
    total (fun i => if i = j then v i else 0) n = if j < n then v j else 0 := by
  induction n with
  | zero => rw [total,if_neg (by omega)]
  | succ n ih =>
    rw [total,ih]
    by_cases e : n = j
    · subst j
      simp only [Nat.lt_irrefl,if_false,if_true,Nat.lt_succ_self]
      rw [SumLaws.swap,SumLaws.empty]
    · rw [if_neg e,SumLaws.empty]
      split <;> split <;> first | rfl | omega

theorem reindex (v : Nat → R) {n : Nat} {p q : Nat → Nat} (bij : Perm n p q) :
    total (fun i => v (p i)) n = total v n := by
  let matrix := fun i j => if j = p i then v j else 0
  calc
    _ = total (fun i => total (matrix i) n) n := by
      apply agree
      intro i hi
      simp only [matrix,single,if_pos (bij.forward i hi)]
    _ = total (fun j => total (fun i => matrix i j) n) n := transpose matrix n n
    _ = _ := by
      apply agree
      intro j hj
      have eq : total (fun i => matrix i j) n =
          total (fun i => if i = q j then v j else 0) n := by
        apply agree
        intro i hi
        have rule : j = p i ↔ i = q j := by
          constructor
          · intro same
            rw [same,bij.left i hi]
          · intro same
            rw [same,bij.right j hj]
        simp only [matrix,rule]
      rw [eq,single (fun _ => v j) (q j) n,if_pos (bij.backward j hj)]

/-! ## The channel and frequency permutations -/

def shrink (x : Nat) := if x ≤ 48 then x else 96-x
def permute (a b i : Nat) := (a*i+b)%96
def freq (a k : Nat) := shrink ((a*k)%96)
def phase (i k : Nat) := (i*k)%96
def offset (x y : Nat) := shrink ((x+96-y)%96)
def arc (i j k : Nat) := offset (phase i k) (phase j k)

theorem mod_product (x y : Nat) : (x%96*y)%96 = (x*y)%96 := by
  rw [Nat.mul_mod (x%96),Nat.mod_mod,← Nat.mul_mod]

theorem affine_phase (a b i k : Nat) :
    phase (permute a b i) k = (phase i ((a*k)%96)+phase b k)%96 := by
  unfold phase permute
  rw [mod_product,Nat.add_mul,Nat.mul_comm a i,Nat.mul_assoc,
      Nat.mul_comm i (a*k%96),mod_product,Nat.mul_comm (a*k),← Nat.add_mod]

theorem translated (x y z : Nat) (hx : x < 96) (hy : y < 96) :
    offset ((x+z)%96) ((y+z)%96) = offset x y := by
  unfold offset
  have e : ((x+z)%96+96-(y+z)%96)%96 = (x+96-y)%96 := by omega
  rw [e]

theorem negative_phase (i k : Nat) (hk : k ≤ 96) :
    phase i (96-k) = (96-phase i k)%96 := by
  have eq : ((i*(96-k))%96+(i*k)%96)%96 = 0 := by
    rw [← Nat.add_mod,← Nat.mul_add,Nat.sub_add_cancel hk,Nat.mul_mod_left]
  unfold phase
  omega

theorem reflected (x y : Nat) (hx : x < 96) (hy : y < 96) :
    offset ((96-x)%96) ((96-y)%96) = offset x y := by
  unfold offset shrink
  split <;> split <;> omega

theorem half (i j k : Nat) (hk : k < 96) : arc i j (shrink k) = arc i j k := by
  unfold shrink
  split
  · rfl
  · unfold arc
    rw [negative_phase i k (by omega),negative_phase j k (by omega)]
    exact reflected _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))

theorem shifted (a b i j k : Nat) :
    arc (permute a b i) (permute a b j) k = arc i j (freq a k) := by
  unfold freq
  rw [half i j _ (Nat.mod_lt _ (by decide))]
  unfold arc
  rw [affine_phase,affine_phase]
  exact translated _ _ _ (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))

theorem clock_channels : Perm 96 (permute 13 3) (permute 37 81) := by
  constructor <;> intro i h <;> unfold permute <;> omega

theorem bit_channels : Perm 96 (permute 65 0) (permute 65 0) := by
  constructor <;> intro i h <;> unfold permute <;> omega


theorem bin_lt (a k : Nat) : freq a k < 49 := by
  unfold freq shrink
  split <;> omega

theorem folded_phase (a k : Nat) (h : k < 96) :
    freq a (shrink k) = shrink (phase a k) := by
  have neg := negative_phase a k (by omega)
  have reflect (x : Nat) (bound : x < 96) :
      shrink ((96-x)%96) = shrink x := by
    unfold shrink
    split <;> split <;> omega
  change shrink (phase a (shrink k)) = _
  by_cases lo : k ≤ 48
  · rw [show shrink k = k from if_pos lo]
  · rw [show shrink k = 96-k from if_neg lo,neg]
    exact reflect _ (Nat.mod_lt _ (by decide))

theorem combine_bins (a b i : Nat) (h : i < 49) (unit : (b*a)%96 = 1) :
    freq b (freq a i) = i := by
  change freq b (shrink ((a*i)%96)) = i
  rw [folded_phase b _ (Nat.mod_lt _ (by decide))]
  unfold phase
  rw [Nat.mul_comm b (a*i%96),mod_product,Nat.mul_comm (a*i),← Nat.mul_assoc,
      ← mod_product (b*a),unit,Nat.one_mul,Nat.mod_eq_of_lt (by omega)]
  exact if_pos (by omega)

theorem clock_bins : Perm 49 (freq 13) (freq 37) :=
  ⟨fun i _ => bin_lt _ i,fun i _ => bin_lt _ i,
   fun i h => combine_bins 13 37 i h (by decide),fun i h => combine_bins 37 13 i h (by decide)⟩

theorem bit_bins : Perm 49 (freq 65) (freq 65) :=
  ⟨fun i _ => bin_lt _ i,fun i _ => bin_lt _ i,
   fun i h => combine_bins 65 65 i h (by decide),fun i h => combine_bins 65 65 i h (by decide)⟩

/-! ## Pair expansion, power normalization and spectral entropy -/

variable {X : Type}

/-- For real x, take pair x y r = x * y * cos (2π r / 96).
The use of unsigned r has already accounted for the even cosine. -/
def power (pair : X → X → Nat → R) (x : Nat → X) (k : Nat) :=
  total (fun i => total (fun j => pair (x i) (x j) (arc i j k)) 96) 96

theorem remap (pair : X → X → Nat → R) (x y : Nat → X)
    {a b : Nat} {q : Nat → Nat} (bij : Perm 96 (permute a b) q)
    (law : ∀ i, i < 96 → y (permute a b i) = x i) (k : Nat) :
    power pair y k = power pair x (freq a k) := by
  unfold power
  rw [← reindex (fun i => total (fun j => pair (y i) (y j) (arc i j k)) 96) bij]
  apply agree
  intro i hi
  rw [← reindex (fun j => pair (y (permute a b i)) (y j) (arc (permute a b i) j k)) bij]
  apply agree
  intro j hj
  rw [law i hi,law j hj,shifted]

/-- With power p, take weight p = p + eps and
part z w = -(w / (z+eps)) * log (w / (z+eps)) / log 49.
No monotonicity or linearity of either expression is assumed. -/
def spectral (weight : R → R) (part : R → R → R) (p : Nat → R) : R :=
  let z := total (fun k => weight (p k)) 49
  total (fun k => part z (weight (p k))) 49

theorem normalized (weight : R → R) (part : R → R → R)
    (p r : Nat → R) {s t : Nat → Nat} (bij : Perm 49 s t)
    (law : ∀ k, r k = p (s k)) : spectral weight part r = spectral weight part p := by
  have normal : total (fun k => weight (r k)) 49 = total (fun k => weight (p k)) 49 := by
    simp only [law]
    exact reindex (fun k => weight (p k)) bij
  unfold spectral
  dsimp only
  rw [normal]
  simp only [law]
  exact reindex (fun k => part _ (weight (p k))) bij

def measurement (pair : X → X → Nat → R) (weight : R → R)
    (part : R → R → R) (x : Nat → X) := spectral weight part (power pair x)

theorem clock (pair : X → X → Nat → R) (weight : R → R) (part : R → R → R)
    (x y : Nat → X) (law : ∀ i, i < 96 → y ((13*i+3)%96) = x i) :
    measurement pair weight part y = measurement pair weight part x :=
  normalized weight part _ _ clock_bins (remap pair x y clock_channels law)

theorem swap_bit (pair : X → X → Nat → R) (weight : R → R) (part : R → R → R)
    (x y : Nat → X) (law : ∀ i, i < 96 → y ((65*i)%96) = x i) :
    measurement pair weight part y = measurement pair weight part x :=
  normalized weight part _ _ bit_bins (remap pair x y bit_channels law)

/-- Any number of clock shifts and either initial pulse direction
give the same normalized value as the first reference row. -/
theorem fixed (pair : X → X → Nat → R) (weight : R → R) (part : R → R → R)
    (x : Nat → Bool → Nat → X)
    (step : ∀ t b i, i < 96 → x (t+1) b ((13*i+3)%96) = x t b i)
    (flip : ∀ i, i < 96 → x 0 true ((65*i)%96) = x 0 false i)
    (t : Nat) (b : Bool) :
    measurement pair weight part (x t b) = measurement pair weight part (x 0 false) := by
  induction t with
  | zero =>
    cases b with
    | false => rfl
    | true => exact swap_bit pair weight part _ _ flip
  | succ t ih => exact (clock pair weight part _ _ (step t b)).trans ih

#print axioms reverse
#print axioms agree
#print axioms zero_total
#print axioms linear
#print axioms transpose
#print axioms single
#print axioms reindex
#print axioms mod_product
#print axioms affine_phase
#print axioms translated
#print axioms negative_phase
#print axioms reflected
#print axioms half
#print axioms shifted
#print axioms clock_channels
#print axioms bit_channels
#print axioms bin_lt
#print axioms folded_phase
#print axioms combine_bins
#print axioms clock_bins
#print axioms bit_bins
#print axioms remap
#print axioms normalized
#print axioms clock
#print axioms swap_bit
#print axioms fixed

end PowerSpectrum
