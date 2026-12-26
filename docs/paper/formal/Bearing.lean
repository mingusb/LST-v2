import Init

/-!
# Information in the controlled memory test

Two targets are antipodal. Rotate the circle so that their coordinates are
−w and w, where w is a quarter turn. All angles are in integer units.
On the archived grid one unit is 0.001 degrees. A tie is not a success.

The last section treats each pair, seed and delay as one test. A classifier
that receives the same diagnostic record for both readouts must make at
least one mistake at every test where their verdicts differ.
-/
namespace Bearing

def magnitude (x : Int) := if 0 ≤ x then x else -x

def onCircle (w x : Int) := -2*w ≤ x ∧ x ≤ 2*w

/-- Shorter distance on a circle of circumference 4w. -/
def arc (w x y : Int) :=
  let d := magnitude (x-y)
  if d ≤ 2*w then d else 4*w-d

def right (w q : Int) := arc w q w < arc w q (-w)

theorem closer (w q : Int) (positive : 0 < w) (valid : onCircle w q) :
    right w q ↔ 0 < q ∧ q < 2*w := by
  simp only [onCircle] at valid
  simp only [right,arc,magnitude]
  split <;> split <;> split <;> split <;> omega

/-- Orientation has already been reflected for the negative label.
Quantify over every perturbation on the circle, including wraparound. -/
def Robust (w q r : Int) :=
  ∀ z, onCircle w z → arc w z q ≤ r → right w z

theorem margin (w q r : Int) (positive : 0 < w) (valid : onCircle w q) (noise : 0 ≤ r) :
    Robust w q r ↔ r < q ∧ q+r < 2*w := by
  have bound := valid
  unfold onCircle at bound
  constructor
  · intro h
    have ok : 0 < q ∧ q < 2*w := by
      apply (closer w q positive valid).mp
      apply h _ valid
      simp [arc,magnitude]
      omega
    have a : ¬ right w 0 := by
      rw [closer w 0 positive (by unfold onCircle; omega)]
      omega
    have b : ¬ right w (2*w) := by
      rw [closer w _ positive (by unfold onCircle; omega)]
      omega
    have lo : ¬ arc w 0 q ≤ r := fun d => a (h _ (by unfold onCircle; omega) d)
    have hi : ¬ arc w (2*w) q ≤ r := fun d => b (h _ (by unfold onCircle; omega) d)
    simp only [arc,magnitude] at lo hi
    split at lo <;> split at lo <;> split at hi <;> split at hi <;> omega
  · intro h z vz d
    rw [closer w z positive vz]
    unfold onCircle at vz
    simp only [arc,magnitude] at d
    split at d <;> split at d <;> omega

theorem by_error (w q r : Int) (positive : 0 < w) (valid : onCircle w q) (noise : 0 ≤ r) :
    Robust w q r ↔ arc w q w + r < w := by
  rw [margin w q r positive valid noise]
  unfold onCircle at valid
  simp only [arc,magnitude]
  split <;> split <;> omega

theorem mirror (w x y : Int) : arc w (-x) (-y) = arc w x y := by
  simp only [arc,magnitude]
  split <;> split <;> split <;> split <;> omega

/-- The two answers remain on their own sides for any independent
angular perturbations up to r. Equality is a tie at the boundary. -/
def Both (w a b r : Int) := Robust w (-a) r ∧ Robust w b r

theorem paired (w a b r : Int) (positive : 0 < w)
    (va : onCircle w a) (vb : onCircle w b) (noise : 0 ≤ r) :
    Both w a b r ↔ arc w a (-w)+r < w ∧ arc w b w+r < w := by
  have rev : onCircle w (-a) := by unfold onCircle at *; omega
  have h := mirror w a (-w)
  rw [Int.neg_neg] at h
  rw [Both,by_error w _ r positive rev noise,h,by_error w _ r positive vb noise]

/-- Any successful pair has more than twice the allowed error between
its predictions, so no readout of a common state can pass this test. -/
theorem separates (w a b r : Int) (positive : 0 < w)
    (va : onCircle w a) (vb : onCircle w b) (noise : 0 ≤ r) (h : Both w a b r) :
    2*r < arc w a b := by
  have rev : onCircle w (-a) := by unfold onCircle at *; omega
  have u := (margin w _ r positive rev noise).mp h.1
  have v := (margin w _ r positive vb noise).mp h.2
  simp only [arc,magnitude]
  split <;> split <;> omega

theorem distinct_states {S : Type} (head : S → Int) (s t : S) (w r : Int)
    (positive : 0 < w) (va : onCircle w (head s)) (vb : onCircle w (head t))
    (noise : 0 ≤ r) (h : Both w (head s) (head t) r) : s ≠ t := by
  intro same
  have sep := separates _ _ _ _ positive va vb noise h
  rw [same] at sep
  simp [arc,magnitude] at sep
  omega

namespace Audit

variable {T : Type}

/-- One complete shared record, two independent decisions about success.
The key may also contain the input history, pair number, seed and time. -/
structure Case (T : Type) where
  key : T
  early : Bool
  fitted : Bool

def wrong (a b : Bool) : Nat := if a = b then 0 else 1

def disagree : List (Case T) → Nat
  | [] => 0
  | h :: t => wrong h.early h.fitted + disagree t

def errors (forecast : T → Bool) : List (Case T) → Nat
  | [] => 0
  | h :: t => wrong (forecast h.key) h.early + wrong (forecast h.key) h.fitted + errors forecast t

theorem either_way (a b guess : Bool) :
    wrong a b ≤ wrong guess a + wrong guess b := by
  cases a <;> cases b <;> cases guess <;> decide

theorem lower_bound (forecast : T → Bool) (cases : List (Case T)) :
    disagree cases ≤ errors forecast cases := by
  induction cases with
  | nil => exact Nat.le_refl _
  | cons h t ih => exact Nat.add_le_add (either_way _ _ _) ih

theorem achieved_if (forecast : T → Bool) (cases : List (Case T))
    (consistent : ∀ h, h ∈ cases → forecast h.key = h.early) :
    errors forecast cases = disagree cases := by
  induction cases with
  | nil => rfl
  | cons h t ih =>
    rw [errors,disagree,consistent h (by simp),ih (fun g mem => consistent g (by simp [mem]))]
    simp [wrong]

def code (c : Case T) :=
  (if c.early then 1 else 0) + (if c.fitted then 2 else 0 : Nat)

def mismatch : List Nat → Nat
  | [] => 0
  | h :: t => (if h = 1 ∨ h = 2 then 1 else 0) + mismatch t

theorem mismatch_codes (cases : List (Case T)) :
    mismatch (cases.map code) = disagree cases := by
  induction cases with
  | nil => rfl
  | cons h t ih =>
    cases h with
    | mk k a b =>
      cases a <;> cases b <;> simp [code,mismatch,disagree,wrong,ih]

/-- Post-burn success contributes one, history readout success two.
Rows alternate offsets −1 and +9 for seeds 101, 202 and 303.
scripts/readout_margin.py verifies every code from the archived angles. -/
def observed : List Nat :=
  [3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,1,3,3,0,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3] ++
  [3,3,2,3,3,3,3,3,3,3,3,3,2,3,3,3,3,3,3,3,3,3,3,3,3,0,3,3,3,3,3,3,3,3,3,3,3,3,3,3,2,3,3,3,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3] ++
  [3,3,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3] ++
  [3,3,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3] ++
  [3,2,0,3,3,3,3,2,3,2,3,2,0,3,2,3,3,2,3,3,3,2,3,3,3,2,3,3,3,3,3,2,2,3,3,3,3,3,3,2,3,3,3,3,3,3,3,3,3,2,3,3,3,3,2,3,3,3,3,3,2,2,2,3] ++
  [0,0,2,2,1,2,3,0,3,0,3,0,3,3,3,3,3,0,2,3,2,2,2,3,3,2,3,3,2,3,2,2,3,3,3,3,0,2,3,0,3,3,3,3,0,2,3,3,2,0,3,3,2,3,2,3,3,3,2,3,2,1,2,2]

def cell (i : Nat) : List Nat → Nat
  | [] => 0
  | h :: t => (if h = i then 1 else 0) + cell i t

theorem cell_append (i : Nat) (xs ys : List Nat) :
    cell i (xs ++ ys) = cell i xs + cell i ys := by
  induction xs with
  | nil => simp [cell]
  | cons a xs ih =>
    change (if a = i then 1 else 0) + cell i (xs ++ ys) =
      ((if a = i then 1 else 0) + cell i xs) + cell i ys
    rw [ih,Nat.add_assoc]

theorem off_diagonal (xs : List Nat) : mismatch xs = cell 1 xs + cell 2 xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [mismatch,cell,ih]
    split <;> split <;> split <;> omega

theorem table : cell 0 observed = 14 ∧ cell 1 observed = 3 ∧
    cell 2 observed = 42 ∧ cell 3 observed = 325 := by
  simp only [observed,cell_append]
  exact ⟨by decide,by decide,by decide,by decide⟩

theorem count : mismatch observed = 45 := by
  rw [off_diagonal,table.2.1,table.2.2.1]

/-- 45 mistakes among 768 readout-specific verdicts are unavoidable
for any deterministic rule that sees only the common record. -/
theorem measured (forecast : T → Bool) (cases : List (Case T))
    (archived : cases.map code = observed) : 45 ≤ errors forecast cases := by
  rw [← count, ← archived, mismatch_codes]
  exact lower_bound forecast cases

/-- Pair 21, seed 303, offset +9. Signed millidegrees after alignment. -/
def earlyExample : Int × Int := (120751, 50120)
def fittedExample : Int × Int := (-64310, 82566)

theorem early_fails : ¬ Both 90000 earlyExample.1 earlyExample.2 0 := by
  rw [paired _ _ _ _ (by decide) (by unfold onCircle; decide)
      (by unfold onCircle; decide) (by decide)]
  decide

theorem fitted_threshold (r : Int) (hr : 0 ≤ r) :
    Both 90000 fittedExample.1 fittedExample.2 r ↔ r < 64310 := by
  rw [paired _ _ _ _ (by decide) (by unfold onCircle; decide)
      (by unfold onCircle; decide) hr]
  have a : arc 90000 fittedExample.1 (-90000) = 25690 := by decide
  have b : arc 90000 fittedExample.2 90000 = 7434 := by decide
  rw [a,b]
  omega

end Audit

#print axioms closer
#print axioms margin
#print axioms by_error
#print axioms mirror
#print axioms paired
#print axioms separates
#print axioms distinct_states
#print axioms Audit.either_way
#print axioms Audit.lower_bound
#print axioms Audit.achieved_if
#print axioms Audit.mismatch_codes
#print axioms Audit.cell_append
#print axioms Audit.off_diagonal
#print axioms Audit.table
#print axioms Audit.count
#print axioms Audit.measured
#print axioms Audit.early_fails
#print axioms Audit.fitted_threshold

end Bearing
