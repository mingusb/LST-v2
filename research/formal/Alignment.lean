import Init

/-!
# Which sign of the lagged alignment is possible?

Row 36 is an ordinary cosine with the current hidden state. Row 41
uses the absolute value of the cosine with the previous hidden state.
When the hidden step is short enough, the negative branch cannot meet
both targets. The result holds in any real inner product space. Units
for the interval certificate are 1/10000. See drive_certificate.py
for the independent computation of the input bands from the archive.
-/
namespace Alignment

variable {R V : Type} [LE R] [Add R] [Mul R] [Sub V]

/-- Elementary order, norm and inner-product identities.
Here g n = n/10000. The only square inequality assumed is
2ab ≤ a²+b², equivalently the nonnegativity of (a-b)². -/
structure Geometry (R V : Type) [LE R] [Add R] [Mul R] [Sub V] where
  g : Nat → R
  dot : V → V → R
  scale : R → V → V
  refl : ∀ a : R, a ≤ a
  trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  add : ∀ {a b c d : R}, a ≤ b → c ≤ d → a+c ≤ b+d
  mul : ∀ {a b c : R}, g 0 ≤ a → b ≤ c → a*b ≤ a*c
  cancel : ∀ {a b c : R}, a+c ≤ b+c → a ≤ b
  comm : ∀ a b : R, a+b = b+a
  assoc : ∀ a b c : R, (a+b)+c = a+(b+c)
  zero : ∀ x : R, g 0 + x = x
  twice : ∀ {x y : R}, x+x ≤ y+y → x ≤ y
  grid : ∀ i j, g (i+j) = g i + g j
  square : ∀ i, g (100*i) * g (100*i) = g (i*i)
  reflect : ∀ {i j}, g i ≤ g j → i ≤ j
  young : ∀ a b : R, a*b + a*b ≤ a*a + b*b
  nonneg : ∀ v : V, g 0 ≤ dot v v
  expand : ∀ v w : V, dot (v-w) (v-w) + (dot v w + dot v w) = dot v v + dot w w
  difference : ∀ u v w : V, dot (u-v) w + dot v w = dot u w
  scaled : ∀ u v : V, ∀ a, dot u (scale a v) = a * dot u v
  unit : ∀ v : V, dot v v = g 10000 → ∀ a, dot (scale a v) (scale a v) = a*a

namespace Geometry

variable (G : Geometry R V)

def UnitVec (v : V) := G.dot v v = G.g 10000
def Step (u v : V) (ratio : R) :=
  G.dot (u-G.scale ratio v) (u-G.scale ratio v)

/-- Twice any inner product is at most the sum of squared norms. -/
theorem cauchy (u v : V) :
    G.dot u v + G.dot u v ≤ G.dot u u + G.dot v v := by
  rw [← G.expand]
  have p := G.add (G.nonneg (u-v)) (G.refl (G.dot u v + G.dot u v))
  rw [G.zero] at p
  exact p

theorem exchange (a b c : R) : (a+b)+c = (a+c)+b := by
  rw [G.assoc,G.comm b c,← G.assoc]

/-- The target inequalities imply a bound on the alignment of the
successive hidden directions. k is a hundredth of the full scale. -/
theorem turn_bound (u v w : V) (hu : G.UnitVec u) (hv : G.UnitVec v)
    (hw : G.UnitVec w) (c d k : Nat)
    (level : c+d+100*k=15000)
    (curr : G.g c ≤ G.dot u w)
    (neg : G.dot v w + G.g d ≤ G.g 0) :
    G.dot u v ≤ G.g (100*k) := by
  unfold UnitVec at hu hv hw
  have s : G.g (c+d) ≤ G.dot (u-v) w := by
    rw [G.grid]
    have first := G.add curr (G.refl (G.g d))
    rw [← G.difference u v w,G.assoc] at first
    have second := G.add (G.refl (G.dot (u-v) w)) neg
    rw [G.comm (G.dot (u-v) w) (G.g 0),G.zero] at second
    exact G.trans first second
  have twiceD := G.trans (G.add s s) (G.cauchy (u-v) w)
  have all := G.add twiceD (G.refl (G.dot u v + G.dot u v))
  rw [G.exchange (G.dot (u-v) (u-v)),G.expand,hu,hv,hw] at all
  have bound : G.dot u v + G.dot u v + (G.g (c+d)+G.g (c+d)) ≤
       G.g (100*k)+G.g (100*k) + (G.g (c+d)+G.g (c+d)) := by
    rw [G.comm (G.dot u v + G.dot u v)]
    have numbers : G.g (100*k)+G.g (100*k) + (G.g (c+d)+G.g (c+d)) =
          G.g 10000 + G.g 10000 + G.g 10000 := by
      rw [← G.grid,← G.grid,← G.grid,← G.grid,← G.grid]
      congr 1
      omega
    rw [numbers]
    exact all
  exact G.twice (G.cancel bound)

/-- If the lagged projection has the wrong sign, the normalised step
must be at least 1-(k/100)². Square roots and cosines are unnecessary. -/
theorem step_bound (u v : V) (hu : G.UnitVec u) (hv : G.UnitVec v)
    (ratio : R) (rpos : G.g 0 ≤ ratio) (k : Nat)
    (angle : G.dot u v ≤ G.g (100*k)) :
    G.g 10000 ≤ G.Step u v ratio + G.g (k*k) := by
  have h := G.mul rpos angle
  have twiceP := G.trans (G.add h h) (G.young ratio (G.g (100*k)))
  rw [G.square] at twiceP
  have bound := G.add (G.refl (G.Step u v ratio)) twiceP
  unfold Step at bound
  rw [← G.scaled u v ratio,G.expand,hu,G.unit v hv,G.comm (ratio*ratio),
      ← G.assoc] at bound
  exact G.cancel bound

/-- Simultaneous target matching excludes the negative branch. -/
theorem positive_only (u v w : V) (hu : G.UnitVec u) (hv : G.UnitVec v)
    (hw : G.UnitVec w) (ratio : R) (rpos : G.g 0 ≤ ratio) (c d k step : Nat)
    (level : c+d+100*k=15000) (short : step+k*k < 10000)
    (curr : G.g c ≤ G.dot u w) (small : G.Step u v ratio ≤ G.g step) :
    ¬(G.dot v w + G.g d ≤ G.g 0) := by
  intro neg
  have angle := G.turn_bound u v w hu hv hw c d k level curr neg
  have need := G.step_bound u v hu hv ratio rpos k angle
  have contradiction := G.trans need (G.add small (G.refl (G.g (k*k))))
  rw [← G.grid] at contradiction
  exact Nat.not_le_of_lt short (G.reflect contradiction)

end Geometry

/-- Conservative bands for all six mixed cohorts, per fit.
The lower targets are rounded down after the stated tolerance.
The step bound is rounded up with the regularizers included. -/
def data : Fin 3 → Nat × Nat × Nat × Nat
  | 0 => (5250,5250,45,1300)
  | 1 => (5400,5400,42,7200)
  | _ => (5600,5700,37,8300)

theorem bands (i : Fin 3) :
    let (c,d,k,z) := data i
    c+d+100*k=15000 ∧ z+k*k < 10000 := by
  have cases : i=0 ∨ i=1 ∨ i=2 := by omega
  rcases cases with rfl|rfl|rfl <;> decide

theorem recorded (G : Geometry R V) (u v w : V) (hu : G.UnitVec u) (hv : G.UnitVec v)
    (hw : G.UnitVec w) (ratio : R) (rpos : G.g 0 ≤ ratio) (i : Fin 3) :
    let (c,d,_,z) := data i
    G.g c ≤ G.dot u w → G.Step u v ratio ≤ G.g z → ¬(G.dot v w + G.g d ≤ G.g 0) := by
  have outside := bands i
  generalize data i = value at *
  obtain ⟨c,d,k,z⟩ := value
  exact G.positive_only u v w hu hv hw ratio rpos c d k z outside.1 outside.2

#print axioms Geometry.cauchy
#print axioms Geometry.exchange
#print axioms Geometry.turn_bound
#print axioms Geometry.step_bound
#print axioms Geometry.positive_only
#print axioms bands
#print axioms recorded

end Alignment
