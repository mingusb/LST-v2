import Init

/-!
# Compatibility of consecutive motion readings

This certificate concerns the real-valued measurement equations for
D = 96 and epsilon = 1/100000. It covers both signs of the variance
deviation independently at each step. The input bands are explicitly
listed. scripts/motion_certificate.py recomputes their endpoints, including
the cosine and the factor D/(2πe), from the original calibration reports.

All scalar operations here are on nonnegative quantities. The arithmetic
interface lists the properties needed of a grid in such a number system.
The disjointness checks are exact natural number computations in Lean.
-/
namespace Motion

def Q : Nat := 100000000

structure Box where
  lo : Nat
  hi : Nat

def exactBox (n : Nat) : Box := ⟨n,n⟩

def plus (a b : Box) : Box := ⟨a.lo+b.lo,a.hi+b.hi⟩

def times (a b : Box) : Box :=
  ⟨a.lo*b.lo/Q, a.hi*b.hi/Q+1⟩

def rootOK (a r : Box) : Bool :=
  decide (r.lo*r.lo ≤ a.lo*Q) && decide (a.hi*Q ≤ r.hi*r.hi)

def apart (a b : Box) : Bool := decide (a.hi < b.lo) || decide (b.hi < a.lo)

variable {R : Type} [LE R] [Add R] [Mul R]

/-- g n is n/Q. Only operations on nonnegative numbers occur.
The last two comparisons use a common denominator of Q squared. -/
structure Arithmetic (R : Type) [LE R] [Add R] [Mul R] where
  g : Nat → R
  refl : ∀ x : R, x ≤ x
  trans : ∀ {x y z : R}, x ≤ y → y ≤ z → x ≤ z
  reflect : ∀ {a b}, g a ≤ g b → a ≤ b
  sum : ∀ a b, g (a+b) = g a + g b
  add : ∀ {a b c d : R}, a ≤ b → c ≤ d → a+c ≤ b+d
  mul : ∀ {a b c d : R}, a ≤ b → c ≤ d → a*c ≤ b*d
  square : ∀ {x y : R}, x*x ≤ y*y → x ≤ y
  below : ∀ {a b c}, c*Q ≤ a*b → g c ≤ g a * g b
  above : ∀ {a b c}, a*b ≤ c*Q → g a * g b ≤ g c

namespace Arithmetic

variable (k : Arithmetic R)

def In (a : Box) (x : R) := k.g a.lo ≤ x ∧ x ≤ k.g a.hi

theorem point (n : Nat) : k.In (exactBox n) (k.g n) := ⟨k.refl _,k.refl _⟩

theorem addIn {x y : R} {a b : Box} (u : k.In a x) (v : k.In b y) :
    k.In (plus a b) (x+y) := by
  simp only [In,plus,k.sum]
  exact ⟨k.add u.1 v.1,k.add u.2 v.2⟩

theorem mulIn {x y : R} {a b : Box} (u : k.In a x) (v : k.In b y) :
    k.In (times a b) (x*y) := by
  have lower : (a.lo*b.lo/Q)*Q ≤ a.lo*b.lo := Nat.div_mul_le_self _ _
  have upper : a.hi*b.hi ≤ (a.hi*b.hi/Q+1)*Q := by
    have h := Nat.mod_add_div (a.hi*b.hi) Q
    have hs := Nat.mod_lt (a.hi*b.hi) (show 0 < Q by decide)
    rw [Nat.add_mul,Nat.one_mul,Nat.mul_comm (a.hi*b.hi/Q)]
    omega
  exact ⟨k.trans (k.below lower) (k.mul u.1 v.1),k.trans (k.mul u.2 v.2) (k.above upper)⟩

theorem rootIn {x : R} {a r : Box} (u : k.In a (x*x)) (ok : rootOK a r = true) :
    k.In r x := by
  simp only [rootOK,Bool.and_eq_true,decide_eq_true_eq] at ok
  exact ⟨k.square (k.trans (k.above ok.1) u.1), k.square (k.trans u.2 (k.below ok.2))⟩

theorem disjoint {a b : Box} {x y : R} (u : k.In a x) (v : k.In b y)
    (sep : apart a b = true) : x ≠ y := by
  intro same
  subst y
  simp only [apart,Bool.or_eq_true,decide_eq_true_eq] at sep
  have left := k.reflect (k.trans v.1 u.2)
  have right := k.reflect (k.trans u.1 v.2)
  omega

end Arithmetic

structure Bands where
  energy : Box
  jerk : Box
  turn : Box
  critical : Box
  small : Box
  large : Box

structure Enclosure where
  base : Box
  product : Box

inductive Fit where
  | s101 | s202 | s303

/-- Retention reports at 0.0001 pilot scales, ten times the experiment's
strict tolerance. Turn is the cosine, small and large are the ratios
of the epsilon-stabilized variance to its critical value. -/
def bounds : Fit → Bands
  | .s101 => ⟨⟨1379749,1380086⟩,⟨50822386,50829795⟩,⟨87338244,87341548⟩,⟨562078382,562078383⟩,⟨43986091,43989148⟩,⟨156010852,156013909⟩⟩
  | .s202 => ⟨⟨1168884,1169221⟩,⟨64896962,64904371⟩,⟨84234668,84238325⟩,⟨562078382,562078383⟩,⟨40829102,40832159⟩,⟨159167841,159170898⟩⟩
  | .s303 => ⟨⟨1077807,1078144⟩,⟨60472432,60479840⟩,⟨84841147,84844739⟩,⟨562078382,562078383⟩,⟨40349672,40352729⟩,⟨159647271,159650328⟩⟩

def roots : Fit → Bool → Bool → Enclosure
  | .s101, false, false => ⟨⟨255921704,255961852⟩,⟨654958186,655163694⟩⟩
  | .s101, false, true => ⟨⟨481977315,482040896⟩,⟨1233483352,1233839595⟩⟩
  | .s101, true, false => ⟨⟨255921704,255961852⟩,⟨1233483352,1233839595⟩⟩
  | .s101, true, true => ⟨⟨481977315,482040896⟩,⟨2323020325,2323633255⟩⟩
  | .s202, false, false => ⟨⟨226944729,226985941⟩,⟨515038103,515225175⟩⟩
  | .s202, false, true => ⟨⟨448087196,448156090⟩,⟨1016909036,1017250077⟩⟩
  | .s202, true, false => ⟨⟨226944729,226985941⟩,⟨1016909036,1017250077⟩⟩
  | .s202, true, true => ⟨⟨448087196,448156090⟩,⟨2007820353,2008437808⟩⟩
  | .s303, false, false => ⟨⟨216640688,216682763⟩,⟨469330877,469513198⟩⟩
  | .s303, false, true => ⟨⟨430923742,430995234⟩,⟨933554915,933891134⟩⟩
  | .s303, true, false => ⟨⟨216640688,216682763⟩,⟨933554915,933891134⟩⟩
  | .s303, true, true => ⟨⟨430923742,430995234⟩,⟨1856951717,1857567913⟩⟩

def eps := exactBox 1000
def floorJ := exactBox 100000
def twiceWidth := exactBox (192*Q)
def two := exactBox (2*Q)
def ratio (b : Bands) (high : Bool) := if high then b.large else b.small

def speed (b : Bands) (high : Bool) :=
  times b.energy (plus (times twiceWidth (times b.critical (ratio b high))) eps)

def squareBox (a : Box) := times a a

/-- For squared step lengths u,v the required identity is
    [J(√(v+ε)+0.001)]² + 2 cos(πT) √(uv+ε²) = u+v+ε.
No interval division or reverse trigonometric approximation is needed. -/
def check (fit : Fit) (before now : Bool) : Bool :=
  let b := bounds fit
  let r := roots fit before now
  let u := speed b before
  let v := speed b now
  let z := times b.jerk (plus r.base floorJ)
  rootOK (plus v eps) r.base &&
  rootOK (plus (times u v) (squareBox eps)) r.product &&
  apart (plus (squareBox z) (times (times two b.turn) r.product)) (plus (plus u v) eps)

theorem twelve_cases (fit : Fit) (before now : Bool) : check fit before now = true := by
  cases fit <;> cases before <;> cases now <;> decide

variable (k : Arithmetic R)

/-- Energy E, variance ratio A and critical variance V imply this
squared step. Ratios can choose different branches at the two times. -/
def step2 (E V A : R) := E * (k.g (192*Q) * (V*A) + k.g 1000)

theorem speedIn {b : Bands} {high : Bool} {E V A : R}
    (energy : k.In b.energy E) (critical : k.In b.critical V)
    (variance : k.In (ratio b high) A) :
    k.In (speed b high) (step2 k E V A) :=
  k.mulIn energy (k.addIn (k.mulIn (k.point _) (k.mulIn critical variance)) (k.point _))

theorem incompatible (fit : Fit) (before now : Bool)
    (u v jerk cosine base product : R)
    (prev : k.In (speed (bounds fit) before) u)
    (curr : k.In (speed (bounds fit) now) v)
    (j : k.In (bounds fit).jerk jerk) (c : k.In (bounds fit).turn cosine)
    (norm : base*base = v+k.g 1000)
    (dot : product*product = u*v+k.g 1000*k.g 1000) :
    (jerk*(base+k.g 100000))*(jerk*(base+k.g 100000)) +
      (k.g (2*Q)*cosine)*product ≠ u+v+k.g 1000 := by
  have valid := twelve_cases fit before now
  simp only [check,Bool.and_eq_true] at valid
  have p := k.addIn curr (k.point 1000)
  have d := k.addIn (k.mulIn prev curr) (k.mulIn (k.point 1000) (k.point 1000))
  rw [←norm] at p
  rw [←dot] at d
  have r := k.rootIn p valid.1.1
  have s := k.rootIn d valid.1.2
  have z := k.mulIn j (k.addIn r (k.point 100000))
  exact k.disjoint (k.addIn (k.mulIn z z) (k.mulIn (k.mulIn (k.point (2*Q)) c) s))
                    (k.addIn (k.addIn prev curr) (k.point 1000)) valid.2

/-- No pair of steps can simultaneously meet these bands. The inputs
are just the two energies and variance ratios, the current jerk and
cosine of turning, and nonnegative roots in the metric equations. -/
theorem two_windows (fit : Fit) (before now : Bool)
    (E₀ E₁ V A₀ A₁ J C p q : R)
    (v : k.In (bounds fit).critical V)
    (oldE : k.In (bounds fit).energy E₀) (newE : k.In (bounds fit).energy E₁)
    (oldA : k.In (ratio (bounds fit) before) A₀) (newA : k.In (ratio (bounds fit) now) A₁)
    (j : k.In (bounds fit).jerk J) (c : k.In (bounds fit).turn C)
    (norm : p*p = step2 k E₁ V A₁ + k.g 1000)
    (dot : q*q = step2 k E₀ V A₀ * step2 k E₁ V A₁ + k.g 1000*k.g 1000)
    (geometry : (J*(p+k.g 100000))*(J*(p+k.g 100000)) + (k.g (2*Q)*C)*q =
                 step2 k E₀ V A₀ + step2 k E₁ V A₁ + k.g 1000) : False :=
  incompatible k fit before now _ _ J C p q
    (speedIn k oldE v oldA) (speedIn k newE v newA) j c norm dot geometry
/-! ## A constructive alternative

A witness for feasibility should continue indefinitely as new inputs arrive.
For centred vectors x,y of squared length n with dot product k, propose
z = a x + b y + w with w orthogonal to x and y. The three scalar equations
below specify the required coefficients and the squared length r of w.
The input may select a different admissible w at every step.
-/
namespace Continuation

variable {V K X : Type} [Add K] [Mul K] [OfNat K 0] [Add V]

structure Geometry (V K : Type) [Add V] [Add K] [Mul K] [OfNat K 0] where
  dot : V → V → K
  scale : K → V → V
  symm : ∀ x y, dot x y = dot y x
  plus : ∀ x y z, dot x (y+z) = dot x y + dot x z
  linear : ∀ x b y, dot x (scale b y) = b * dot x y
  zero : ∀ x : K, x+0 = x
  leftZero : ∀ x : K, 0+x = x
  clear : ∀ x : K, x*0 = 0

structure Coefficients (K : Type) [Add K] [Mul K] where
  n : K
  k : K
  far : K
  a : K
  b : K
  r : K
  nearEq : a*k + b*n = k
  farEq : a*n + b*k = far
  lenEq : a*far + b*k + r = n

variable (g : Geometry V K) (c : Coefficients K)

def Pair (x y : V) := g.dot x x = c.n ∧ g.dot y y = c.n ∧ g.dot x y = c.k

def Free (x y w : V) := g.dot x w = 0 ∧ g.dot y w = 0 ∧ g.dot w w = c.r

def propose (x y w : V) := g.scale c.a x + g.scale c.b y + w

theorem extend (x y w : V) (inRegion : Pair g c x y) (free : Free g c x y w) :
    Pair g c y (propose g c x y w) ∧ g.dot x (propose g c x y w) = c.far := by
  obtain ⟨nx,ny,xy⟩ := inRegion
  obtain ⟨ox,oy,nw⟩ := free
  have linear : ∀ v, g.dot v (propose g c x y w) =
      c.a*g.dot v x + c.b*g.dot v y + g.dot v w := by
    intro v
    rw [propose,g.plus,g.plus,g.linear,g.linear]
  have xz : g.dot x (propose g c x y w) = c.far := by
    rw [linear,nx,xy,ox,g.zero,c.farEq]
  have yz : g.dot y (propose g c x y w) = c.k := by
    rw [linear,g.symm y x,xy,ny,oy,g.zero,c.nearEq]
  have wz : g.dot w (propose g c x y w) = c.r := by
    rw [linear,g.symm w x,g.symm w y,ox,oy,nw,g.clear,g.clear,g.zero,g.leftZero]
  refine ⟨⟨ny,?_,yz⟩,xz⟩
  rw [linear,g.symm _ x,g.symm _ y,g.symm _ w,xz,yz,wz,c.lenEq]

/-- Each input selects an allowed innovation from the last two states.
All vectors can be taken in the zero-channel-mean subspace. -/
def action (pick : V → V → X → V) (x y : V) (u : X) :=
  propose g c x y (pick x y u)

def Path (pick : V → V → X → V) (x y : V) : List X → Prop
  | [] => Pair g c x y
  | u :: us =>
    let z := action g c pick x y u
    Pair g c x y ∧ g.dot x z = c.far ∧ Path pick y z us

theorem any_stream (pick : V → V → X → V)
    (valid : ∀ x y, Pair g c x y → ∀ u, Free g c x y (pick x y u))
    (x y : V) (start : Pair g c x y) (us : List X) : Path g c pick x y us := by
  induction us generalizing x y with
  | nil => exact start
  | cons u us ih =>
    have step := extend g c x y _ start (valid x y start u)
    exact ⟨start,step.2,ih _ _ step.1⟩

/-- When the two innovations differ, the next states differ despite
identical prescribed inner products. -/
theorem distinct (cancel : ∀ a b d : V, a+b = a+d → b=d)
    (x y u v : V) (different : u ≠ v) :
    propose g c x y u ≠ propose g c x y v := by
  intro same
  exact different (cancel _ _ _ same)

end Continuation

#print axioms Arithmetic.point
#print axioms Arithmetic.addIn
#print axioms Arithmetic.mulIn
#print axioms Arithmetic.rootIn
#print axioms Arithmetic.disjoint
#print axioms twelve_cases
#print axioms speedIn
#print axioms incompatible
#print axioms two_windows
#print axioms Continuation.extend
#print axioms Continuation.any_stream
#print axioms Continuation.distinct

end Motion
