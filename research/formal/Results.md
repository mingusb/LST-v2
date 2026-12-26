# What the Liquid State Transformer proofs establish

[Proof files and verification](README.md) · [Research preprint](../docs/probe.md)

## Which parts of the past can change the answer?

The streaming model in [LiquidState.lean](LiquidState.lean) has two temporal layers. Each stores keys and values for four positions. Before a new query, the layer retains the three most recent entries and adds the current one. `caches` proves that these incremental updates give exactly the windows obtained by indexing the stream. `returned_output` identifies the previous upper-layer output at the next gate. `disabled_slot` shows what happens when the return path is disabled.

The proof takes the encoder, layer maps, channel weights and prediction function as arguments. It represents the computation in [model.py](../src/lrt/model.py), [attention.py](../src/lrt/attention.py) and [recirculation.py](../src/lrt/recirculation.py) at the level of the recurrence. It does not verify individual GPU kernels or floating-point arithmetic. An external drive must be included in the input. If that drive has its own memory, its state must be included in the system as well.

Without the return, the second layer at time $t$ sees first-layer outputs at times $t-3$ through $t$. The earliest of these can depend on an observation at $t-6$. Thus the last **seven observations** suffice. The proof covers the beginning of the sequence, too. A constructed layer that retrieves its fourth entry shows why six observations need not suffice. A different layer with the tap enabled can retain the first signal for an arbitrary number of steps. These examples establish what the memory interfaces permit. The trained weights determine how much memory is actually used.

For two trials with identical recent observations, the short-window model gives one answer. If the directions to predict are antipodal, the two shorter angular errors add to a half-turn. `Angles.no_return_error` therefore gives a mean of 90 degrees. This argument explains the matched pairs in the preprint without an assumption about the distribution of predictions.

## How can the same examples produce different inferences?

[Maass, Natschläger and Markram (2002), sections 8 and 9](https://igi-web.tugraz.at/PDF/130.pdf#page=17) describe extrageneralization in terms of the bias of a circuit. Several different liquid states can yield one readout response. Which states are equivalent depends on the task.

Let $u$ denote an input history and its observation time. A liquid produces a state $s(u)$. For task $j$, the readout has access to a feature $z_j(s(u))$. The head maps that feature into an answer. A training example fixes the answer for any history with that feature, provided their target answers agree. The feature can differ for every head. Complete liquid states need never repeat.

[Readouts.lean](Readouts.lean) proves both directions for unrestricted heads on **fixed** features. If a fit exists and there are at least two possible answers, every fitting head gets a given history right exactly when a training example has that feature and that answer. Otherwise an unconstrained head can change its answer there without changing any training answer. This is `forced_iff`. A more restrictive hypothesis class can determine answers beyond these classes. For linear readouts, `Linear.new_value` proves transfer to a new state and target given a common linear combination of observed state–target pairs.

A small example uses six binary features. The only observed vectors are all zeros and all ones. A head limited to its own bit must answer correctly on all 64 combinations. An unrestricted head seeing all six coordinates can fit the two training examples and fail on a mixture. All inputs can come from one population. The example isolates the effect of the architectural constraint.

### What the historical demonstration contributes

[Figure 8 and its caption](https://igi-web.tugraz.at/PDF/130.pdf#page=20) report six readouts on a common liquid driven by four spike trains. The tasks involve a 30 ms rate, 200 ms activity, a pattern, a switch in the distribution of rates, and two 75 ms coincidence signals. The authors used 150 training examples. They deliberately varied the firing-rate parameters and event order for their test.

`Figure8.novel_protocol` checks the stated test parameters against the training intervals and compares the event order. `Figure8.six_tasks` uses one-millisecond bins and proves a sufficient condition for all six responses across the two-second example. Detector tolerances, the spike coincidence operator and units are explicit parameters. No sampling distribution appears in the transfer theorem. The plotted accuracy is an experimental result. Neither the fitted readouts nor the information needed to verify the sufficient condition on that experiment are supplied by the plotted curves.

## Which capacity does the state matrix measure?

For input histories $u_i$, put the corresponding circuit states in the columns of $X$. A linear classifier assigns class one whenever $w^T X_i$ is nonnegative. The VC dimension is the largest number of histories for which **every** binary labelling can be realised.

[Legenstein and Maass (2007), theorem 5.1](https://igi-web.tugraz.at/people/maass/PDF/166.pdf#page=6) bound this dimension between the rank $r$ and $r+1$. For their homogeneous decision rule, [StateRank.lean](StateRank.lean) proves equality. The key equivalence holds on every selected set of columns. Having a left inverse is equivalent to being able to attach arbitrary real scores, which is equivalent to realising every binary labelling.

To see the less obvious implication, select a column. Choose score functions $f$ and $g$ with the same desired labels on all remaining columns and opposite labels at the selected column. If their scores there are $a<0$ and $b≥0$, the score $bf-ag$ vanishes on that column. On every other column it preserves the requested label, including when $b=0$. The remaining columns can therefore still be labelled arbitrarily by functions that vanish at the selected one. Induction permits fitting arbitrary scores there. Rescaling a negative witness gives any required score at the selected column. A final correction in the vanishing subspace fits all the others.

The formal proof uses elementary ordered-field identities as explicit scalar assumptions. It defines rank by a maximal column submatrix with a left inverse. If a bias is allowed, one must append a constant coordinate before computing the rank. This is an exact capacity result. The authors' use of rank on distinct and noisy inputs to predict performance is an empirical application. Rank alone does not determine a trained classifier's test error.

## Does criticality imply extrageneralization?

[Legenstein and Maass, section 3](https://igi-web.tugraz.at/people/maass/PDF/166.pdf#page=4) compare nearby states receiving the same subsequent inputs. They locate the transition by the growth rate of their separation. [Bertschinger, Natschläger and Legenstein (2004), section 2](https://papers.neurips.cc/paper_files/paper/2004/file/f8da71e562ff44a2bc7edf3578c593da-Paper.pdf#page=3) use the slope of the mean distance map at zero for a model of recurrent threshold units. These are criteria on dynamics. Which perturbations matter depends on the task.

### A calculation with the same task in every case

Start with two bits $(x,z)$. The task is to recall $x$. Training includes $(0,0)$ and $(1,1)$. The other two combinations are unseen. After the input pulse the drive is identical in all trials. At each step project onto one coordinate and multiply by $g/2$ for a positive integer $g$. In either variant the largest gain after $n>0$ steps is exactly $(g/2)^n$. The leading exponential growth rate is therefore $\log(g/2)$. Lean checks the powers, upper bound and attaining pair by keeping the common denominator $2^n$ explicit.

| Retained coordinate | Gain per step | Answer on unseen pairs | Signal with increasing delay |
|---|---:|---|---|
| Context $z$ | 1 | Every fitting head fails | Only the irrelevant bit persists |
| Signal $x$ | 1/2 | Every fitting head succeeds in exact arithmetic | Tends to zero |
| Signal $x$ | 1 | Every fitting head succeeds | Constant |
| Signal $x$ | 2 | Every fitting head succeeds | Grows without bound |

For this example the ability to infer the answer on unseen combinations is made precise as agreement of **all** fitting heads, with at least one fit. There is even a single threshold classifier for all positive delays. `critical_not_sufficient` and `critical_not_necessary` disprove the unconditional identification in this model.

The positive statement `robust_transfer_iff` specifies what criticality adds. For some constant $K$ independent of time, the separation caused by changing only the task bit must lie between $1/K$ and $K$ at every positive delay. This holds **exactly when** the task transfers and the gain is critical in this family. The proof establishes both implications. This condition is stronger than exact classification. A fixed noise floor can eventually hide a shrinking signal.

The family is a linear memory example. Its unit gain corresponds to a zero leading exponential rate. It does not model the nonlinear generation of chaos or reproduce a spiking-circuit simulation. Time-dependent products can even have subexponential growth with a zero limiting exponent. The two-sided bound above uses the specific projection dynamics.

### Which derivative matters in the LST?

The controlled LST has a fixed partial derivative for the direct return when cached retrieval and control corrections are held constant. `LiquidState.Sensitivity.fixed_partial` proves the corresponding finite-difference identity. A two-step calculation shows a second route. Write $h$ for the upper output and $c$ for cached state. If the initial cache perturbation is zero, the output perturbation two steps later is

$$
\delta h_2=J_{hh,2}J_{hh,1}\delta h_0+J_{hc,2}J_{ch,1}\delta h_0.
$$

For the maps $(h,c)\mapsto(h+c,0)$ and $(h,c)\mapsto(h+c,h+c)$ the direct derivative is always one. Starting from $(1,0)$ the first output stays at one. After $n+1$ steps the second output is $2^n$. This is why a criticality experiment must propagate the complete state under common input, with the controller in the loop if it is active.

### How can we maintain a signal and absorb a new observation?

[Transmission.lean](Transmission.lean) treats the entire controller and cache as part of the state. A policy sees the state and the current packet. It chooses one action before the future outcome is known. Let $p$ extract a task feature, $q$ measure distances between features and $d$ measure distances between complete states. Suppose the following properties hold throughout a region containing the initial states.

1. Every step keeps the chosen measurements in bounds and returns the state to the region.
2. The task feature is preserved. When motion is known, the feature can be expressed in a moving frame.
3. Feature distance is bounded by state distance. The full update cannot increase the latter for two states receiving identical future inputs and disturbances.

Then, for **every** shared sequence of updates,

$$
q(p(s_0),p(t_0))\le d(s_n,t_n)\le d(s_0,t_0).
$$

The proof applies the same policy to each state, which can produce different corrections. If a nonzero initial difference saturates the left inequality, it keeps precisely its size. Such differences at arbitrarily small scales, together with the upper bound, imply unit maximal gain locally. A finite pair on its own only certifies the observed scale. Retaining the wrong feature would still leave the task unsolved.

The transfer theorem applies when an unseen history shares its task feature and answer with a training example. The version with errors uses a centre from training for each class. Suppose the initial feature is at most $r$ from its correct centre, each step can change the feature by at most $\epsilon$, and readout error is at most $\nu$. By the triangle inequality the total radius after $n$ steps is

$$
B_n=r+n\epsilon+\nu.
$$

If every pair of distinct centres is more than $2B_n$ apart, exactly one class can explain the reading and that class is correct. The theorem allows nonzero drift, but the bound then deteriorates with delay. This is a worst-case guarantee. It needs no independence, sampling distribution or change of distribution.

#### An explicit feedback law

Take two registers, a hidden output $h$ and a cache value $c$. In integer units let a bit choose an offset $x$ of $+w$ or $-w$. Start in the region $(h,c)=(k+b,k-b)$ for $b=\pm w$. The controller acts by

$$
a=(h-c)/2+x,\qquad(h',c')=(c+a,h-a)=(k+x,k-x).
$$

The action magnitude is at most $2w$. The difference has fixed magnitude $2w$ and its sign records the new bit when $w>0$. The sum remains $2k$, which stores the task signal. Under identical observations the full distance $|\Delta h|+|\Delta c|$ becomes $|\Delta(h+c)|$ after one step. Perturbations confined to the old offset disappear. Differences between memories at the same offset retain their entire size indefinitely.

Train a head on the two states with $(k,b)=(-3,-w)$ and $(3,w)$. Every fitting head that sees only the sum is correct on both swapped combinations. The threshold at zero tolerates five integer units of error for every delay. Six units allow both labels to produce zero. No classifier can then guarantee both answers. Lean checks the positive result and the sharp obstruction.

This construction gives an example in which the action, region, feature, disturbance bound and operating constraints can all be verified. The two registers illustrate the required structure. Extending these guarantees to a fitted transformer requires evidence for its actual cache, actuator limits and task feature.

## Can a memory retain a cue and accept new data at a fixed operating point?

Consider two signs. One sets the initial memory and the other arrives with the current input. Training shows the two matching cases. One readout sees only the sign of the memory and the other sees only the sign of a channel contrast. Agreement on the two training examples fixes each function on its binary domain. The question is whether the recurrent circuit keeps presenting the right arguments, including on combinations absent from training.

### The four-tap boundary

Let the four values initially equal a single cue $m=\pm1$. With nonnegative rational weights the recurrence is

$$
m_{t+1}=w_0m_t+w_1m_{t-1}+w_2m_{t-2}+w_3m_{t-3},\qquad s=\sum_{i=0}^3w_i.
$$

We allow a bounded additive error at the time of reading the cue. **Robust extrageneralization in this example** means that a single positive error radius works at every delay for either cue, either current sign and every fitting pair of heads, while the cue amplitude remains bounded. Repeated disturbances to the internal update are a different problem.

[**NeutralDelay.lean**](NeutralDelay.lean) proves that this property holds **if and only if $s=1$**. At equality the maximum norm of a difference cannot increase. Taking a constant difference across the register attains the bound at every delay. The induced norm of every power is one, giving a leading exponential growth rate of zero. If $s<1$, the maximum after four steps is at most $s$ times its previous value. If $s>1$, a positive minimum grows by at least that factor every four steps. Thus no other sum meets both requirements. This is a boundary between contraction and expansion in a specified memory direction. A linear expanding map need not exhibit chaotic motion on a bounded attractor.

The Lean proof works with integer numerators over a common denominator $d^t$. It proves both the block bounds and a second argument by summing the changes of a weighted register. Theorems `iff_critical` and `original_gain_required` give the equivalence and its specialisation to the taps below. The general counterexamples above explain the need for the feature and margin hypotheses.

### An explicit 96-channel construction

[**CodedMemory.lean**](CodedMemory.lean) constructs the states for an arbitrary bit stream. Measure activity in units of $1/256$. Use 32 sites with three channels each. Two integer patterns $A,B$ sum to zero separately. At time $t$, put $j=i-t\bmod 32$ at site $i$ and write

$$
h_{t,i}=m\mathbf{1}+(A_j,B_j,B_j)+\mathbf{1}_{j=0}(0,b_t a,-b_t a),
\qquad m=\pm307,\quad a=172,\quad b_t\in\{-1,+1\}.
$$

Here $m$ and $a$ are given in grid units. A cyclic difference of a potential gives each zero-sum pattern, since its prefix sums return to zero. The mean is $m$. Summing the second bank minus the third gives $2b_t a$. The three network outputs in grid units are $4m$, $6b_t a/32$ and zero. A current pulse can disagree with the initial sign at every subsequent time. Each length-eight word gives a different sequence of hidden outputs at a given phase and cue.

Let $c_t$ be the centred pattern including the pulse. For the current hidden output $h$ and three cached earlier means $x,y,z$, the net drive in the integer proof is $64c_t-7(h-\bar h\mathbf{1})$. Add the delayed output $7h$ and the cache term $19(x+y+z)\mathbf{1}$, then divide by 64. The new mean is the weighted sum with coefficients $(7,19,19,19)/64$. Shift the old mean into the cache. On the constructed trajectory the division is exact. The first input supplies the cue only at initialisation.

Theorems `trajectory`, `extrageneralization` and `exact_gain` cover every delay. The integer-update theorem `radius_iff` also gives a sharp perturbation threshold for an initially disturbed register. In grid units any error of at most 306 in each stored coordinate preserves the cue sign at every delay. At 307, opposite cues can be made indistinguishable. The bound concerns recall, not the constancy of the 50 diagnostics after arbitrary disturbances.

### Realising the update with three attention heads

The complete profiles and matrices are in `src/lrt/clocked.py`. Use real units for the following equations. The three distributions on $(x,y,z,0)$ are $(3,2,1,4)/10$, $(1,3,2,4)/10$ and $(2,1,3,4)/10$. Multiply their average by $95/64$. The three nonzero slots then contribute $19/64$ each.

The constant vector, 32 pulse contrasts and 31 independent shifts of the background span a 64-dimensional subspace. On this subspace $D=0.944I$ and $M=0.35I$. On the orthogonal complement $D$ has diagonal entries 1.565, 1.444, fourteen copies of 1.213 and sixteen copies of 0.528. There $M$ adds sixteen upper off-diagonal shears to $0.35I$, one of size 1.121 and fifteen of size 0.528. The same orthogonal matrix $U$ acts on each site, with rows $(7,6,6)/11$, $(-6,9,-2)/11$ and $(-6,-2,9)/11$.

For $\alpha=5/16$ and $\beta=9/16$, form the command $u$, the mixed input $v$ and first-layer output $f$ by

$$
u=U(c_t-\alpha M(h-\bar h\mathbf{1}))/\beta,\qquad
v=\beta u+\alpha UMh,\qquad f=D^{-1}U^\top v.
$$

The output is $Df$ plus the attention contribution. Substitution gives the recurrence above because $\alpha M\mathbf{1}=(7/64)\mathbf{1}$. The partial derivative at fixed command and fixed cache is $\alpha M$. Differentiating through the controller instead cancels every centred perturbation. Inactive directions affect the former measurement even when the closed loop cancels their effect. This distinction matters when interpreting a spectrum.

### Which measurements stay fixed?

* Thirty quantities depend only on the fixed operators, head weights and tied projections. Their row numbers are in `constantRows` in the certificate.
* In any eight consecutive states no pulse pair is reused. To flip a bit, swap two columns of the entire window. Seven rows have identical entries in those columns, so only one row changes. Advancing the clock permutes sites. This preserves the window statistics that are invariant under a common permutation. Reversing the cue translates the window, leaving centred differences unchanged.
* For the spatial Fourier statistic a general permutation would be insufficient. Start the three cycles at physical indices 0, 1 and 65. Advance by $j\mapsto13j+3\bmod96$. For a single row, $j\mapsto65j\bmod96$ exchanges the two pulse banks. A translation changes only Fourier phase. Both multipliers are invertible modulo 96, permute conjugate frequency pairs and fix frequencies 0 and 48. The one-sided power values are therefore reordered.
* For the drive and layer measurements the rotation commutes with exchanging the two pulse channels and with a shift of sites. The centred command has zero total because the three centred bank totals are proportional to $(0,1,-1)$. The cue changes sign orthogonally to the centred terms. The readout matrix has rows $(0,2,2)/32$, $(0,3,-3)/32$ and $(2,-1,-1)/32$ on each site. The third target is the next sign. After prediction either outcome gives a correction along the third row, orthogonal to the hidden output. The tied return uses half the transpose and the usual norm matching, gain 0.20 and final renormalisation. The measured displacement is independent of the sign. No future label enters the control.

[**PowerSpectrum.lean**](PowerSpectrum.lean) supplies the algebra behind the spatial measurement. For a real centred vector $x$, expand the power of Fourier bin $k$ as

$$
P_k=\sum_{i=0}^{95}\sum_{j=0}^{95}x_i x_j
       \cos\!\left(2\pi (i-j)k/96\right).
$$

Each term uses two amplitudes and the unsigned separation of their phases. Lean works with this pair expansion. It proves the change of variables in both sums, cancellation of a translation, the frequency permutations on the 49 retained bins and invariance of the final normalised sum for arbitrary pointwise weight and entropy functions. The clock sends $k$ to the representative of $13k$ up to sign, whose inverse uses 37. The bit swap uses 65 in both directions. This proof needs neither a numerical FFT nor a monotonicity assumption about entropy.

The independent integer check in `scripts/coded_certificate.py` groups products by their phase before evaluating any cosine. For every centred pattern it checks equality of all 96 coefficients in every retained bin after reordering. It also checks the relevant squared lengths and inner products for 256 combinations of cue, phase, previous sign and current sign. The numerical test then evaluates the 50 measurement formulas and their pilot limits. Its data file records a disjoint partition into 30 operator measurements, 14 symmetric window measurements, one spatial Fourier measurement and five measurements involving the drive, layers or correction.

`record_constant` proves invariance for every statistic satisfying its stated symmetries, at fixed cue. **The numerical certificate is separate.** We used the pilot intervals to choose this example. The script `python scripts/coded_certificate.py --check` verifies the integer permutations, matrix identities and 50 scalar formulas in double precision. It compares every one of $2\times32\times256=16{,}384$ windows with the first complete window for the positive cue and an all-negative word. It also checks both next signs for the outcome-dependent correction. Every row lies inside its original inclusive pilot interval and differs from the same reference by less than $10^{-9}$ of its pilot scale. This includes row 44, whose interval is the singleton 1.

The 96-channel construction has no fitted camera weights. The optional `python scripts/check_clocked_cuda.py --precision float64` checks successive updates, automatic derivatives and the project's PyTorch metrics on CUDA. Runtime verification of a fitted image model remains a separate experiment.

### Does the answer depend on more than the last few inputs?

In a second task, the initial cue indicates one of two opposite directions. An instrument tells the circuit whether to make a half turn. A hold leaves the previous direction unchanged. A turn reverses it. The instruction contains no absolute direction.

The controller reads the difference between the two channels that held the last pulse. It compares that difference with zero, applies the instruction and writes the resulting pulse to the next pair. The phase identifies the pair. No separate variable stores the previous direction. The proof `Feedback.implements` allows any transition on a binary hidden state and any observation alphabet. At every step the exact hidden output represents the result of applying that transition to the preceding hidden answer. The comparison may receive a different additive error on every step.

For a pulse amplitude $a$, the unperturbed difference is $\pm2a$. With a strict positive threshold and integer error, the largest symmetric tolerance is $2a-1$. At $a=172$ the comparison therefore tolerates 343 grid units of error at **every** reading. An error of $-344$ changes a positive reading to zero. This guarantee is for noise in the comparison alone. It does not apply to errors in the observed turn or repeated perturbations of the analogue memory.

Changing just the first instruction reverses every later answer under a common sequence of holds and turns. For any $n$ we can give the learner the initial sign and the last $n$ instructions of a trajectory of length $n+1$. Those observations are identical for both histories. The correct answers are opposite. `Feedback.no_finite_suffix` therefore rules out every such prediction rule as an exact solution. `Feedback.fitted` proves both outputs correct for every fitting pair of restricted heads.

The rule changes which pulse is written. It leaves the set of possible state windows unchanged. `Feedback.all_streams` constructs the instructions that produce any desired sequence of directions. `Feedback.measurements` transfers the window identity from the first task. The third output still predicts zero for the next input sign. The numerical certificate checks both possible signs. The extended experiment concerns a probe restricted to two opposite directions. It makes no claim about continuous azimuth recovery or accuracy on images.

### An exact recurrent network with no external clock

The phase $t$ in the formula for the hidden output is a convenient way to describe a trajectory. The next update can infer its place in that trajectory directly from the hidden output. The A bank has a unique peak one site ahead of the current pulse. After subtracting the bank mean, the peak is 1061 and the next largest value is 1043 in grid units.

Theorem `CodedMemory.Relay.sequence` gives an exact three-layer implementation on reachable states. Its input comprises 96 hidden values, three delayed means and an observation $x=\pm344$. At each possible old site $j$, form four affine scores for candidate previous sign $p=\pm1$ and input sign $q=\pm1$,

$$
s_{jpq}=32(h_{A,j+1}-\bar h_A-1061)
            +p(h_{B,j}-h_{C,j})+qx-344.
$$

At the true site the matching score equals 344. A wrong sign costs 688. At every other site the pair difference is zero, the first term is at most $-576$ and the last two terms sum to at most zero. For each score use the difference of two rectified linear units (ReLUs),

$$
g(s)=\max(0,2s+1)-\max(0,2s-1).
$$

With a separate additive error of up to 343 grid units on each score at every step, exactly one gate still has value 2 and the others are zero. The two hinges in a gate see the same perturbed score. At 344 an adversary can set the winning score to zero, halving its contribution. This is a bound on perturbations of the **scores**, not an allowance of 343 in every channel.

Use one half of the desired next pattern as the corresponding output column. Change that table to select either the arriving bit or the integrated direction. Both computations use the same first layer. The gates require $32\times4\times2=256$ hidden units. Four more pairs transmit the signed mean and three tap values via $\max(0,r)-\max(0,-r)=r$. A linear output then applies the four tap coefficients, adds the new pattern and shifts the three cached values. Division in the integer proof is exact on reachable states. The affine weights use rational coefficients throughout.

The result is a **100-input, 264-hidden, 99-output network**. If $D$ is its linear output and $W_s$ the part of the first layer multiplying the previous 99 values, then the returning matrix on the very same hidden units is $W_sD$, of size $264\times264$. Initialise the first step from the prescribed state. From then on the only dynamical input besides the new observation is the previous ReLU activation. The identity follows by substitution as in `HiddenFeedback.fold_weights`.

The source `src/lrt/clocked.py` stores the numerators with denominators 96 and 128. The certificate checks the coefficients, the peak condition, all output columns and the two folded matrices by exact integer arithmetic. The CUDA test separately compares the factorised circuit with each of the two shallow implementations running from its own previous output. Equality of the decoded states implies equality of any external readout of those states. Measurements internal to the original circuit, such as a partial Jacobian at fixed command, are properties of that particular factorisation.

This example complements the universal approximation result. The shallow network here is exact for every length because we have explicit weights for its reachable states. Uniform approximation of an arbitrary continuous transition alone would give a finite-horizon result.

### Fresh errors on every hidden return

What if the stored values themselves are wrong? Consider a separate 304-unit version of the circuit. The 96 outputs, three delayed means and one new input are transmitted on the same grid, in units of $1/256$. Each of the 100 numbers may change independently at each step. The next error may depend on the current state. Only the altered packet is available to the decoder.

**Five grid units suffice.** The absolute coefficients of a selection score add up to $31+31+2+1=65$. The marker contributes one coefficient of 31 and 31 coefficients of $-1$. Two channels give the old sign, and one input gives the new sign. An error of at most 5 per number therefore changes a score by at most 325. The smallest clean distance to zero is 344. The same pulse wins on every return. The Lean proof uses the slightly looser bound $32+32+2+1=67$, which also suffices.

Recovering the pulse still leaves a second problem. A shared error in the four mean values survives in a linear memory. Repeating that error can move the cue farther on every step. The modified network therefore repairs all four values. Write $x$ for the sum of the 96 hidden channels, or 96 times one of the three delayed means, and $T=96\times307=29472$. With $R(z)=\max(0,z)$ set

$$
g(d)=[R(2d-2)-2R(2d-1)+2R(2d+1)-R(2d+2)]/2,
$$

$$
F(x)=\max(-T,\min(T,2x))+g(x-T)+g(x+T).
$$

The clip uses four rectifiers. The two corrections use eight. Each correction is zero at every integer, and $g(d)=d$ for $|d|\le 1/2$. Thus on the activity grid, all 961 possible sums within 480 of each centre give precisely the same repaired mean $F(x)/96=\pm307$. In a small continuous neighbourhood of each clean centre the map is the identity. This keeps the original local response to a common shift. We need the grid assumption for exact recovery after a new error at every step.

**Six grid units can erase the pulse.** Reduce the largest entry of bank A by six and raise the other 31 entries by six. This reduces the correct score by $62\times6=372$. Its value becomes $344-372=-28$, and all competing scores remain negative. Every gate is off. This proves the sharp uniform integer radius for this decoder.

`CodedMemory.Refresh.recovery` proves equality with the undisturbed trajectory for any run length. `answers` transfers both fitted readouts and `measurements` transfers the window and spectral result for functions with the specified symmetries. In the second decoder the same detectors reconstruct the previous register before the original update. `same_step` then applies to any function of that register and the observation. Neither proof certifies a GPU kernel or a trained flight predictor.

The [integer check](../scripts/refresh_certificate.py) compares the [weight matrices](../src/lrt/refresh.py) to these formulas, including all 1,922 possible sums, the two signed centres, the slopes near each centre and all 384 output columns of the three tables of pulse patterns. The [CUDA experiment](../scripts/check_refresh_cuda.py) measures the resulting three-head LST, compares it to a clean sequence and separately runs the repaired shallow recurrence from its own outputs.

## Can the measurements alone certify the answer?

The archived controlled LST ran on 64 pairs of sequences. Within each pair the two targets are opposite. The eight most recent inputs agree at two instants, one step before the tracker returns and nine steps afterwards. An observer limited to those inputs must give the same answer for both. Each trial requires **both** answers to fall strictly closer to their own target than to its opposite. A tie fails.

[**Bearing.lean**](Bearing.lean) rotates the targets to −90° and +90°. On the circular angle grid, let E be the larger of the two shortest angular errors. In `paired`, both answers survive **every** independent angular perturbation of radius r exactly when E + r < 90°. This includes perturbations across the ±180° boundary. A successful pair must have predictions separated by more than 2r. With a common deterministic head the inputs to the head must differ. This bound applies at the readout. It gives no guarantee on how an input perturbation propagates to that point.

We compared the post-burn head and the fitted history head under the same controller. Their 50 metric histories match byte for byte across 384 member sequences and 40 steps, or 768,000 numbers. Their recorded hidden root mean square separations also match. Two times for each of three fits give 384 comparisons of paired decisions on the same 64 pairs.

| At zero added error | Fitted fails | Fitted passes |
|---|---:|---:|
| Post-burn fails | 14 | 42 |
| Post-burn passes | 3 | 325 |

The 45 disagreements have a direct consequence. Any deterministic forecast given the common record and asked whether each head will pass must make at least 45 mistakes in the 768 verdicts. `Audit.measured` proves this for every choice of the record type, even if it includes the pair number, seed and instant. The rule receives **no head identifier or private readout data**. The bound does not apply to a forecaster with that additional information.

Requiring success at all six seed–time combinations simultaneously leaves 29 pairs for the post-burn head and 48 for the fitted head. With r = 5° the corresponding counts are 27 and 48. The cases are repeated measurements, so the 384 comparisons are not independent draws. These are descriptive, exploratory thresholds.

For one illustration, we selected a change from failure to success, first maximising the number of steady metrics and then the smaller distance of the two verdicts from a tie. In pair 21 of fit 303 at +9, 38 metrics stayed within tolerance. The larger error fell from 149.249° to 25.690°. The fitted answers survive every grid perturbation smaller than 64.310°. Equality permits a tie.

**Evidence boundary.** The Python audit (`scripts/readout_margin.py --check` in the research tree) checks the archived batch hashes, references, saved angles and diagnostic arrays. It rotates measured angles, rounds to 0.001°, checks agreement with every original zero-error decision, and compares the resulting 384 codes and example coordinates to Lean's inputs. Lean proves the geometric statements, the exact counts on those codes and the error bound. It does not parse the numerical archives. The original controlled experiment used CUDA sensor generation and a host-side controller. No inference is required to check the saved measurements.

## Would another burn-in point help?

A fixed target $c$ can cover a recorded scalar sequence with absolute tolerance $r$ exactly when

$$
\max_t m_t-r \le c \le \min_t m_t+r .
$$

The midpoint of the two extremes minimises the largest absolute error. The smallest possible error is half their difference. [Maintenance.lean](Maintenance.lean) proves the interval test for ordered scalars and the midpoint result after clearing denominators. A separate [exact calculation](../scripts/constant_targets.py) applies these inequalities to the [archived extrema](../viewer/data/controllers/zones.json). It uses exact fractions for the stored values and compares against $1/100000$ times the pilot scale.

| Saved observations per fit | Seed | Fixed burn-in point | Best possible constant | In pilot range | Both criteria |
|---|---:|---:|---:|---:|---:|
| 3,840 camera | 101 | 38 | 38 | 33 | 33 |
| 3,840 camera | 202 | 38 | 38 | 33 | 33 |
| 3,840 camera | 303 | 38 | 38 | 34 | 34 |
| 6,960 mixed | 101 | 38 | 38 | 33 | 33 |
| 6,960 mixed | 202 | 30 | 30 | 31 | 26 |
| 6,960 mixed | 303 | 30 | 30 | 29 | 26 |
| Every condition and fit | all | 30 | 30 | 29 | 26 |

The last row is the intersection of diagnostic identities, allowing one frozen point per fit. All counts use the full 50. The arithmetic check is independent of Lean's logical proof. The data file supplies the extrema. The auditor verifies these against the stored worst departures and counts. Raw archives can be checked with `scripts/audit_operating_zones.py`.

Allowing an independent centre for each row is more permissive than asking that one network state produce the whole target vector. Even with this freedom, a different constant would recover no missing row on these traces. A different training loss or controller would change the traces and requires a new test. Centres computed from test extrema are bounds only. They never enter training or inference.

### Is the variation confined to an initial transient?

The [time-ordered check](../scripts/audit_persistence.py) treats one sequence under one sensing condition and one fitted model as one run. It preserves trajectory boundaries. There are 288 camera runs with the retry enabled and 330 mixed runs with the original controller. Reuse of inputs across fits and sensing conditions means these are not 618 independent draws.

In **every** run the ranges of rows 10, 16, 17, 24, 25, 26, 29, 30, 31, 43, 47 and 48 were too wide for any constant to fit, even if it could be chosen separately for each run. All twelve still failed this test in every second half. Among 31,782 pairs of adjacent observations, each of the twelve had at least 31,721 pairs more than two tolerances apart. This counts pairs within a run only. Those pairs cannot share a target, even if every other observation is ignored.

The eight intermittently failing rows are 11, 27, 28, 35, 36, 41, 42 and 45. Of these, the controller explicitly constrains the latter seven. In the mixed bank, at least one of those seven missed on 68 of 20,880 forecasts, confined to seven runs. See the [positions and per-run counts](../viewer/data/controllers/persistence.json). A failure of any one forecast removes a row from the all-time count.

Four [archived follow-up runs](../results/recovery/path_moments) tested an increased budget on the groups that contained these misses. Together they covered 5,296 positions. The controller made 80 retries and left zero misses on the seven direct constraints. In each group the count held at the original point rose from 30 to 38. Mean bearing error rose in three groups. The largest increase was 0.125° for seed 202. In that group, measurements also differed at 22 positions before a sequence's first retry or in sequences without retries, by at most $6.93\times10^{-6}$ in scaled units. The saved arrays do not establish the cause. The other three groups agreed at all such positions. These are post-hoc diagnostics, kept separate from the original counts and the independently generated camera trial. The audit never combines selected corrected arrays with untouched data to claim a new overall rate.

### How to choose motion targets jointly

Write $u=\|h_{t-1}-h_{t-2}\|^2$ and $v=\|h_t-h_{t-1}\|^2$. For width $D=96$, let $\epsilon=10^{-5}$, $V=\mathrm{var}(h_t)+\epsilon$ and $V_*=D/(2\pi e)$. Define $E,J,H,T$ to be the raw values of rows 24, 30, 45 and 47 respectively. The definitions in [criticality.py](../src/lrt/criticality.py) give $V=V_*(1\pm H)$ and $v=E(2DV+\epsilon)$. For angles inside the clipping limits, the cosine rule with the actual denominator regularisers gives

$$
[J(\sqrt{v+\epsilon}+0.001)]^2+
  2\cos(\pi T)\sqrt{uv+\epsilon^2}=u+v+\epsilon .
$$

[Motion.lean](Motion.lean) checks an interval proof for the three stored operating points. It tries both variance branches independently at the old and new steps. In each of the twelve cases, the left and right intervals are disjoint even within **0.0001** of each target in its own scale. The experimental tolerance is ten times smaller. Preserving all four original values on consecutive steps is therefore impossible for the stated real-valued equations.

The Lean statement starts from the displayed identity, nonnegative arithmetic laws and the listed bands for energy, jerk, cosine, critical variance and the two variance ratios. It checks both square roots by squaring outward bounds, then proves disjointness by exact integer comparisons. The [independent calculation of the bands](../scripts/motion_certificate.py) starts with the binary values of the after-burn reports and pilot scales. It uses rational series bounds for $\pi$, $e$ and cosine, and a grid of $10^{-8}$. The source of the calibration data, transcendental series bounds and floating-point kernel behaviour are outside the Lean kernel check.

#### Changing a single target

Keep the calibrated energy and the lower variance branch. Consecutive squared displacements are now equal. Keeping the turning angle determines the jerk ratio. Alternatively, keeping the jerk ratio determines the angle. The table shows the two **separate** choices. The final column applies to the first choice.

| Seed | Original jerk | Jerk at original angle | Original turn | Turn at original jerk | Free component / step length |
|---|---:|---:|---:|---:|---:|
| 101 | 0.508261 | 0.502996 | 0.161911 | 0.163644 | 0.4613 |
| 202 | 0.649007 | 0.561243 | 0.181163 | 0.210490 | 0.5201 |
| 303 | 0.604761 | 0.550330 | 0.177549 | 0.195656 | 0.5115 |

All six alternatives lie inside the pilot intervals. They are computed before any future input. The [proposals](../viewer/data/controllers/motion_certificate.json) contain unrounded values. None replaces a measured value in the preprint.

To show that a triple can continue, work in the zero-channel-mean subspace. Set $n=D(V-\epsilon)$, $k=n-v/2$, $f=n-v-\cos(\pi T)\sqrt{v^2+\epsilon^2}$, $\alpha=k/n$ and $\gamma=(f-k^2/n)/(n-k^2/n)$. For two previous states $x,y$ with squared length $n$ and inner product $k$, set

$$
z=\alpha y+\gamma(x-\alpha y)+w,\qquad
\|w\|^2=(1-\gamma^2)(n-k^2/n),\quad w\perp x,y .
$$

The next pair $y,z$ has the same lengths and inner product, and $x\cdot z=f$. The zero-mean subspace has dimension 95. Removing the two independent previous directions leaves a 93-dimensional space. Its sphere of allowed innovations has dimension 92. With a positive innovation radius the direction can change in response to new inputs. The construction requires an initial pair satisfying the stated inner products.

The theorem named *Continuation.any_stream* proves the extension by induction given the three scalar identities and an admissible choice of innovation. The [numerical tests](../tests/test_repeatable.py) check the four measurements directly for both signs of each of 24 successive innovations, in both alternatives for all three fits. This verifies a geometric construction. The controller still has to produce the states through the frozen transformer's two driven layers within its action budget, while preserving readout quality. The argument does not assert simultaneous feasibility of the other 46 metrics.

### How many targets have to change?

Take seven of the 50 measurements. We keep the pilot ranges, the definitions and the inference tolerance of $10^{-5}$ calibration units fixed. Can we choose constant targets that are attainable on overlapping windows? For each of the three fitted networks, the minimum number of changes among these seven is **two**. One change fails within eight consecutive scored updates. Two allow a sequence of any length in the real-valued equations for these measurements.

| Row | Measurement | What it uses |
|---|---|---|
| 24 | Kinetic energy ratio | Squared step length and variance |
| 25 | Branching ratio | Distances of the last two states from the window mean |
| 26 | Autocorrelation decay | Mean cosines at lags four and one after subtracting the window mean |
| 30 | Jerk ratio | Change between successive steps, divided by regularized step length |
| 31 | Squared alignment | Cosine squared of the two most recent states about the window mean |
| 45 | Inhibition error | Deviation of the variance from its reference |
| 47 | Turning angle | Angle between the latest steps in units of $\pi$ |

[window_certificate.py](../scripts/window_certificate.py) checks both bounds independently of the numerical search. Run `python scripts/window_certificate.py` from the research directory. It uses rational arithmetic, outward bounds on square roots, and the series bounds in [motion_certificate.py](../scripts/motion_certificate.py). This additional calculation is separate from the Lean check for four measurements.

#### Why one change fails

Let $d_i=h_{t-i}-h_{t-i-1}$, newest first. We use the wider tolerance $10^{-4}$ to exclude a single change. Even at the extremes of the pilot ranges for rows 24 and 45, the smallest difference between the lengths of channel-centred states on opposite variance branches exceeds the maximum step length by more than 2.44. Subtracting the channel mean is an orthogonal projection. A step cannot switch branches.

On one branch put $u=\|d_1\|^2$, $v=\|d_0\|^2$ and $r=\sqrt{u/v}$. The allowed deviations about any fixed energy and inhibition targets bound $1/L\le r\le L$. In the checker $L$ is an upper bound on the square root of the product of the largest one-step ratios of energy and variance. The positive denominator floors and the turning-angle identity above give

$$
J^2\le (L-1)^2+2L(1-\cos(\pi T))+\epsilon/v_{\min}.
$$

The right side is below the smallest allowed original $J^2$ for all three fits when $T$ stays near its original value. This rules out changing only a target other than 30 or 47, even when both energy and inhibition can be reselected within the pilot ranges.

If only 30 or 47 changes, the other together with the step lengths fixes an interval for each adjacent dot product $d_i\cdot d_{i+1}$. For one eight-state window let $A,B$ be the last two states minus that window's mean. Directly from the definition,

$$
8A=7d_0+6d_1+5d_2+4d_3+3d_4+2d_5+d_6,\qquad B=A-d_0 .
$$

Write $a^2=\|A\|^2+\epsilon$, $b^2=\|B\|^2+\epsilon$, $R=a/(b+\epsilon)$ for row 25 and $q=A\cdot B/(ab+\epsilon)$ for either signed square root of row 31. Since $\|A-B\|^2=v$, the only positive root of

$$
(R^2+1-2Rq)b^2+2R\epsilon(R-q)b+
 R^2\epsilon^2-2\epsilon(1+q)-v=0
$$

bounds both squared lengths. The checker forms weighted sums of squared step lengths, adjacent dot products and the two squared lengths in each window. Substituting the linear combinations for $A,B$ gives a quadratic form in the displacements. For each coordinate the checker verifies strict positivity of all elimination pivots of the integer matrix representing 64 times this form. Hence the sum must be nonnegative. Substituting the target intervals instead gives an upper bound strictly below zero.

The first witness excludes the negative sign for any single window. For the positive sign, one window suffices for fits 202 and 303. Fit 101 uses the two windows formed by eight steps. Each of the two signs, two retained motion quantities and two variance branches is tested for every fit. The exclusion allows all sequences of real hidden states subject to these constraints. It makes no stationarity or connectivity assumption.

#### How to change only two

The new choices keep rows 24, 26, 31 and 45. Keep either the turning angle or the jerk ratio as well. The table gives two alternatives for each fit. Reported values are rounded for reading. Use the [planner](../src/lrt/kerr/repeatable.py) for the full-precision numbers.

| Fit | Keep | New row 25 | Other new row | Its value | Free radius / step length |
|---|---|---:|---:|---:|---:|
| 101 | Turn | 1.330500 | 30 | 0.502996 | 0.4391 |
| 101 | Jerk | 1.330852 | 47 | 0.163644 | 0.4452 |
| 202 | Turn | 1.370155 | 30 | 0.561243 | 0.4565 |
| 202 | Jerk | 1.377156 | 47 | 0.210490 | 0.4407 |
| 303 | Turn | 1.357315 | 30 | 0.550330 | 0.5074 |
| 303 | Jerk | 1.361784 | 47 | 0.195656 | 0.5466 |

Use zero-mean states of squared length $n$ on the lower variance branch. Search for an eight-state Gram matrix $G_{ij}=n c_{|i-j|}$ with $c_0=1$. The first two lags follow from the step length and the angle. The remaining five partial correlations are adjusted to match rows 26 and 31. This search uses only the calibration targets. The checker treats the resulting finite binary radius and correlations as exact rationals. It checks the positive pivots of $G$, the pilot ranges of both new targets and the seven computed statistics against the tighter inference tolerance. The turning test uses both endpoints of the cosine interval.

Every seven consecutive vectors at the start of a window have the same Gram matrix as the last seven. Project a new vector onto their span using the required inner products. The squared radius still available is the last elimination pivot, greater than $0.43^2$ times the squared step length in all six cases. The orthogonal complement within the 95-dimensional channel-centred subspace has dimension 88. Any point on its sphere of dimension 87 completes the next window. Induction gives arbitrarily long sequences. The [tests](../tests/test_window_certificate.py) independently evaluate both signs of new directions on moving windows.

This is a result about seven measurements. The remaining 43, the available commands and the prediction errors still need evaluation on the trained network. The original 50 targets remain the primary comparison.

### The sign of the drive is constrained

Row 41 measures the absolute cosine of the visual drive with the previous hidden state. Is either sign possible? Write $u,v,w$ for the unit directions of the current state $h$, previous state $p$ and drive $b$. Suppose row 36 requires $u\cdot w\ge c$ and the negative branch of row 41 requires $v\cdot w\le-d$. Expanding $\|u-v-w\|^2\ge0$ gives $u\cdot v\le K=1.5-c-d$. For $t=\|p\|/\|h\|$ this implies

$$
\frac{\|h-p\|^2}{\|h\|^2}
=1+t^2-2t\,u\cdot v
\ge (t-K)^2+1-K^2.
$$

[Alignment.lean](Alignment.lean) proves this implication and checks the three bands below. The drive must face the previous state whenever both targets are met and the squared step stays below the last column. The result concerns the sign of an inner product. The directions need not coincide.

| Fit | Row 36 lower bound | Row 41 lower bound | Squared step upper bound | Minimum for the negative sign |
|---|---:|---:|---:|---:|
| 101 | 0.525 | 0.525 | 0.13 | 0.7975 |
| 202 | 0.540 | 0.540 | 0.72 | 0.8236 |
| 303 | 0.560 | 0.570 | 0.83 | 0.8631 |

The [band check](../scripts/drive_certificate.py) uses the original targets minus the scaled tolerance. It bounds the step from rows 24 and 45 across 6,960 scored positions per fit in the mixed cohorts. For width $D=96$, variance floor $v_0=D(1-I_{\max})/(2\pi e)$ and $\epsilon=10^{-5}$, the bound is $E_{\max}(2Dv_0+\epsilon)/[D(v_0-\epsilon)]$. It allows either variance branch, uses outward slack on the recorded extrema and applies to the real measurement equations. The independent camera cohort also satisfies the sufficient inequality for fits 101 and 303. For fit 202 that test is inconclusive. The solver therefore considers both signs. A rejected sign alone cannot explain a failed trajectory.

### Maintaining the point under new inputs

A guarantee for future inputs needs a set of states that the controller can keep safe. A state includes the delayed output, both caches, the clock, history used by the metrics and controller memory. At each step the system sees the current observation, chooses one action and receives an outcome. The action must meet all selected constraints and keep the next state inside the set for every permitted outcome.

`Control.invariant_iff` proves a necessary and sufficient condition. One causal policy works for every finite run length from a state exactly when that state belongs to such a set. The forward proof takes the set of states with a successful policy. The reverse proof chooses one action for each safe state and observation and proves safety by induction. This is an existence theorem using classical choice. Constructing a suitable region for the trained LST is a separate task.

Two small counterexamples check the order of decisions. Finding a different correction for each possible future does not provide a correction available before that future is known. Likewise, satisfying each diagnostic with a different action does not guarantee a common action for them all. These examples explain why the test needs one action chosen at forecast time, followed by an independent audit of all measurements.
