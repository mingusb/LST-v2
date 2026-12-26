# Liquid State Transformer proofs

[Read the mathematical results](Results.md) · [Verify all proofs](#verification)

| Question | Lean file |
|---|---|
| When do feedback, unrolling, tapped outputs, liquid states and echo states implement the same dynamics? | [HiddenFeedback.lean](HiddenFeedback.lean) |
| What does the streaming transformer carry from one observation to the next? | [LiquidState.lean](LiquidState.lean) |
| When does a circuit force the right answer on a novel combination? Which role does criticality play? | [Readouts.lean](Readouts.lean) |
| How does state-matrix rank limit binary linear readouts? | [StateRank.lean](StateRank.lean) |
| Can one controller preserve task information while maintaining its measurements? | [Transmission.lean](Transmission.lean) |
| When is unit gain necessary and sufficient for robust extrageneralization across delays? | [NeutralDelay.lean](NeutralDelay.lean) |
| How can 96 channels hold a cue, accept a new bit and preserve the measurement record? | [CodedMemory.lean](CodedMemory.lean) |
| Can new errors on all 100 inputs be corrected at every step? | [CodedMemory.Refresh](Results.md#fresh-errors-on-every-hidden-return) |
| Why does spatial spectral entropy survive the two channel permutations? | [PowerSpectrum.lean](PowerSpectrum.lean) |
| Can two readouts give different answers at the same measured operating point? | [Bearing.lean](Bearing.lean) |
| Which motion targets admit a continuation under new inputs? | [Motion.lean](Motion.lean) |
| Can the drive face away from the previous state and meet both alignment targets? | [Alignment.lean](Alignment.lean) |
| When can one fixed target fit a trace, and when can a causal controller maintain it? | [Maintenance.lean](Maintenance.lean) |

## Hidden-layer feedback

The hidden output at time $t-1$ returns to the **same hidden layer** at time $t$. The layer has a square hidden weight matrix. A prediction can be read from the state without entering the tap.

$$
h_t=\sigma(W_x x_t+W_{hh}h_{t-1}+b).
$$

## Four formulations of a specified recurrence

The main result is `HiddenFeedback.Temporal.four_formulations`. Fix the direct hidden-to-hidden update $F_\theta(x,h)$, an initial hidden vector, any finite input sequence and one set of weights shared across time.

| Formulation | How the theorem constructs the same trajectory |
|---|---|
| GeneRec, with a matching return | Eliminating the intermediate activation gives the same transition if $VQ(h)=W_{hh}h$ for every hidden vector and parameter choice. |
| Residual recirculation in the style of Mozer et al. | Supply $F_\theta(x,h)-h$ as the returning increment and keep the previous hidden vector. The two terms add to $F_\theta(x,h)$. |
| Tapped delay line | Write each hidden output into the newest position. The latest tap supplies the previous output. Any number of older taps can be stored. |
| Graph unrolled for backpropagation through time (BPTT) | Each node records its input and hidden vectors before and after the update. Reading the latter in order gives the same sequence. |

The residual identity holds as a function of **all** weights, which is essential for the derivative result. The construction uses unit coefficients and an unnormalised return. Changing the source, adding rescaling or letting older taps affect the update changes the function that must be matched.

### What happens in the two papers

[Mozer et al., section 2, equations (1) and (2)](https://arxiv.org/html/2608.17981v3#S2) describe a deep source returning to a shallow destination. Hold the other positions and cache fixed for one update. Write $d$ for the destination activation and $z=S(d)$ for the source. Substitution expresses the new value of that destination as a function of its old value. The theorem `mozer_destination` allows the normalization to depend on both $d$ and $z$.

[O’Reilly, table 2 and section on phase-based learning](https://ccnlab.org/papers/OReilly96.pdf#page=6) describes reciprocal connections. In the free phase the equilibrium equations have the form

$$
o=Q(h),\qquad h=\phi(Wx+Vo).
$$

Eliminating $o$ gives $h=\phi(Wx+VQ(h))$. The proof `generec_free_hidden` establishes the equivalence in both directions. An alternating free sweep has this right-hand side as its update. The theorem about equilibrium leaves open how many integration steps are required. In the clamped phase the output has a prescribed target value. The separate lemma `generec_clamped` records this change.

The joint construction compares one update of the direct self-connection with one residual update and one update via a matched return. The original timing, the default norm-ratio rescaling and the local contrast between phases are additional algorithmic choices. The measured LST in the preprint connects distinct temporal layers. Treating the whole temporal block as one state update requires retaining its cache.

## Reservoirs and sparse connectivity

`Reservoir.six_formulations` joins the four formulations to a fixed echo state network (ESN) and a sampled liquid state machine (LSM). For the ESN the hidden parameters are held at a specified value during evaluation. The theorem about derivatives differentiates the parameterized family at that value. A training protocol can still choose to fit only the readout.

The liquid can carry additional state, such as membrane voltages or synaptic variables. Write $P$ for the map from that full sampled state to an ESN representation. The proof requires the two local identities

$$
P(L(x,s))=E(x,P(s)),\qquad R_L(s)=R_E(P(s)).
$$

Induction then gives equality of the output sequences. A many-to-one map is allowed. For a particular spiking circuit, the sampling interval and $P$ are part of the claim and require verification. Under the echo state property the projected history is uniquely determined by the input history.

A directed Boolean mask $g_{ij}$ admits the edge from unit $j$ to unit $i$. The theorem `Reservoir.mask_iff` proves that the mask preserves a weight matrix exactly if all forbidden entries are already zero. Any supergraph can implement those same weights. These statements hold for a realized random graph, a [small-world graph](https://www.nature.com/articles/30918), or a graph chosen by hand. A draw from an Erdős–Rényi model does not automatically have high local clustering or a particular required path.

### A constructive example

After relabeling, suppose the graph contains the edges $0\to1,\ldots,n-1\to n$. Use identity activation, unit shift weights, zero bias and a unit input weight on coordinate zero. Set the other weights to zero. Then

$$
h_0(t)=x(t),\qquad h_i(t)=h_{i-1}(t-1),\qquad
h(t)=(x(t),x(t-1),\ldots,x(t-n)).
$$

The Lean construction `delayESN` builds the weight maps and checks edge support. `unique_window` proves the echo state property for every semi-infinite input history. `delay_ESN_exact` allows any function of the full window, including readouts using several delays. The construction is sparse and needs no random initialization.

### Which functions can the readout approximate?

`fading_to_reservoir` first chooses a time window beyond which the remote past has a uniformly small effect. It applies a finite-window approximation hypothesis to the function on padded histories. The two errors combine to give an approximation for all admissible histories. This proof permits a nonlinear readout. A linear readout of the shift register by itself can only form linear combinations of samples.

The [LSM approximation theorem](https://igi-web.tugraz.at/PDF/130.pdf#page=26) specifies separation and readout approximation conditions. The [ESN universality theorem](https://arxiv.org/pdf/2010.12047#page=2) concerns families of nonlinear echo state networks for bounded inputs. The Lean construction proves a concrete shared case. It does not transfer either published theorem to every individual sparse reservoir. If two histories yield one identical state whereas their target answers are sufficiently far apart, `collision` shows that a common readout cannot meet the tolerance on both.

## Differentiation through time

For a node let $A_t=\partial_h F_\theta$, $B_t=\partial_\theta F_\theta$ and let $q_t,r_t$ be the local loss derivatives with respect to the new state and directly with respect to the parameters. For a shared perturbation $v$ the forward recurrence is

$$
u_t=A_tu_{t-1}+B_tv,\qquad
\delta L=\sum_t (q_tu_t+r_tv).
$$

The reverse recurrence starts from a zero terminal adjoint. In row-vector notation it forms $a_t=q_t+\lambda_t$, sends $\lambda_{t-1}=a_t A_t$ to the preceding state and accumulates $a_t B_t+r_t$ into the weight derivative. The theorem `bptt_exact` proves equality for every initial perturbation and every weight direction. With a fixed initial state, `bptt_weights` identifies the full weight derivative. This is the chain rule on a time-unrolled graph, as in [Werbos (1990)](https://doi.org/10.1109/5.58337).

The proof accepts local Jacobians as data and verifies the composition of those derivatives. It does not derive derivatives of the entire PyTorch implementation. Equating GeneRec's local weight update with full BPTT would need a separate identity for the learning rule.

## Replacing the network inside the loop

The [universal approximation theorem of Cybenko (1989)](https://doi.org/10.1007/BF02551274) concerns continuous maps on a compact domain. Apply it to the **open hidden update** with inputs $(x,s)$. For vector output one can concatenate the hidden units for the scalar coordinates. Write the resulting three-layer network as

$$
G(x,s)=D\,\sigma(W_xx+W_ss+b).
$$

Set $W_{hh}=W_sD$. The recurrent computation uses a direct hidden-to-hidden matrix of size $m$ by $m$, where $m$ is the chosen hidden width. With $s=Dh$, decoding one update gives exactly $G(x,Dh)$. This matrix identity is `fold_weights`. The identity for all finite runs is `close_exact`. D is a way to compare different hidden widths and need not be a prediction head.

To interpret `Precision.Near k` on real vectors, use distance at most $2^{-k}$. The theorem `uniform_horizon` propagates one-step error through a feedback loop. Uniform continuity of the target transition in its state argument supplies a modulus $\omega$. If the open-step error is bounded by $\delta$, the hidden errors obey

$$
e_0=0,\qquad e_{t+1}\leq \omega(e_t)+\delta.
$$

A positive margin inside the approximation domain keeps the approximating states in that domain. For every finite horizon and tolerance the proof chooses a single sufficient precision **before** seeing the inputs. The resulting network uses its own hidden outputs. The theorem `uat_self_connection` proves this quantifier order. The width and weights may depend on the horizon and tolerance.

For the reverse inclusion, a block family that can disable its attention update and allocate unused residual channels can realize the open three-layer map on a padded token. The feedforward branch reads $(x,s)$ and writes its result into zeroed coordinates. The lemma `residual_exact` checks the resulting identity. The theorem `finite_horizon_equivalence` establishes equality of the two approximation closures for any family satisfying these explicit hypotheses. The proof does not assert that a particular trained transformer provides this embedding.

The [explicit 264-unit construction](Results.md#an-exact-recurrent-network-with-no-external-clock) gives a complementary exact example. The first layer decodes the previous pulse and the next writing site from the hidden output. For these weights `CodedMemory.Relay.sequence` gives equality at every sequence length. The only external signal after initialisation is the arriving instruction.

The UAT is a named premise (`UniformUAT`). Its real-analysis proof and the hypotheses for a specific model are outside this file. Approximation of values alone gives no bound on derivatives or on arbitrarily long runs.

## Leabra as a gradient step

[O’Reilly (2001), appendix A, equations A.8, A.9, A.13 and A.14](https://ccnlab.org/papers/OReilly01.pdf#page=37) combines the difference between two activation products, soft weight bounds and a Hebbian term. Let $x,y$ be the sending and receiving activities. Superscripts denote the target and prediction phases. Define

$$
e=x^+y^+-x^-y^-,\quad p=\max(e,0),\quad n=\max(-e,0).
$$

For one weight $w$, hold the measured activities fixed for this update. If $k$ is the Hebbian fraction, consider

$$
Q(w)=\frac{k y^+}{2}(w-x^+)^2
     +\frac{1-k}{2}\big[p(1-w)^2+nw^2\big].
$$

The gradient step is

$$
-\eta Q'(w)=\eta\left[k y^+(x^+-w)+(1-k)\{p(1-w)-nw\}\right].
$$

This is the classic Leabra weight change for that synapse. The theorem `Leabra.expansion` checks the full quadratic expansion, including the second-order remainder. The theorem `Leabra.bptt_leabra` applies the reverse recurrence above to this objective. It treats the saved phases as constants, so the state derivatives of this objective vanish. It works for an individual online step or a sum at fixed weights. After an online step the next evaluation uses the updated weights and fresh phase measurements.

The objective matters. For $w=0$ and all four measured activities equal to 1, the error signal vanishes. Leabra still changes the weight by $\eta k$. A task objective with zero derivatives at this example gives a zero BPTT update. `Leabra.task_update_differs` proves the inequality when $\eta k\ne0$. This is a statement about the update equations. It makes no claim about how often these activities occur. More recent learning rules, including XCAL, have their own equations.

`Leabra.trained_equivalence` gives a separate result about representational capacity. Suppose either training procedure can reach networks arbitrarily close to every network in a given universal shallow family. Then it can approximate every continuous target covered by the UAT. When both procedures satisfy the premise, their attainable approximation classes within that target class coincide. The reachability of the two procedures is an explicit hypothesis. The proof supplies no convergence guarantee for either training algorithm.

## Verification

Each file imports Lean's core library only. From the directory containing this file, run the following command with the pinned Lean version.

```sh
python verify.py
```

The verification script requires Lean 4.8.0. It compiles each proof with one thread, rejects warnings and checks every theorem's axiom report. Use `python verify.py --record` to regenerate the `.checks.json` files containing the source hashes and per-theorem dependencies. No proof is admitted. The permitted foundations are Lean's propositional extensionality, quotient soundness and classical choice. The reverse derivative identity uses none of these.
