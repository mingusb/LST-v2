# Additional controller trials

These trials follow the original architecture and preservation studies. Their data remain separate. The search uses the first seed to explore a larger set of controller settings than the three-seed comparison can cover.

## Prior target and accuracy

A burn-in reference is one of 384 recorded calibration observations. Its digest, source weights and original scales are checked by `scripts/check_operating_points.py`. The two-frame compatibility check uses four measured quantities, including the small regularizers in both the step and acceleration norms. A failure rules out repeating that reference at the tested tolerance in the real-valued equations. Passing this necessary condition would leave the other constraints open.

The original-reference comparison uses the full paired test and accuracy limits in [the feedback protocol](feedback-protocol.md). Measure all 50 quantities on every forecast from target 8 onward, or targets 10 through 21 in the self-fed experiment. All 1,792 calibration and development observations must be retained. The tolerance is 0.00001 of the original pilot scale. The forecast comparison requires bearing and RGB errors each within 10% of the unmodified model on each of the three development tasks. Radius, drive, throughput and perturbation response are additional outcomes.

Each pose readout is trained from state sequences on the training splits. The first option refits the existing residual head. A second uses the normalized current state and its differences from one and three steps ago. Its expanded first layer increases the head from 44,876 to 81,740 learned parameters. The first valid state is repeated whenever one of the lags precedes target 8. The self-fed training cache starts at target 10, so it omits the first three targets there from history-head training. The full test still scores all 12 autonomous targets. A history head is terminal. The original visual recurrence, attention, thumbnail, feedback and image forecasts must reproduce exactly, with a changed pose estimate. Replaying all 50 values on the same inputs checks preservation of the controlled process across the two checkpoints.

A perturbation check changes one exposure by one display level or swaps in a different camera view. It then restores the same future input to both copies. Report median and maximum memory-distance ratios at step 30, including caches and stored state history. Fading on these paths does not establish global contraction. If the count leader amplifies an input, retain it in the results and report a separate recommendation among accurate candidates whose single-exposure changes have all decayed on both development sets. The comparison must include a matched terminal readout for the unmodified model. The original accuracy limits remain fixed.

## Compatible trajectory experiment

A second branch uses seven time-lag correlations fitted only from the recorded post-burn vector. The target for each of rows 24, 25, 26, 29, 30, 31 and 47 comes from the same positive-definite correlation matrix. The target and the original values are both recorded. The relative amount of each step free to respond to an input is varied with soft targets 0.32, 0.62 and 0.84. Each episode starts from empty memory and the actual input. The first seven states are part of the constraint history.

A projected step rotates the free part of the new state in the space orthogonal to the preceding states, preserving the intended lag correlations. Subsets of channel statistics and the last block update ratio can also constrain the choice of direction. The proposed visual drive intersects constraints on two angles. Its magnitude solves a quadratic for the relative mixing update. A second command before the temporal layers compensates for the remaining distance to the requested hidden state. The two commands enter an ordinary forward pass. The forward result alone advances the memory. A failed projection counts as an error. An infeasible angle uses the closest attainable direction along the proposed arc, which may miss the target.

The compatible trajectory results must be shown separately from maintenance at the original measured operating point. In a distinct outcome experiment, an angular settling step normalizes the size of a response to a received thumbnail. Report both the unmodified surprise and the size of the modified response. The original future exposure remains unknown during prediction. A changed response law does not turn an unobserved error into a known quantity.

## Evaluation beyond development

Freeze each selected controller, readout, profile and model by digest before using the reserved evaluation set. Use the same fixed references and report full trajectories, including extrema and error counts. Record any design changes prompted by the new evidence as new experiments. Earlier demonstration films were produced with a different checkpoint and retain that attribution.

## Smooth corrections and perturbation recovery

A discrete line search can switch to a different solution after a small input change. The continuous step in `FlowServo` rescales a damped Gauss–Newton step δ by

`1 / sqrt(1 + (||δh||² / ||h||² + 0.16 ||δ||² / ||b||²) / p²)`.

Here b is the unmodified visual drive, h is the proposed state, and p is 0.075, 0.025 or 0.010. A separate projection limits the size of the accumulated change. The model computes the two temporal blocks again with the resulting gate and visual commands. The unaltered measurement code then scores the actual cache and states. This is a local control method. It does not bound the derivative of the complete recurrent system.

The oriented attention experiment addresses another possible discontinuity. If head contrasts approach zero, their direction is poorly determined. Replace the component along (−1, 1, −1, 1) by a fixed prior, and leave the orthogonal components input dependent. The layer still retrieves learned values with the resulting attention weights. The scalar search continues to use the same diversity budget. The tests exercise both pairs of heads at exact and near ties.

The recovery screen uses the first 16 ordinary development flights and all 12 available long orbits. It changes exposure 8 and measures memory separation just after the change and 30 frames later. A case passes when all 56 final-to-initial distance ratios are below one. The denominator is the initial discrepancy in the state, not the size of the input perturbation. Record the peak over time and retain failures. A group without both complete checks remains unqualified for the recovery screen.

## First frozen confirmation

The manifest at `results/controlled_confirm/path_moments/frozen.json` preserves the 20 completed paired comparisons available at selection time. It records the development ranking, readout digest, controller settings, base model, three seeds, evaluation banks, cohorts and controls. The original selector in the maintenance study is independent. New exploratory trials do not alter this choice.

The first candidate uses the closed path model with attention balancing, moment constraints, two alignment constraints and a causal pose-history readout. It is compared with the same base model with the original readout, and with an independently refitted pose-history readout without the intervention. Train the readout from training inputs only. On each seed, use that seed’s own calibrated post-burn point and the common original scales. No selection is repeated on the other seeds.

For each policy use 32 ordinary test flights in three modes, 8 long orbits, 4 densely sampled flights and 2 polar flights in camera-only mode. These first contiguous subsets were specified before the controlled evaluation. Ordinary clips contribute 40 eligible observations each for camera and navigation, and 12 for autonomous feedback. The longer clips contribute 184, 208 and 856 observations respectively. Each configuration therefore has 6,960 measurement vectors and 348,000 scalar comparisons per seed. Check the intersection of successful rows over the entire sequence, each cohort, and all seeds. The original models have previously been evaluated on these simulation banks. This evaluation tests a new controller on trajectories held out of its own search.

For movie use, `--controller` binds the same controller specification and terminal head to inference, decoder fitting and the full-resolution stream. The feedback loop runs in the same one-thread CPU configuration as the audits. Camera reduction and high-resolution synthesis can use CUDA. The native decoder records the adapter digest and rejects a mismatched one. A fresh source decode followed by both checkpoint replays must match the controlled hidden vectors and actions as well as the camera input. Run `python scripts/check_control_movie.py` for the short horizon-crossing verification.

## Corrections near small channel values

The next development trials add channel 16, a geometric mean of regularized squared activations, and channel 17, a tail estimator whose threshold depends on two neighboring order statistics. Channel 48 measures the spread of channel variances over eight states. During the first seven observations the controller can already regulate the instantaneous quantities. It can also work with estimates from the available prefix. All scored windows contain eight real states. There are no repeated inputs to fill a window.

A small change in a previous observation can change which coordinates set the threshold of channel 17. A small channel can also have a large influence on the gradient of channel 16. The search therefore compares exact derivatives with a smooth initial direction. For 17, reflect a Gaussian kernel about zero and normalize the weights at the tenth percentile. For 16, increase the variance floor in the search direction alone. After a predetermined number of steps, resume using exact derivatives. All forward evaluations, termination checks and published measurements retain the same order statistics and logarithm floor. The direction is a numerical method for moving toward the fixed objective.

The disturbance audit is repeated on every candidate considered for selection. For diagnosis, `scripts/trace_response.py` replays the worst single-level perturbation on a development split and requires the entire sequence of ratios to match exactly. At the position of greatest relative growth it decomposes the difference of the two linearized updates into contributions from the individual constraints. These signed projections can exceed one when other directions partly oppose them. They describe one local update and cannot establish causality over the whole sequence.

## Comparing two one-row changes

In the calibrated models, a common variance, step length, turning angle and acceleration ratio impose an identity on successive displacements. The [interval proof](../formal/Motion.lean) excludes all four original reference values together across two successive windows, including at ten times the stated tolerance. For a future development comparison, `match_turn` changes only row 30 to match the observed angle and `match_jerk` changes only row 47 to match the observed acceleration ratio. Both use the lower variance branch. The online controller receives one extra unscored opportunity at target 7 so the preceding step already exists at target 8. The archive includes that action.

```sh
python scripts/audit_controller.py --device cuda --folder results/video/p1/101/closed_path --cases fast_heads_moments match_turn match_jerk margin_match_turn margin_match_jerk --scenes calibration:8:clean dev:16:clean dev:16:nav dev:16:free --title development
```

The cases prefixed with `margin_` can retry unfinished commands at up to 1.5 times the initial norm budget. All reported rows must come from the actual selected update. The JSON and CSV keep the original burn reference as the primary score. For an altered reference, `proposed_target` also gives its value, worst deviation, gained and lost rows, common successes and largest preliminary action. Each scene has the same reference and scale, and both comparisons must have the same sample size. Replacing one target in a development trial cannot establish improved retention of the original measurements.

Changes in bearing, RGB accuracy and response to small input perturbations should be evaluated on the same packets before accepting an increase in the number of steady rows.

## Seven overlapping measurements

On the 96 new camera trajectories, six of the 12 measurements that missed their burn values in all three fits were 24, 25, 26, 30, 31 and 47. Row 45 was already maintained. These seven measurements describe related features of a single moving window. The six misses motivate a joint test. They are still misses in the reported camera result.

The one-row alternatives above solve a four-measure problem. Adding the last two distances from the window mean, their alignment and the lag correlations changes the answer. For rows 24, 25, 26, 30, 31, 45 and 47 the [minimum is two changes](../formal/Results.md#how-many-targets-have-to-change) for every fit within the original pilot ranges. The checker uses real-valued measurement equations. It tests the actual binary parameters emitted by the planner.

The optional GPU cases `window_turn` and `window_jerk` keep rows 24, 26, 31 and 45. Both propose a new branching ratio. The first also changes the relative change in velocity while retaining the turning angle. The second changes the angle while retaining the relative change in velocity. Both keep 48 of the original 50 targets. A separate score against all 50 unmodified targets is always required.

The controller requests the seven lag correlations from the first exposure and records the initial seven interventions. It uses the free direction of the next step to fit rows 27, 28 and 35. Once seven prior states exist, it compares the two rounded visual commands from the original camera solve and the joint projection below. At the proposed state and mixture it preserves each existing pass for rows 36, 41 and 42. It accepts a lower maximum error on a failing command or a smaller visual correction meeting all three thresholds. The gate, temporal layers and independent measurements run on the chosen command. Only the executed forward pass determines what is maintained. Perturbations, other diagnostics, and prediction quality remain empirical questions.

Run the geometry checks independently of any model.

```sh
python scripts/window_certificate.py
python tests/test_window_certificate.py
python tests/test_drive_geometry.py
```

The following are prospective GPU trials. No trial scores are inferred from the equations.

```sh
python scripts/audit_controller.py --device cuda --folder results/video/p1/101/closed_path --cases window_turn window_jerk --scenes calibration:8:clean dev:16:clean dev:16:nav dev:16:free --title rolling
```

## Joint alignment of the visual drive

In the mixed cohorts, row 41 missed its target at 67 of the 68 forecasts with at least one error among the seven controlled rows. Row 41 discards a sign. The [alignment bound](../formal/Results.md#the-sign-of-the-drive-is-constrained) recovers that sign from the current and previous hidden states if the step is small enough and both angles meet their targets. This condition suffices for both angles in the mixed data. It leaves some other trajectories undecided.

The experimental GPU policy first leaves the post-gate input unchanged and solves rows 36, 41 and 42 together. Let $u,v$ be unit vectors along the current and previous hidden states, $c,d,k$ the three targets, and $m$ the mixed input. In a frame with $e_1=u$ and $e_2$ along the part of $v$ orthogonal to $u$, write $w=b/r$ for the new drive direction, $r=\|b\|$ and $\rho=u\cdot v$. The first two coordinates of $w$ are $c$ and $q=(\pm d-\rho c)/\sqrt{1-\rho^2}$. Its projection onto $m$ must satisfy

$$
m\cdot w=\tfrac12(1-k^2)r+\tfrac12(\|m\|^2-k^2\epsilon)/r.
$$

The free part of the unit vector has length $\sqrt{1-c^2-q^2}$. Its projection on the remaining component of $m$ bounds the right side above and below. When both coefficients are positive the bounds yield at most two intervals for each sign. At a fixed radius the [solver](../src/lrt/kerr/drive_geometry.py) aligns the remaining free component with the original drive to minimize the correction. When the current and previous states are parallel, it checks whether the two alignments agree before dropping a redundant equation. When $m$ lies in their span, each feasible interval reduces to a root of the radius equation.

For an independent third direction $e_3$, let $\eta$ be the length of the component of $m$ perpendicular to the two states. Set $e=c e_1+q e_2$, $P=m\cdot e$, $a=(1-k^2)/2$ and $b_0=(\|m\|^2-k^2\epsilon)/2$. The drive has components $re$, $G(r)e_3$ and $H(r)e_4$, with

$$
G(r)=(ar^2-Pr+b_0)/\eta,\qquad H(r)=\sqrt{(1-c^2-q^2)r^2-G(r)^2}.
$$

For original drive $u_0$ let $u_i=u_0\cdot e_i$ for $i=3,4$. The squared change is $\|u_0\|^2+r^2-2(r u_0\cdot e+u_3 G(r)+u_4 H(r))$. If the original drive lies in the span of the two states and $m$, then $u_4=0$. The minimum on a closed interval is at an endpoint or the vertex of this quadratic. For general drives the solver adds the vertex candidate to its nine initial radii and refines the best point five times. Each round tests nine radii around the current best with the search width reduced by a factor of four. The final comparison retains the initial candidates and checks all three equations again. This bounded search need not find the global minimum.

Only commands with an active scaled error above $4\times10^{-6}$ enter the procedure. If needed, a second solve works on the remaining hidden constraints and the frozen pose outputs before repeating the projection. After rounding to activation precision the candidate must lower the maximum active error, preserve every pass at both $4\times10^{-6}$ and $10^{-5}$, respect the joint command radius and increase no absolute weighted pose discrepancy by more than $2\times10^{-6}$. Failed searches keep the best previously accepted command. The policy runs the gate and both layers with the actual command. Its projection counts describe the solver's estimates. The independent measurement of the executed sequence determines the result.

These cases are pending GPU experiments. The `project_` cases use the original radius. The `project_more_` cases allow up to 1.5 times that radius, as in `margin_`. Compare bearing and image error on the same streams before interpreting the control scores. The additional `project_match_turn` and `project_match_jerk` cases test the one-row alternatives above.

```sh
python tests/test_alignment_cuda.py
python scripts/audit_controller.py --device cuda --folder results/video/p1/101/closed_path --cases fast_heads_moments repair_fast_heads_moments project_fast_heads_moments margin_fast_heads_moments project_more_fast_heads_moments --scenes calibration:8:clean dev:16:clean dev:16:nav dev:16:free --title alignment
```

## Memory when we withhold camera images

Use the existing reserved antipodal test for a separate exploratory diagnostic after freezing the controller. In each of 64 pairs, the targets differ by 180° and the eight packets preceding the returning tracker fix are identical across probes. Nine steps later the most recent eight packets are again identical. A predictor restricted to either shared suffix must make the same prediction for each member. The sum of their absolute angular errors will be 180°.

The archived experiment generated every sensor draw on the GPU and ran each controller on the same packets on one CPU thread. New runs default to CUDA for both sensors and the controller. The output directory and report identify the execution device. Report the bearing error one step before the first return packet, at that packet and one, three, six and nine steps later. Each target is one exposure ahead. The observed position is never an input. Preserve the pair identifiers and both predicted angles. Average over members, then over matched training seeds. Resample the 64 pairs together for each contrast over 4,000 bootstrap draws. The intervals are conditional on the measured seeds.

The current export uses `memory_v2`. At the end of burn-in the closed model has an unfitted residual pose head. The v1 diagnostic used this checkpoint in its original-head slot. V2 explicitly distinguishes the post-burn output, the original trained residual and the refitted history residual, with and without control. The trained baseline must match each GPU estimate within 0.05°. The original output is recomputed from the final unembedding and residual on the actual stream. Only the terminal pose can differ between heads. The two independently executed controlled trajectories must give exactly equal readings at all 5,120 eligible positions. Closeness to the constant target is a distinct test.

Run `python scripts/report_twins.py --device archive` to reproduce the historical viewer from its stored numbers. A fresh experiment after the GPU calibration and matching heads are available uses the following commands.

```sh
python scripts/controlled_twins.py --device cuda --sensors cuda --name path_moments --seeds 101 202 303
python scripts/report_twins.py --device cuda
```

The new report is stored under `results/memory_v3/cuda`. Keep this diagnostic separate from the primary six-cohort confirmation.

