# What would count as stable criticality?

The design goal is one value for each diagnostic, held from the end of calibration through deployment. Some diagnostics summarize the singular values of a *local* hidden-to-hidden derivative. Others describe attention, a short history of activation vectors or supervised feedback. Each raw measurement counts. We also track accuracy and responses to a changed image, because a constant sequence of hidden states could destroy the signal. Exact equality, agreement within a numerical tolerance and successful prediction are reported separately.

## Why the original objective cannot have zero loss

Write A for the gain-normalized temporal derivative, and split A into a symmetric part S and a skew-symmetric part K. Their Frobenius inner product vanishes. Ignoring the numerical epsilon, row 19 measures q = ||K|| / ||A|| and row 22 measures tr(A²) / ||A||². The latter is (||S||² – ||K||²) / ||A||² = 1 – 2q². The requested q of 0.55 implies 0.395. Its companion target was 0.15. The discrepancy is much larger than the numerical floor.

Rows 01 and 12 are the sum of the logarithms of regularized singular values and twice that sum. They are algebraically dependent. For positive squared stretches s, requiring both the mean of s and the mean of 1/s to equal one forces every s to be one by equality of the arithmetic and harmonic means. That spectrum cannot simultaneously have a log top-to-median gap of 0.08. The same issue concerns the nonzero isometry target. These are genuine joint constraints, independent of training duration.

A historical implementation of row 03 used one instantaneous stretch, making it the exponential of row 02. The version used for matched video diagnostics combines the previous and current local log stretches with weights 1 and 2 before taking the exponential. This is a two-query statistic. No finite window demonstrates an asymptotic ergodic result.

## A consistent measurement

The new video protocol scores the source layer with eight hidden states. Every temporal derivative varies the single delayed feedback vector while holding the existing cache and current visual input fixed. A separate local depth derivative varies the current source-layer input. These derivatives do not represent the full state of the environment, the entire cache or the integrated trajectory. The historical names of the diagnostics are preserved for comparison.

The training probe uses eight inputs and keeps a ninth exposure aside. At inference we store a copy of the current cache, source input, preceding input, delayed feedback and hidden history. Once the forecast is complete, the same observed next thumbnail can be used to evaluate the GeneRec surprise. Pose labels are excluded from that diagnostic. During supervised training the plus-phase loss can also use labeled pose errors. The two operations are separate. A test changes the held-out exposure and checks that only the surprise diagnostic changes.

The original pilot protocols remain reproducible. Their row 03 was instantaneous, their video history lengths differed across training and deployment, and their GeneRec surprise compared a window during training with one prediction during inference. Comparisons across these versions must use their declared definitions.

## A feasible target and a separate test

The pilot model is frozen. It processes 32 ordinary flights and 8 inclined captures that have their own random seeds. This produces 192 observations per family. Of the observed 50-dimensional vectors, we select a central one by weighted absolute distance to the componentwise median after scaling. We prefer candidates lying inside every individual 5th to 95th percentile interval when they exist. One actual observation ensures simultaneous feasibility at one instant. Repetition across overlapping windows requires the additional test below. The marginal bands are held fixed.

The robust PCGrad loss penalizes departures beyond each interval and adds a weaker pull to the observed center. Both terms use the smooth function sqrt(1 + z²) – 1. The center term has weight 0.05. Each scale is the larger of the interval half-width and a tenth of the original metric scale. The two linked pairs 01/12 and 19/22 each share a single unit of loss weight. Every metric remains visible. The choice of reference is a testable hypothesis. A profile cannot establish the optimum by definition.

The same twelve evaluation clips are measured at initialization, after burn-in, after supervised training and after autoregressive fine-tuning. Independent test flights then evaluate early and late inference. The audit retains unaltered observations, coverage inside each frozen interval, and median shifts. These marginal intervals are descriptive. Observations within a flight are correlated, so counting individual probes as independent experiments would overstate precision.

## Reproducing the checks

- Run `python scripts/audit_legacy_targets.py` for the original 50-point target audit on Lorenz calibration runs.
- Run `python scripts/calibrate_video.py --pilot results/video_motion/p1/41/full --out results/video_calibration/p1` to freeze the pilot profile. The procedure records the checkpoint hash and rejects a different pilot at that path.
- Run `python scripts/audit_video.py --folders results/video/p1/101/full` for matched training and live probes. Add `--training-only` to omit the independent flight evaluation.
- Run `python -m pytest tests/test_criticality_flight.py` to check numerical replay, the dependence identities, future-exposure isolation and gradients through the revised objectives.

## Can the same point recur?

Four measurements give a short test. Let D be the width, ε = 10⁻⁵, v the current channel variance including ε, and s the squared Euclidean length of the latest step in hidden space. Write K for row 24, J for row 30, H for row 45 and T for row 47. For the unclamped angles in the example,

    v = D (1 ± H) / (2πe)
    s = K (2Dv + ε)
    d = cos(πT) √(s s_previous + ε²)
    J = √(s + s_previous − 2d + ε) / (√(s + ε) + 0.001).

The dot product of successive steps is d. Holding K and H at two neighboring measurements permits at most four pairs of step lengths. The two signs may differ. For the original pilot measurement the four possible values of J are 0.476849, 0.616429, 1.285608 and 0.476937. The measured target was 0.514405. Therefore no trajectory can repeat this particular pilot vector on consecutive steps. The argument applies even with all other constraints removed and with arbitrary external control.

A conservative interval calculation excludes simultaneous deviations at most 0.03 pilot scales in those four rows across two neighboring observations. The code bounds the ratio of consecutive step lengths in each branch and allows the cosine, energy and variance to range independently. It accounts for the same regularizers used in the diagnostics. The calculation models the formulas in real arithmetic using the recorded data. It is not a machine-checked floating-point proof. See `stationarity.excluded` and `results/motion_reference.json`.

## A reference shared by neighboring windows

The motion experiment uses seven partial autocorrelations. The corresponding eight-by-eight matrix G has entries c(|i−j|). A positive definite G specifies a family of eight-state Gram matrices that can continue one step at a time. The inner product matrix of the last seven vectors is identical to that requested of the first seven vectors in the next window. Choose the component of the next vector in their span to satisfy its seven dot products. Choose its remaining direction from the current image-dependent proposal orthogonal to that span and to the vector of ones. Positive definiteness ensures a positive norm for this free component. In width 96 a free sphere of dimension 87 remains.

The common variance uses the lower of the two pilot branches. A least-squares fit uses only the frozen pilot target, fixing seven motion values on this family. A soft penalty favors a free component of at least 32 percent of the step length. We measured 31.996 percent. This choice leaves room for input-dependent motion. It has no optimality guarantee. The fitting code is `scripts/motion_point.py`. An earlier design in `results/motion_point.json` omitted ε from two denominators in the analytic approximation to rows 29 and 30. The pilot motion and innovation studies document that earlier design by its digest. Their live measurements used the full definitions throughout. `results/motion_reference.json` includes both regularizers and is a separate fit. The original targets and scales remain visible alongside the new values.

Each controlled exposure uses the last seven actual hidden states. Each trial action adjusts the visual drive. A reverse calculation proposes a drive that could reach the selected point on the sphere. The ordinary forward network recomputes the resulting state, outputs and caches. All measurements are on those actual values. Degree-zero, one-lag, two-lag and seven-lag interventions separate variance control, fixed speed, fixed turning and full lag geometry. The procedure can alter predictions substantially. The ordinary network remains the control.

## Which rows should enter the loss?

The original fits used all 50 objectives. Two exploratory selections now remove rows from the gradient calculation and the corresponding path loss, while retaining every row in the evaluation. The original inclusive pilot intervals measure admissibility. Distance from the burn point measures drift. A row can pass either test alone.

| Training option | Selection criterion in the archived fits |
|---|---|
| `all50` | All 50 rows, preserving the original experiment |
| `fixed38` | Steady on all 96 fresh camera streams for all three fits |
| `zone29` | Always inside the pilot intervals across 32,400 observations in 618 streams |

The intersection of the **full** 30-row steadiness and 29-row interval results has 26 members. A different constant reference for each fitted model cannot raise the full 30-row count on the same traces. This follows from the range of each recorded series. It leaves room to improve a controller that changes the traces themselves.

The masks in `src/lrt/objectives.py` were chosen using the existing results. A new comparison should freeze them before training, use the same starting seeds and data for all choices, and include unseen trajectories. The following CUDA example trains the interval-based selection. The reduced fits use separate paths under `results/video/<selection>`. No outcome for those fits is included in the archived results.

```sh
python scripts/train_video.py --device cuda --objective-set zone29 --arms lagged fixed_path closed_path --passes 1 --seeds 101 202 303 --burn 120 --steps 3200 --student 440 --anchor-every 64 --event --multirate --profile results/video_calibration/p1/profile.json
```

## An attainable reference

The [96-channel example](../formal/Results.md#can-a-memory-retain-a-cue-and-accept-new-data-at-a-fixed-operating-point) provides a positive control. The memory can hold an old sign while accepting an arbitrary bit on each step. Its four feedback weights sum to one. It uses the same 50 formulas and the pilot intervals used in its design. The activity patterns and operators are prescribed. There are no camera weights in this construction.

Run `python scripts/coded_certificate.py --check` for the integer identities and numerical comparison over all 16,384 windows. The optional CUDA experiment `python scripts/check_clocked_cuda.py --precision float64` uses the original PyTorch instrument, stores all observed deviations, and checks both the partial and complete derivatives. It can be repeated with `--precision float32` for a separate rounding test. A numerical table gives no guarantee of bitwise agreement between hardware or of long-run accuracy on a learned task.

## What if a new error enters on every return?

The [protected circuit](../formal/Results.md#fresh-errors-on-every-hidden-return) operates on an activity grid of 1/256. All 100 incoming values may have fresh errors of up to five grid units. One set of 304 rectified linear units can implement any of three output maps. Two perform the original tasks. A third reconstructs the previous register before the three attention heads act. The Lean theorem covers the stated grid and error bound.

The command `python scripts/refresh_certificate.py` checks the integer coefficients and possible mean values. The separate CUDA experiment `python scripts/check_refresh_cuda.py --precision float64` exercises all three decoders. It passes independently disturbed copies of the stored register and new observation to the controller. The undisturbed run is used only for comparison. Quantization applies to the stored packet. The audit observes the activations and predictions before quantization. The results include the derivative at the clean state, errors relative to both the first clean reference and the design table, and deviation from the unperturbed network. This precision test is pending. It is separate from the trained camera experiments.

## Measurement precision

The maintenance panel reports the largest deviation over each relevant stage. The single-evaluator test uses 384 calibration windows and all three deployment modes at highest float32 matmul precision on the same device. The stricter test also includes 12 originally logged GPU clips after burn, after ordinary training and after self-fed training, for 36 additional vectors. Different eigensolvers, matrix multiplication kernels and floating-point accumulation can produce small nonzero differences across devices. Neither test rounds before deciding equality. A numerical threshold of 10⁻⁵ in the original scale is shown separately.
