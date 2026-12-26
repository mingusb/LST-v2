# The Liquid State Transformer

*Preprint · 26 December 2026*

**[GitHub repository](https://github.com/mingusb/LST-v2)** · **[Flight Lab](https://mingusb.github.io/LST-v2/)**

## Abstract

The Liquid State Transformer (LST) recirculates its outputs on a tapped delay line. We use 50 measures of criticality to burn in the LST and keep it near the edge of chaos during inference. How long can the LST remember a bit? We represent the bit by +1 or −1. Starting with four copies, we repeatedly take a weighted sum of the last four outputs. If the weights are nonnegative and add up to one, we get the original value back at every step. If the sum is smaller, the signal fades. If it is larger, the signal grows in magnitude without bound. In a 96-channel LST, two readouts trained on the same examples learn to answer different questions. We obtain this extrageneralization while holding all 50 measures constant. We also train an LST to estimate a simulated probe’s direction from images and instrument readings. On 64 pairs of trajectories with identical recent observations, mean angular error falls from 90° without feedback to 19.81° with feedback. With a controller, three independently trained LSTs maintain the same 38 measures at their burn-in values within tolerance on 96 new trajectories.

## 1. Introduction

Suppose we train two neural networks on exactly the same examples, including the answers. We want one network to report the first bit in a sequence and the other to report the last. How do we tell them which is which?

We train on 00 and 11. The answers are 0 and 1 for both networks. We test on 01 and 10. The answers now differ on every example.

Use one recurrent network with two readouts. Connect the first readout to a unit which remembers the first bit and the second to a unit which responds to the most recent bit. Each readout has seen both possible values of its input. Hence any two deterministic readouts that fit the training set answer both questions correctly on the test set.

Maass, Natschläger and Markram [1] trained six readouts of a liquid state machine to perform six computations simultaneously. They used the term extrageneralization for the additional generalization due to the inherent bias of the circuit. In our example we can identify the source of this bias exactly. The wiring determines which function each readout learns.

How do we get a unit to remember the first bit indefinitely while the rest of the network continues to compute? Legenstein and Maass [2] studied the ability of neural circuits to distinguish inputs and generalize near the edge of chaos. We use this idea to design a Transformer [3] with recirculation [4] and criticality objectives [5].

## 2. Extrageneralization and memory

### Remembering one bit

Let −1 represent a 0 and +1 represent a 1. Write four copies of the first bit onto a delay line. At each step we multiply the four stored values by their respective weights, add the products, and replace the oldest value with the result. We denote the newest value by mₜ.

    mₜ₊₁ = w₀mₜ + w₁mₜ₋₁ + w₂mₜ₋₂ + w₃mₜ₋₃

For example, start with four copies of +1. Give each a weight of 1/4. We get +1 back, and can repeat the operation indefinitely. With weights of 1/8 we get 1/2 on the first update. With weights of 1/2 we get 2.

Why worry if the signal fades as long as it has the right sign? We want to read the bit after a million steps with the same precision we used after one.

**Proposition 1.** Let the four weights be nonnegative rational numbers. If their sum is one, the memory retains its initial value. A smaller sum causes the signal to approach zero. A larger sum causes its magnitude to grow without bound.

**Proof.** Let s be the sum of the weights. If s is less than one, after four steps we have replaced every value on the delay line. The largest absolute value is now at most s times the previous maximum. Repeating this argument shows that the signal approaches zero. Eventually even an arbitrarily small error can reverse its sign.

If s exceeds one, the smallest absolute value increases at least s-fold every four steps since all four signs agree. If s equals one, averaging four copies of either value returns that value. A reading error smaller than one in magnitude can never reverse the sign.

At s = 1, add the same amount to each of the four values. Every subsequent output changes by exactly that amount. With unequal changes, the error can never exceed the largest initial change in magnitude. The Lean 4 supplement verifies this boundary between contraction and expansion.

### Keeping 50 measurements constant

We arrange 96 channels in 32 triples. Their overall mean stores the first bit. To write the current bit we add a pulse to the second channel of a triple and subtract it from the third. At each step we move to the next triple.

    hₜ,ⱼ = mₜ(1, 1, 1) + (Aⱼ, Bⱼ, Bⱼ) + 1{j=0} a qₜ(0, 1, −1)

Here j is the offset from the active triple and A and B are fixed patterns of mean zero. Subtracting the sum of the third channels from the sum of the second gives 2a qₜ, twice the signed pulse. We use a = 172/256 and start the mean at ±307/256. The weights, from newest to oldest, are 7/64, 19/64, 19/64 and 19/64. Since 7 + 19 + 19 + 19 = 64, the mean stays fixed.

With a change in the output weights we can use the same circuit to keep track of a direction. Each input tells us whether to make a half turn. We read the previous direction, reverse it if instructed to do so and write it back. Changing the first instruction reverses every subsequent answer, however many identical instructions follow it. No fixed number of recent instructions suffices.

In eight consecutive states the eight pulses occur in different triples. Changing any one sign simply interchanges two columns of the entire eight-state matrix. We also order the channels so that advancing the pattern and reversing a pulse permute the spatial Fourier powers. Consequently the spectral entropy is unchanged. The supplement gives the channel ordering, the three attention heads, the readouts and the linear maps.

We chose the patterns and weights using the calibration ranges described in section 4. The 16,384 possible windows comprise 32 positions, 256 strings of eight bits and two signs of the initial cue. Evaluating the 50 measures in double precision for these windows and checking both possible next signs, we obtain all 50 within their respective ranges. The largest departure from a single reference is less than 1e-9 calibration units. The activity of the network changes at every step.

[Explore the 96-channel construction](../viewer/proofs.html#clocked)

## 3. The recurrent state of the Liquid State Transformer

We specified the weights of the LST in section 2. We now learn them by training an LST on movies. Figures 1 and 2 show the activity of the trained network in response to a single frame.

### The vision transformer

We divide a 64 × 32 RGB image into 32 nonoverlapping 8 × 8 patches. Our vision transformer (ViT) [6] has six blocks of width 48. We use independent weights in successive blocks. For recent comparisons of ViT architectures and weight sharing see [7, 8].

Each patch contributes three 48-element vectors. We compute the first by subtracting 0.15 from each color value, multiplying by four and projecting the 192 values linearly with a bias. The second is a learned position vector. To compute the third we average each color in each quadrant of the patch. From the 12 averages we obtain 24 second-order products and 16 sine and cosine pairs. We project the resulting 56 features onto 48 units and add the three vectors.

![One measured image patch, the three contributions to its embedding, all six layers of patch and register activity, and the three attention maps for that patch.](../viewer/data/geometry/lst_vision.svg)

*Figure 1. Activity of the ViT. (a) We select the patch with the largest variance in intensity in frame 32. (b) Each of the 36 rows corresponds to a patch or a register, and each column to one of 48 units. (c) The three heads attend to different parts of the image for exactly the same query patch. The four squares below each image give the weights on the registers. We plot the square root of each attention weight.*

We append four learned register vectors to the 32 patches. Each of three attention heads computes a normalized 16-element query and key per token and applies a two-dimensional rotary position encoding [9]. For query i the contribution of value j is proportional to the exponential of the inner product of the query and key divided by four.

    aᵢⱼ = exp(qᵢ · kⱼ / 4) / Σₗ exp(qᵢ · kₗ / 4)     uᵢ = Σⱼ aᵢⱼ vⱼ

In figure 1(c) the three heads assign 19.2%, 2.1% and 42.4% of the attention of the selected patch to the four registers. Each block projects the concatenated head outputs back onto 48 units and applies a 48 × 192 × 48 feedforward network with a Gaussian error linear unit. Each residual update has a learned gain per channel.

We discard the registers after the sixth block and project each normalized patch onto eight units. Thus we have 32 × 8 = 256 outputs, which we map to a 96-element vector. We combine it with the encoded instrument readings and a flag indicating whether an image was available. The normalized result is bₜ. A learned vector substitutes for the image representation when the camera is off.

### Recirculating the outputs

The delay line contains outputs of the top temporal layer. At time t the first tap supplies hₜ₋₁. We normalize this vector to the length of bₜ, gate the two vectors independently and normalize their sum. The first observation passes through unchanged.

    N(v, b) = ‖b‖ v / (‖v‖ + ε)
wₜ = βₜ ⊙ bₜ + αₜ ⊙ N(hₜ₋₁, bₜ)
zₜ = N(wₜ, bₜ)

We use ε = 1e-5. The gates αₜ and βₜ operate componentwise and have upper bounds of 0.35 and 1, respectively. Let C denote the cached keys and values. The two temporal layers F produce the output which goes back onto the delay line. A separate readout R predicts the next observation.

    (hₜ, Cₜ) = F(zₜ, Cₜ₋₁)       ŷₜ₊₁ = R(hₜ, xₜ)

![Activity at the 96 channels of the encoder, gate and temporal layers, with the attention paid to four positions and the prediction of the following image.](../viewer/data/geometry/lst_state.svg)

*Figure 2. One update of the LST. (a) Each column gives the eight outputs of a patch in figure 1. (b) The gate receives the output at time 31. The outlined channel receives the largest absolute contribution from this output. The bottom row goes onto the delay line at time 32. (c) Each row gives one head’s attention to the four indicated positions. The image prediction is for time 33.*

Each temporal layer has 96 units and four heads, with rotary position encoding [9] and normalization around the sublayers [10]. Each head can attend to four positions, including the current one. Thus the second layer at t can use first-layer outputs as far back as t − 3, and each of these can depend on three still earlier inputs. Without the delay line, at most seven observations can affect the answer. With the delay line, the output at t − 6 can itself depend on the output at t − 7.

The image readout predicts a displacement field and resamples the current image. It learns how much of this estimate to combine with a direct RGB prediction from the recurrent state. When there is no image we use the direct prediction.

### Learning

Once the next observation is available during training, we project the prediction error back onto the top layer, rescale the corrected activity and recompute the gate. Following generalized recirculation [11], we train the two activations to approximate their corrected values, holding the latter fixed when differentiating. We also penalize the cosine distance between the error projection and the transpose of the output weights. At inference there is one forward update per observation in this model.

### Equivalence of the recurrences

Consider a three-layer network G with a linear decoder D. We can substitute the previous decoded state directly into the equation for the hidden layer.

    G(x,s) = D σ(Wₓ x + Wₛ s + b)
Wₕₕ = Wₛ D      hₜ = σ(Wₓ xₜ + Wₕₕ hₜ₋₁ + b)      sₜ = D hₜ

The product of Wₛ and D is a square matrix connecting the hidden layer to itself. Substitution gives exactly the same sequence for every input sequence, provided the initial states agree. In particular, 264 rectified linear units suffice to implement the circuit in section 2. The network locates the active triple from the peak in A. It requires no clock input.

For a continuous Transformer update on a compact domain we can instead use a sufficiently wide sigmoidal network [12]. Given an error tolerance and a finite sequence length, uniform continuity lets us choose the one-step accuracy required to meet that tolerance throughout the sequence, provided the states stay in the domain with room for the approximation error.

The Lean supplement gives the corresponding identities for a residual return [4], a reciprocal connection [11], a tapped delay line and the graph unrolled for backpropagation through time [13]. The identities apply when the connections implement the same update. For Leabra [14] we derive a local quadratic whose gradient gives the weight change when the two phases are held fixed. The supplement also constructs a delay line in a sparse echo state network [15] and gives conditions for a liquid state machine to compute the same function.

[Follow one patch through the ViT](../viewer/paper.html#patchLab)

## 4. Burn-in and maintenance of criticality

In section 2 we knew which linear combination of the 96 outputs to maintain. In a trained network we generally do not know this in advance. We use 50 measures of criticality as objectives for keeping the LST near the edge of chaos. They include singular values of local derivatives, the distribution of attention, statistics of the activity across units and changes in the activity over eight consecutive steps.

For each measure j we take the fifth and 95th percentiles obtained with a pilot network. The unit of measurement sⱼ is half the distance between them, with a lower bound of one tenth of the original design scale. During burn-in we penalize excursions outside these limits and apply a smaller penalty for distance from an observed reference. We remove conflicting gradient components by projection [16].

We measure the resulting LST on 384 eight-state windows. We select the observed vector b* nearest the vector of componentwise medians in weighted, scaled absolute distance. Selecting an actual observation gives us 50 values which the network has attained simultaneously. Can it attain them a second time?

    Dⱼ = max over sequences i and times t of |mᵢₜⱼ − b*ⱼ| / sⱼ

Here mᵢₜⱼ is measurement j at step t of sequence i. We count j as maintained if Dⱼ ≤ 1e-5. A single excursion in any sequence eliminates that measure from the count. We score quantities which require an outcome only after the outcome is available.

### Controlling the input to a frozen LST

We trained a second LST in which each temporal layer is linear in its current input and nonlinear in the contents of its cache. Each head queries the cache using the last stored value and attends to three previous values and a zero vector. We append the new key and value after computing the output. The immediate effect of the returned output can now be calculated explicitly.

    zₜ = β(bₜ) ⊙ bₜ + α W hₜ₋₁ + uₜ
hₜ = A₂ A₁ zₜ + r(Cₜ₋₁)       ∂hₜ / ∂hₜ₋₁ = α A₂ A₁ W

Here W is the return matrix, α a learned scalar, A₁ and A₂ the two layer matrices, r the contribution of the caches and uₜ an additive correction. Freezing the weights fixes the indicated partial derivative. A change in the contents of either cache can affect later outputs.

We allow two adjustments, one to the encoded observation and one to the mixed input. We solve jointly for seven quantities available before the next observation arrives. These are variance, kurtosis, spatial spectral entropy, relative layer and gate changes, and the alignments of the drive with the current and previous outputs. We include a penalty for moving the predicted pose. For the combined residual f and the two adjustments collected in u, a damped least squares step is

    δu = −Aᵀ (A Aᵀ + λ I)⁻¹ f(u)       A = ∂f / ∂u

We evaluate candidate adjustments from the same incoming state in double precision. We then execute the selected command in single precision. Only this computation updates the delay line and caches. The readout uses the normalized output and its differences from the normalized outputs one and three steps earlier.

[Examine the 50 measures](../viewer/criticality.html)

## 5. Results

### Memory for direction

We simulated a probe orbiting a rotating black hole [17, 18] and imaged a luminous disk against a fixed star field [19]. The LST predicts the next image and the azimuth of the probe. One instrument measures the change in azimuth. We add a fixed bias per trajectory and independent noise per measurement, with standard deviations of 0.025 and 0.018 radians, respectively. A star tracker supplies an absolute direction initially and again after each revolution.

We partitioned whole trajectories before drawing clips. We trained the 1,600,965 parameters of the LST in section 3 on a GPU with seeds 101, 202 and 303. We used AdamW, a maximum learning rate of 0.0009 and batches of 16 sequences of length 20. We performed 120 burn-in updates, 3,200 updates with observed inputs and 440 updates in which the last four inputs were predictions. We applied the criticality penalty every 64 updates during task training.

We can measure the contribution of the delay line exactly in one respect. Rotate the initial position and momentum of a probe by 180° and supply both probes with the same measured changes in azimuth. Show the LST the first eight images from each probe and then turn off the cameras. We constructed 64 such pairs and verified that the last eight input vectors agreed within each pair immediately before the tracker supplied a new direction and again nine steps after it did so.

Any function of these eight vectors gives the same answer θ for both probes. For true azimuths φ and φ + π and shorter angular distance d,

    d(θ, φ) + d(θ, φ + π) = π

Hence the mean error for each pair is exactly 90°, regardless of the number of parameters in the function or the amount of training data.

![The model with no feedback reaches 90 degrees of error on the two matched observations. Its error drops sharply when the tracker supplies an absolute direction. The LST retains information about the direction after it leaves the attention window.](../viewer/data/geometry/lst_memory.svg)

*Figure 3. Mean absolute error in azimuth for 64 pairs of trajectories and three independent fits. At step zero both networks receive a new absolute direction from the star tracker. Nine steps later the measurement is outside the attention window of both networks.*

Immediately before the new reading the LST obtains 19.81° and the retrained Transformer without the return obtains 90.00° (figure 3). The latter actually does better when the tracker supplies the direction, 5.92° versus 14.93°. Nine steps later its error is again 90.00°. The LST obtains 21.02°.

Removing the return also removes the training correction. Retaining the return and omitting only the correction gives 17.96° before the reading and 20.72° nine steps later. The LST retains the earlier direction even when we omit the training correction.

We also retrained the LST with the delay line and task training intact, omitting burn-in and the periodic criticality penalty. The reduction in error with the criticality objectives was 0.62° (95% interval -0.48° to 1.65°) before the reading. Nine steps later the reduction was 1.63° (95% interval 0.28° to 2.93°). We averaged the differences over fits and resampled the 64 pairs 4,000 times. The intervals give the 2.5th and 97.5th percentiles for this exploratory comparison.

### Maintenance during inference

For the LST in section 4 we performed 960 additional training updates. Every eighth update included gradients from all 50 measures on a separate example. We also penalized deviations in 20 measures on every eight-state window. We froze the encoder, recurrent network and image predictor and fitted the tapped readout separately with and without input control. We selected the controller on development sequences from the first fit. The archived controller evaluations used one CPU thread.

We scored 6,960 predictions per fit on sequences with and without instrument readings, predicted inputs, rapid motion and changes in sampling rate. With fixed weights alone the LST maintained 29 measures. With input control it maintained 38, 30 and 30 for the three fits. On the 32 camera-only sequences mean angular error increased from 9.56° to 11.54°.

We allowed a second attempt whenever the largest scaled residual exceeded 4e-6, increasing the permitted correction by a factor of 1.5. We fixed this rule and generated 96 additional camera-only trajectories. Only 7 of 11,520 forecasts required a second attempt. For seed 202, retrying a single correction increased the number of measures maintained from 30 to 38. All three fits maintained the same 38 measures (table 1).

| Seed | Retries | Before | After | Error before | Error after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 101 | 0 | 38 | 38 | 11.2442° | 11.2442° |
| 202 | 1 | 30 | 38 | 11.1104° | 11.1296° |
| 303 | 6 | 30 | 38 | 13.0642° | 13.0641° |

*Table 1. For each fit we repeat the same 3,840 forecasts, allowing the controller to retry a correction. Columns 3 and 4 give the number of measures maintained out of 50. The last two columns give mean absolute error in azimuth.*

Would a different burn-in value help? For a measure ranging from L to H, the best possible constant is (L + H)/2 and its largest error is (H − L)/2. Even choosing a separate constant for each measure and fit after seeing all the forecasts recovers none of the remaining 12 measures.

We also compared two readouts of the same controlled LST. We required errors below 90° on both members of a pair at both matched times in all three fits. The post-burn readout succeeded on 29 of 64 pairs and the trained readout on 48. All 768,000 measurements of criticality were identical.

[Inspect the matched trajectories](../viewer/study.html)

## 6. Discussion

The two-bit example gives us a way of specifying what a recurrent network should generalize. The two readouts have identical training sets. Yet we can predict their answers to every remaining question from the way we connect them.

There are many ways of remembering a bit. In the 96-channel LST we can report the last instruction or the cumulative effect of every instruction since the first one. Changing the connections changes the computation. All 50 measures remain the same.

We can also ask which values to use for burn-in. Suppose we measure the distance the state moves at each step and the angle through which it turns. We have already specified how much its velocity changes. We used seven related measures of motion and activity to work out how many of their burn-in values we would have to change. For each of the three fits, we can keep five and choose the other two within the pilot ranges. The supplement shows how to construct arbitrarily long sequences of states satisfying all seven and why changing one value cannot suffice.

Which combinations of units remember the direction of the probe? To answer this question we would perturb a pair of states which give different bearings and follow the difference through the delay line, the attention caches and the controller. In section 2 we know exactly which combination to follow. Finding it in the trained LST would let us measure how close the memory used by the readout is to the edge of chaos.

## Data and code availability

The LST Flight Lab includes the movies, measured activations, ablations and results for each fit. The repository includes the PyTorch implementation, simulation, evaluations, Lean 4 proofs and weights for the 96-channel example.

### Acknowledgments

Development began with Google Antigravity. OpenAI Codex assisted with the implementation, simulations, formal proofs, analysis, reference preparation and writing. This preprint is a proofreading copy.

[Inspect the analyses and Lean proofs](../viewer/proofs.html)

## References

Working bibliography assembled with AI assistance for proofreading. Human verification is pending.

[1] Maass W, Natschläger T and Markram H 2002 Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations *Neural Comput.* **14** (11) 2531–2560 ([doi:10.1162/089976602760407955](https://doi.org/10.1162/089976602760407955))

[2] Legenstein R and Maass W 2007 Edge of chaos and prediction of computational performance for neural circuit models *Neural Netw.* **20** 323–334 ([doi:10.1016/j.neunet.2007.04.017](https://doi.org/10.1016/j.neunet.2007.04.017))

[3] Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez A N, Kaiser Ł and Polosukhin I 2017 Attention is All you Need *Adv. Neural Inf. Process. Syst.* **30** · [source](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)

[4] Mozer M C, Siddiqui S A, Sawyer D, Sanyal S and Liu R 2026 Recirculation [arXiv:2608.17981v3](https://arxiv.org/abs/2608.17981v3)

[5] Mingus B n.d. Liquid Criticality: Preventing the Autoregressive Collapse of Transformers in Continuous Chaotic Systems *Cognatory, LLC, research manuscript* · [source](https://brianmingus.com/papers/liquid-criticality.pdf)

[6] Dosovitskiy A, Beyer L, Kolesnikov A, Weissenborn D, Zhai X, Unterthiner T, Dehghani M, Minderer M, Heigold G, Gelly S, Uszkoreit J and Houlsby N 2021 An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale *9th Int. Conf. on Learning Representations* · [source](https://arxiv.org/abs/2010.11929v2)

[7] Wang F, Ren S, Zhang T, Neskovic P, Bhattad A, Xie C and Yuille A 2026 ViT-5: Vision Transformers for The Mid-2020s [arXiv:2602.08071v1](https://arxiv.org/abs/2602.08071v1)

[8] Yang C, Moon J H and Bhattad A 2026 ConvNets Beat Transformers in Parameter-Matched Looped Vision Models [arXiv:2612.37755v1](https://arxiv.org/abs/2612.37755v1)

[9] Su J, Ahmed M, Lu Y, Pan S, Bo W and Liu Y 2024 RoFormer: Enhanced transformer with Rotary Position Embedding *Neurocomputing* **568** 127063 ([doi:10.1016/j.neucom.2023.127063](https://doi.org/10.1016/j.neucom.2023.127063))

[10] Kim J, Lee B, Park C, Oh Y, Kim B, Yoo T, Shin S, Han D, Shin J and Yoo K M 2025 Peri-LN: Revisiting Normalization Layer in the Transformer Architecture *Proc. 42nd Int. Conf. on Machine Learning (PMLR)* **267** 30400–30436 · [source](https://proceedings.mlr.press/v267/kim25u.html)

[11] O'Reilly R C 1996 Biologically Plausible Error-Driven Learning Using Local Activation Differences: The Generalized Recirculation Algorithm *Neural Comput.* **8** 895–938 ([doi:10.1162/neco.1996.8.5.895](https://doi.org/10.1162/neco.1996.8.5.895))

[12] Cybenko G 1989 Approximation by superpositions of a sigmoidal function *Math. Control Signals Syst.* **2** (04) 303–314 ([doi:10.1007/BF02551274](https://doi.org/10.1007/BF02551274))

[13] Werbos P J 1990 Backpropagation through time: what it does and how to do it *Proc. IEEE* **78** (10) 1550–1560 ([doi:10.1109/5.58337](https://doi.org/10.1109/5.58337))

[14] O'Reilly R C 2001 Generalization in Interactive Networks: The Benefits of Inhibitory Competition and Hebbian Learning *Neural Comput.* **13** (06) 1199–1241 ([doi:10.1162/08997660152002834](https://doi.org/10.1162/08997660152002834))

[15] Gonon L and Ortega J-P 2021 Fading memory echo state networks are universal *Neural Netw.* **138** 10–13 ([doi:10.1016/j.neunet.2021.01.025](https://doi.org/10.1016/j.neunet.2021.01.025))

[16] Yu T, Kumar S, Gupta A, Levine S, Hausman K and Finn C 2020 Gradient Surgery for Multi-Task Learning *Adv. Neural Inf. Process. Syst.* **33** 5824–5836 · [source](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

[17] Kerr R P 1963 Gravitational Field of a Spinning Mass as an Example of Algebraically Special Metrics *Phys. Rev. Lett.* **11** 237–238 ([doi:10.1103/PhysRevLett.11.237](https://doi.org/10.1103/PhysRevLett.11.237))

[18] Bakun Z, Łukanty A, Untilova A, Cieślik A and Mach P 2025 Kerr geodesics in horizon-penetrating Kerr coordinates: description in terms of Weierstrass functions *Class. Quantum Grav.* **42** 015004 ([doi:10.1088/1361-6382/ad9797](https://doi.org/10.1088/1361-6382/ad9797))

[19] Wright E 2020 Deep Star Maps 2020 *NASA Scientific Visualization Studio, visualization 4851, 9 September* · [source](https://science.nasa.gov/svs/deep-star-maps-2020/)
