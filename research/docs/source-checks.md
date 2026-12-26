# Source checks for the proofreader

Each entry identifies the source of one idea or input. The performance numbers in this study come from the local runs. A citation to the method does not establish our results.

The checks below were prepared with AI assistance on 26 December 2026. Independent human review is pending. The linked papers and records allow the reader to check each attribution. The manuscript draft uses the same numbering as the [reference list](references.md).

## [1] Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations

**Source**  [Maass W, Natschläger T and Markram H (2002)](https://igi-web.tugraz.at/PDF/130.pdf) · [Version of record](https://doi.org/10.1162/089976602760407955)

**Where to check**  Sections 8–9, pp. 2547–2549, and figure 8, pp. 2550–2551

Maass, Natschläger and Markram relate extrageneralization to the inductive bias of the liquid circuit. The discussion of figure 8 illustrates the idea in one experiment. This paper motivates the design. It predates the Liquid State Transformer and does not evaluate its 50 criticality metrics.

## [2] Edge of chaos and prediction of computational performance for neural circuit models

**Source**  [Legenstein R and Maass W (2007)](https://igi-web.tugraz.at/people/maass/PDF/166.pdf) · [Version of record](https://doi.org/10.1016/j.neunet.2007.04.017)

**Where to check**  Sections 3 and 5, figure 3 and theorem 5.1, pp. 326–328

Legenstein and Maass characterise the edge of chaos by the response to a small perturbation under common input. They compare the transition with task performance and bound the capacity of binary linear readouts using state-matrix rank. Their experiments concern neural circuit models. The numerical operating point of the LST requires a separate test.

## [3] Attention is All you Need

**Source**  [Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez A N, Kaiser Ł and Polosukhin I (2017)](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)

**Where to check**  Section 3.2, multi-head attention

Scaled dot-product attention provides the underlying token interaction. The proceedings BibTeX leaves the page field empty. The record is linked directly.

## [4] Recirculation

**Source**  [Mozer M C, Siddiqui S A, Sawyer D, Sanyal S and Liu R (2026)](https://arxiv.org/abs/2608.17981v3)

**Where to check**  Pages 3–4, source and destination layers

Delayed mixing of deep activations into shallower layers motivates the one-step feedback path. Their inference-time method motivated a related trainable gate. It supplies no accuracy estimate for this model or these movies.

## [5] Liquid Criticality: Preventing the Autoregressive Collapse of Transformers in Continuous Chaotic Systems

**Source**  [Mingus B (n.d.)](https://brianmingus.com/papers/liquid-criticality.pdf)

**Where to check**  Collection cover, abstract and methods

The project started with criticality burn-in, an Euler update and multi-step prediction on Lorenz-96. The source describes 16 constraints. The later 50-row implementation is a separate development. The cover gives September 2026 as the date it was added to the collection. The underlying manuscript is explicitly undated.

## [6] An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

**Source**  [Dosovitskiy A, Beyer L, Kolesnikov A, Weissenborn D, Zhai X, Unterthiner T, Dehghani M, Minderer M, Heigold G, Gelly S, Uszkoreit J and Houlsby N (2021)](https://arxiv.org/abs/2010.11929v2)

**Where to check**  ICLR camera-ready version, section 3.1

Images can be represented by patch embeddings and processed with a transformer. The onboard model uses a smaller grid, different patch size and a learned readout.

## [7] ViT-5: Vision Transformers for The Mid-2020s

**Source**  [Wang F, Ren S, Zhang T, Neskovic P, Bhattad A, Xie C and Yuille A (2026)](https://arxiv.org/abs/2602.08071v1)

**Where to check**  Tables 1–4 and design discussion

The ViT-5 design informed the normalization, position encodings and register tokens. The probe uses adapted sizes and random initialization. Its weights are trained on synthetic flights.

## [8] ConvNets Beat Transformers in Parameter-Matched Looped Vision Models

**Source**  [Yang C, Moon J H and Bhattad A (2026)](https://arxiv.org/abs/2612.37755v1)

**Where to check**  Table 2 and section 4.1.1 on page 5, plus configuration details in the appendix

The transformer comparator uses six blocks with optional repeats of the four middle blocks. At six passes the reported classification scores are 79.50% for middle-only repeats and 73.19% for the whole stack. This paper supplied the candidate schedules. The one-pass decision came from the project’s development flights. ImageNet accuracy is not a flight prediction result.

## [9] RoFormer: Enhanced transformer with Rotary Position Embedding

**Source**  [Su J, Ahmed M, Lu Y, Pan S, Bo W and Liu Y (2024)](https://arxiv.org/abs/2104.09864v5) · [Version of record](https://doi.org/10.1016/j.neucom.2023.127063)

**Where to check**  Rotary position embedding construction

Rotating query and key pairs encodes relative positions in the temporal attention layers. Author order and spelling follow the journal record, which differs from the preprint.

## [10] Peri-LN: Revisiting Normalization Layer in the Transformer Architecture

**Source**  [Kim J, Lee B, Park C, Oh Y, Kim B, Yoo T, Shin S, Han D, Shin J and Yoo K M (2025)](https://proceedings.mlr.press/v267/kim25u.html)

**Where to check**  Abstract and architecture comparison

Normalization around sublayers motivates the Peri-LN configuration. Its effect on this regression task needs its own ablation.

## [11] Biologically Plausible Error-Driven Learning Using Local Activation Differences: The Generalized Recirculation Algorithm

**Source**  [O'Reilly R C (1996)](https://randalloreilly.com/papers/OReilly96.pdf) · [Version of record](https://doi.org/10.1162/neco.1996.8.5.895)

**Where to check**  Abstract and the discussion of plus and minus phases

Bidirectional settling and activation differences motivate a training-only auxiliary loss. The present implementation uses automatic differentiation and a symmetry penalty. The biological learning rule is not reproduced in full.

## [12] Approximation by superpositions of a sigmoidal function

**Source**  [Cybenko G (1989)](https://aaclab.mit.edu/material/handouts/universalapproximation-1989.pdf) · [Version of record](https://doi.org/10.1007/BF02551274)

**Where to check**  Theorem 2, uniform approximation on the unit cube

Finite superpositions using a continuous sigmoidal activation uniformly approximate continuous scalar functions on a compact cube. Finite output vectors can be obtained by combining the coordinate approximations. The theorem concerns the existence of approximants. The finite-horizon and self-connection arguments require separate conditions, given in the Lean supplement.

## [13] Backpropagation through time: what it does and how to do it

**Source**  [Werbos P J (1990)](https://gwern.net/doc/ai/nn/rnn/1990-werbos.pdf) · [Version of record](https://doi.org/10.1109/5.58337)

**Where to check**  Ordered derivatives, pp. 1552–1553, and application to time-dependent systems

The backward recursion accumulates the contributions of repeated uses of a parameter on a time-unrolled computation. The derivative result assumes a fully unrolled graph and consistent local derivatives. Truncation changes the calculation.

## [14] Generalization in Interactive Networks: The Benefits of Inhibitory Competition and Hebbian Learning

**Source**  [O'Reilly R C (2001)](https://ccnlab.org/papers/OReilly01.pdf) · [Version of record](https://doi.org/10.1162/08997660152002834)

**Where to check**  Appendix A.4–A.6, pp. 1234–1236, equations A.8, A.9, A.13 and A.14

The classic Leabra update combines a bounded activation-product difference with a Hebbian contribution. The quadratic objective in the preprint is a derivation from these equations. Activities for both phases are held constant during each gradient step on the local objective. Later XCAL variants use other equations.

## [15] Fading memory echo state networks are universal

**Source**  [Gonon L and Ortega J-P (2021)](https://arxiv.org/pdf/2010.12047) · [Version of record](https://doi.org/10.1016/j.neunet.2021.01.025)

**Where to check**  Theorem 2.1, p. 2 of the authors’ manuscript

A family of echo state networks with a bounded nonconstant Lipschitz activation can approximate causal time-invariant fading-memory filters on bounded input histories. The approximants have the echo state and fading memory properties. This is a theorem about a family of networks. The shift register in the Lean supplement is an explicit finite-memory construction with a separate readout.

## [16] Gradient Surgery for Multi-Task Learning

**Source**  [Yu T, Kumar S, Gupta A, Levine S, Hausman K and Finn C (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

**Where to check**  Algorithm 1, page 4 of the proceedings PDF

Projecting conflicting gradients motivates the multi-objective optimizer used in burn-in. The bottleneck formulation, choice of diagnostics and interval penalty are project-specific.

## [17] Gravitational Field of a Spinning Mass as an Example of Algebraically Special Metrics

**Source**  [Kerr R P (1963)](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.11.237) · [Version of record](https://doi.org/10.1103/PhysRevLett.11.237)

**Where to check**  Original solution, pages 237–238

Source of the rotating vacuum spacetime adopted for this experiment. The accretion disk, observer, optics and network are additional modeling choices.

## [18] Kerr geodesics in horizon-penetrating Kerr coordinates: description in terms of Weierstrass functions

**Source**  [Bakun Z, Łukanty A, Untilova A, Cieślik A and Mach P (2025)](https://arxiv.org/abs/2409.03722v2) · [Version of record](https://doi.org/10.1088/1361-6382/ad9797)

**Where to check**  Preprint equations (4)–(5) and Mino parameterization

Regular Kerr coordinates and separated geodesic dynamics provide a basis for integration through the outer horizon. The volume is dated 2025. The article appeared online in December 2024. Our code uses numerical integration.

## [19] Deep Star Maps 2020

**Source**  [Wright E (2020)](https://science.nasa.gov/svs/deep-star-maps-2020/)

**Where to check**  Galactic map downloads, credits and datasets

The Galactic 16K OpenEXR panorama supplies background starlight, with a fixed rotation and local tone mapping. The neural tracker packets are synthetic. Their descriptors do not come from matching stars in this map.
