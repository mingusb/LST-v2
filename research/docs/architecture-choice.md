# Which vision transformer fits the probe?

The camera produces 64 by 32 RGB samples at each model tick. The decision is how much computation to spend on each exposure before handing it to a recurrent model. The comparison holds the temporal model, telemetry interface, and prediction heads fixed. A held-out flight is the unit of evaluation.

## The ViT in the supplied paper

[Yang, Moon and Bhattad, December 22, 2026, Table 2 and Section 4.1.1](https://arxiv.org/pdf/2612.37755#page=5) compare loop schedules at fixed parameter count. Their strongest transformer has six independent ViT-5 blocks. It applies the entry and exit blocks once each and repeats the same four interior blocks six times. The 11.40M-parameter model uses width 384, six heads, four registers, and 16-pixel square patches. Reported ImageNet-1K top-1 scores for middle-only repetition are 78.90% at three passes and 79.50% at six. Repeating all six blocks six times reached 73.19%. These are classification results on 224-pixel crops.

The original [ViT-5](https://arxiv.org/abs/2602.08071) appeared in February. Its design combines absolute positions, 2D rotary positions, register tokens, LayerScale, RMS-normalized queries and keys, bias-free QKV projections and GELU. The December paper supplied the repetition schedule.

Our adaptation uses width 48, three heads, four registers and eight-pixel square patches. The resulting 4 by 8 patch grid gives the encoder 32 image tokens. A learned readout preserves their spatial order when mapping them to one temporal token. These weights are learned from scratch. The original image classification checkpoint is not used. A two-block spatial transformer provides a lower-cost reference.

## Other November and December work

A dated arXiv title search for vision transformers, visual backbones, vision encoders, ViT and video transformers returned 85 records, including tangential matches. I screened their titles, then checked abstracts and the most relevant methods. This is a targeted review through December 26, 2026. Preprint submission dates do not establish peer review.

- [CausalViT, December 7](https://arxiv.org/abs/2612.11463), offers the closest streaming architecture. It combines free attention within a frame with causal processing across frames, a bounded recent window and persistent state. Its reported long-video results concern video understanding. The LST supplies our temporal dynamics.
- [LoopSight, November 21](https://arxiv.org/abs/2611.28575), separates an evolving computation state from a gated prediction memory across repeated passes. Its main evidence concerns visual reasoning. Its iteration axis differs from elapsed flight time.
- [Active Vision Transformers, November 29](https://arxiv.org/abs/2611.39952), adapts pretrained features using foveated sampling and persistent spatial memory. It is relevant to a future high-resolution sensor with power constraints.
- [ViViViT, November 10](https://arxiv.org/abs/2611.14617), separates within-frame attention from evolution across frames for scientific reconstruction. Its application is cosmological lightcones.

None of these comparisons ranks models on blind, one-step-ahead Kerr flight prediction. We measure that directly. For a sequence of repeated middle passes, the number of distinct blocks stays fixed while the computation rises. The number of executed blocks is 2 + 4 times the pass count.

## What happened on these movies

The first screen used a direct RGB head. The second screen added a learned motion update, local feature expansion and clean-camera augmentation. Both screens used seed 41 and equal supervised update counts. The combined score is defined in [the evaluation protocol](flight-protocol.md). Lower is better.

| Encoder | Executed spatial blocks | Direct decoder | With motion |
| --- | ---: | ---: | ---: |
| Two-block ViT | 2 | 0.9863 | 0.8003 |
| ViT-5, one middle pass | 6 | 0.9876 | **0.7230** |
| ViT-5, three middle passes | 14 | 0.9767 | 0.7448 |
| ViT-5, six middle passes | 26 | **0.9729** | 0.7262 |

The cheaper two-block encoder met the initial 3 percent tolerance. The motion screen selected the six-block ViT-5 with one middle pass. The small separation from six passes does not establish a significant accuracy difference. Model selection used no test trajectories. Fixed training schedules do not give each encoder an equal compute budget. The three ViT-5 models have the same 1,600,965 trainable parameters in the motion screen.

The 64 × 32 frame token stream is the global context. The native branch keeps the original exposures, estimates motion using a coarse-to-fine network conditioned on that token stream and applies learned corrections at the detector resolution. The independent high-resolution camera reconstruction uses the neural pose estimate and a fixed Kerr ray tracer. It adds fine detail from the known synthetic scene and must be labeled separately from the neural image prediction.
