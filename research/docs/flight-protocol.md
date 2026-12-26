# Flight experiment protocol

Each prediction uses inputs through exposure t to estimate exposure t+1. All bank assignments are by independent trajectory seed. Chronological windows from a single trajectory stay in its split. The two directed film trajectories never enter training. The orbital and ordinary plunging cameras use a 72 degree field of view. The high-inclination family uses 91 degrees. The directed flight has a substantially finer time sampling than its training family.

## Development comparison

The first pass-count screen uses training seed 41, 32 burn-in steps and 1,200 supervised plus 160 short autoregressive updates, with minibatches of 12 clips of length 20. The encoder has either two conventional spatial blocks or six distinct ViT-5-style blocks with one, three or six passes through the middle. Every arm has the full liquid temporal trunk. Filenames p0, p1, p3 and p6 refer to these four schedules. All four start from scratch. The first decoder generates all RGB intensities from the temporal state.

The development criterion weights the short and whirling banks equally. In each bank, we average clean-camera and noisy-camera-with-gap errors. We report the arithmetic mean of three normalized errors for next-exposure RGB (MAE divided by 0.10), camera radius (percentage error divided by 10) and circular bearing (degrees divided by 25). These scales are approximate magnitudes from the one-pass pilot. Among runs within 3 percent of the lowest aggregate score, use the fewest block evaluations. This is an engineering choice on one training seed. Report each component separately, including comparison with holding the last observation. Tracker-aided and 12-step recursive results provide additional diagnostics.

The one-pass pilot already underperformed holding the last exposure in clean video. A second development stage tests learned image transport, a feature expansion and clean/noisy training mixture. Any decisions based on this stage use only the development banks. Absolute improvements between stages cannot isolate which component helped without matched controls.

## Independent evaluation

Test trials report errors per flight, aggregated across paired training seeds. Circular bearing error lies in [0,180] degrees. Radius error is the absolute relative error in Kerr radial coordinate, reported as a percentage. RGB errors are measured on the 64 by 32 raster in display space on a [0,1] scale. Detection compares estimated radius with the outer horizon computed from estimated spin. Missed events and false positives are reported separately. The observer clock is nonlinear in film time.

Clean inputs contain RGB and a validity bit. Noisy inputs have temporal and fixed-pattern sensor noise, randomly lost patches and 12 consecutive withheld images. The navigation mode adds an azimuth increment with bias and intermittent simulated tracker packets. They are independent synthetic instruments. The matched blind pairs rotate the entire orbit by pi. They have the same eight most recent inputs before reacquisition and again nine ticks after it. A predictor using only those eight inputs must average 90 degrees of absolute bearing error across each pair. An unrestricted attention mechanism or another form of memory can also solve this task.

In the 12-step autonomous test the only external observations are the first ten RGB exposures. Thereafter the network consumes its own predictions, without instrument packets. No post-hoc measurements, future frames or simulated states enter any network forecast. Ground truth labels are used for supervised training, offline diagnostics and scoring.
