# Liquid State Transformer

[Preprint PDF](output/pdf/Liquid_State_Transformer.pdf) · [Mathematical results](formal/Results.md) · [Lean verification](formal/README.md#verification) · [References](docs/references.md)

The Liquid State Transformer (LST) returns a hidden layer's previous output to that same layer. Each update combines the current observation with the delayed output, applies two short attention windows and advances the stored state. An image passes through 32 patches, four registers and six spatial attention blocks before the temporal update. The Python package retains the import path `lrt` for compatibility with the recorded experiments.

The central question is which information remains usable after the recent inputs cease to distinguish two histories. A simulated orbit supplies an example. Two probes have the same recent observations and opposite bearings. Their two errors must average 90° for any deterministic predictor restricted to those observations. The [preprint](docs/probe.md) describes the architecture, ablations and measurements.

## Inspect the evidence

* [Vision encoder](viewer/data/geometry/lst_vision.svg) and [state update](viewer/data/geometry/lst_state.svg) show actual saved activations. The source of the interactive figures is in `viewer/`.
* [Recurrence and approximation](formal/README.md) distinguishes exact hidden feedback, approximation over a finite sequence, differentiation through time and local learning rules.
* [Criticality](docs/criticality.md) defines the scale and tolerance used to compare each measurement with its post-burn value. The audit checks all 50 measurements, including those excluded from an exploratory objective.
* [Controller trials](docs/controller-evaluation.md) describes the independent camera test, six other conditions and the matched readout comparison. Across 32,400 measured positions, 30 diagnostics stayed within tolerance of the respective burn values, 29 stayed inside the pilot ranges and 26 met both tests.
* [Choosing repeatable burn-in values](formal/Results.md#how-many-targets-have-to-change) considers seven measurements over sliding windows. In each fit, five targets can be kept while choosing two others inside the pilot ranges. The [rational checks](scripts/window_certificate.py) concern the equations. The [two GPU trials](docs/controller-evaluation.md#seven-overlapping-measurements) remain prospective.
* [A 96-channel construction](formal/Results.md#can-a-memory-retain-a-cue-and-accept-new-data-at-a-fixed-operating-point) holds a cue while accepting arbitrary bits. A numerical check covers all 50 formulas on 16,384 possible windows. The example uses the pilot intervals by design. The trained camera results are reported separately.
* [Recovery of the delayed state](formal/Results.md#fresh-errors-on-every-hidden-return) covers independent integer errors on all 96 stored channels, three delayed means and the new input at every step. The modified circuit recovers five grid units of error. Six can erase the pulse.
* [Readout margins](formal/Bearing.lean) show how much angular error the paired decision tolerates. The data audit compares all 384 verdict pairs with the input to Lean. These reuse 64 pairs across three fits and two measurement times.

## Verify the research record

Run the commands in this directory. The numerical audit requires Python 3.11 or newer and NumPy. It reads the recorded arrays, checks the PDF's input manifest, figures, citation records, controller measurements, angle decisions and proof bundle, and never loads a model. It does not require CUDA. The Lean sources use Lean 4.8.0 with its core library. Node.js runs the dependency-free interaction tests.

```sh
python -m pip install "numpy>=1.26"
python scripts/verify_research.py
python scripts/window_certificate.py
python formal/verify.py
node tests/reader.cjs viewer
```

To rebuild the preprint, provide Tectonic on the executable path and the Python figure dependencies. Update the proof records first when changing a theorem.

```sh
python -m pip install matplotlib pypdf pypdfium2
python formal/verify.py --record
python scripts/build_proofs.py
python scripts/build_manuscript.py
python scripts/verify_research.py
```

## Flight Lab

The complete [Flight Lab](https://mingusb.github.io/LST-v2/) is in the repository’s [docs directory](../docs/). To view it locally, serve the export over HTTP from the `research/` directory using the commands below. The site uses relative URLs and supports repositories served below a URL prefix. The film player compares simulated and inferred frames at a shared time. The paper page includes an interactive patch, head and channel inspector. The proof page lets you write new bits, change one of the four memory weights and inspect the Lean source for each theorem.

```sh
python scripts/build_site.py --out ../docs --verify
python -m http.server 8000 --bind 127.0.0.1 --directory ../docs
```

Open [Flight Lab](http://127.0.0.1:8000/) locally. The source directory `viewer/` alone omits the large media, trajectory banks and seek frames. The release manifest in `experiments/packed/` records the byte length and SHA-256 hash of each deployed asset.

## New experiments

The [flight protocol](docs/flight-protocol.md) and [calibration protocol](docs/maintenance-protocol.md) describe data preparation and fitting. The audit snapshot includes the measurements needed above and the full-model checkpoint used to make the figures. A new training run or an end-to-end replay needs the original or regenerated trajectory banks and companion checkpoints. The [upstream simulator notice](src/lrt/_vendor/bhsim/UPSTREAM.md) identifies the vendored code. The source sky textures are not part of this snapshot.

Use a CUDA-enabled PyTorch environment for new model experiments. Install the project from this directory with `python -m pip install -e ".[flight,test]"`. The hardware measurements in the preprint refer to the archived protocols. Proposed changes to the training objectives or controller require their own development and confirmation runs.
