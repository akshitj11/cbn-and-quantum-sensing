# Clifford neural layers and quantum sensing

[![CI](https://github.com/akshitj11/cbn-and-quantum-sensing/actions/workflows/ci.yml/badge.svg)](https://github.com/akshitj11/cbn-and-quantum-sensing/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Writeup](https://img.shields.io/badge/writeup-akshitjoshi.in-222222.svg)](https://www.akshitjoshi.in/technical-writeups/clifford-neural-layer-and-quantum-sensing)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](docs/arxiv/main.pdf)

A Clifford layer does not make a quantum sensor more sensitive. On a simulated planar Ramsey magnetometer it ties a least-squares inversion of the known likelihood, sits on the Cramér-Rao bound at 512 shots (`rms/√CRB ≈ 0.99`), and loses to a plain linear net by 6× on hard-iron and soft-iron calibration. It wins in one place: multiplying a readout onto the axis it was taken along. Handed the raw readout and axis separately, a 68-parameter Cl(2,0) net multiplies them with one fixed geometric product and reaches the noise floor (`field MSE ≈ 0.002`) from 20 labeled fields. A tanh MLP with 67 parameters has to learn that product, and after 500 fields it is still at `0.32`, the error of always predicting zero.

The sensor reports how strongly a magnetic field points along each of six directions, and a decoder turns those six numbers back into the field. With the sensor's physics known, a textbook formula already decodes about as well as the noise allows. When the decoder has to be learned from examples, a network built on the geometric product needs very few, because that product is the decoder's central step.

Everything runs on a CPU in plain Rust, with hand-written gradients for the geometric product and a seeded simulator. [`scripts/reproduce.sh`](scripts/reproduce.sh) rebuilds every number and figure below in about a minute. The [writeup](https://www.akshitjoshi.in/technical-writeups/clifford-neural-layer-and-quantum-sensing) tells the story, the [whitepaper](docs/clifford-magnetometer-whitepaper.md) has the full tables, and the [paper draft](docs/arxiv/main.pdf) is the same study in six pages.

## Results at a glance

| Setting | Metric | Clifford | Best other |
|---|---|---:|---|
| Clean readout, 1000 labeled fields | field MSE | 0.00188 | 0.00188 flat, 0.00191 least squares |
| Raw readout and axis, 20 labeled fields | field MSE | 0.00196 | 0.432 tanh MLP |
| Calibration defect at its largest, d = 1 | field MSE | 0.0171 | 0.00278 flat |
| Binomial readout, 512 shots per axis | rms / √CRB | 0.988 | 0.986 least squares |

Clifford wins one row of four, the one where the decoder has to multiply a readout onto its axis.

![Field MSE against training-set size on log axes: Clifford raw sits on the least-squares floor near 0.002 from 20 samples; the tanh MLP only falls from 0.43 to the always-predict-zero line at 0.32.](docs/figures/mag_efficiency.svg)

## The sensor

A spin-1/2 sits in an unknown planar field `B`. A Ramsey sequence lets it precess for a time `T`, then a readout gives the probability `P` that it ended in the excited state. The sensor repeats this along six unit axes spread over a half-circle, with the whole set turned to a random orientation for each sample. The second pulse has phase `−π/2`, which puts zero field on the steepest part of the fringe:

```
φ = γ T (B · u)
P = ½ (1 + V sin φ)
V = exp(−T / T2)
```

Defaults are `γ = 1`, `T = 1`, `T2 = 5`, so `V ≈ 0.82`, with Gaussian readout noise `σ = 0.02` on each probability. Fields are drawn uniformly in the disk `|B| ≤ 0.8`, which keeps `|φ| ≤ 0.8` rad, where `sin` is monotonic. The inverse is an arcsin per axis followed by a 2×2 least-squares solve.

```mermaid
flowchart LR
  B["Field B"] --> R["Ramsey readout along each axis"]
  U["Six axes, random orientation"] --> R
  R --> P["Six probabilities"]
  P --> LS["Least squares: arcsin, then a 2×2 solve"]
  P --> NN["Learned decoder: Clifford or flat"]
  U --> LS
  U --> NN
  LS --> E["Field estimate"]
  NN --> E
```

Inside one fringe that inverse is already solved, so a tie on clean data is the expected result. Field MSE, the mean of `(ΔBx)² + (ΔBy)²` over 500 held-out samples, is `0.00191` for least squares and `0.00188` for both nets at 1000 training fields. That is the readout-noise floor. The fringe slope at zero field is `½V ≈ 0.41`, so `σ = 0.02` costs about `0.05` of field per axis, and six axes combine to an MSE near `0.0016`. The measured floor sits about 20% higher because the slope falls as `cos φ` away from zero field. Averaged over the 500 test fields with that slope, the Cramér-Rao bound for this readout is `0.00189` ([test](crates/clifford-nn/src/mag_eval.rs)). Least squares sits 1% above it and the nets 1% below, both well inside the sampling noise of 500 test fields.

## What the layer computes

Each channel holds one multivector, four numbers `[s, e1, e2, e12]`: a scalar, a 2D vector, and a bivector, which stands for an oriented area in the plane. The geometric product uses `e1² = e2² = 1` and `e1 e2 = −e2 e1 = e12`. A scalar times a vector scales the vector, so `(P − ½) u` is a single product. A rotor `R = cos(θ/2) − sin(θ/2) e12` turns a multivector through the sandwich `R x R̃`, where `R̃` flips the sign of the bivector.

`CliffordLinear` sums `geometric_product(input_j, weight_ij)` over input channels, with a full multivector for every weight, and `gp_vjp` is its exact backward pass. `CliffordMag` stacks two of them in the message-passing shape of the n-body net in this repo:

```mermaid
flowchart LR
  subgraph axis["Each of the six axes, shared weights"]
    obs["Input: the vector (P − ½) u"] --> msg["Message layer: 1 → 8 multivector channels"]
  end
  msg --> sum["Sum over axes"]
  sum --> upd["Update layer: 9 → 1 channel"]
  one["Constant channel 1"] --> upd
  upd --> out["Field estimate: the vector part"]
```

The sum makes the estimate independent of axis order, and the constant channel lets the update add a fixed offset, which is where a hard-iron bias can go. Hidden width 8 gives 68 parameters. `FlatMag` is the same message, sum, and update on plain floats, with 70. `CliffordMagRaw`, used below, differs only in its input: it receives `scalar(P − ½)` and `vector(u)` and multiplies them with one unweighted geometric product. Training is full-batch SGD on analytic gradients, learning rate `0.1`, 400 epochs.

Rotating the sensor together with the field leaves the record unchanged, so the estimate should turn with the axes. A Clifford layer guarantees that exactly when every weight is even, scalar plus bivector, because even elements commute with rotors: `(R x R̃) w = R (x w) R̃`. A vector part in any weight breaks it. The default weights have one, and zeroing those parts in a fresh `CliffordMag` drops its equivariance error from `2e-2` to `2e-9` ([algebra test](crates/clifford-math/src/lib.rs), [model test](crates/clifford-nn/src/mag_eval.rs)). Trained nets keep vector parts. At 1000 fields their equivariance error, the RMS gap between rotating an estimate and estimating on rotated axes, is `0.00092` for Clifford against `0.00152` for flat and `6e-8` for least squares. Clifford sits closer to the symmetry with the same field error.

Every term is defined in the [glossary](docs/00-glossary.md), and [docs/clifford-vs-usual.md](docs/clifford-vs-usual.md) sets the layer beside a matrix multiply.

## Take the product away

Hand every model `(P − ½) u` and one linear layer finishes the job, which is why Clifford and flat tie. The second experiment hands over the pieces instead. `CliffordMagRaw` gets `scalar(P − ½)` and `vector(u)` and multiplies them with one geometric product that has no weights, then runs the same 68-parameter message and update. `FlatMlpMag` gets `[P − ½, u_x, u_y]` and has to learn the bilinear map through a tanh hidden layer, 67 parameters in all.

```mermaid
flowchart LR
  pieces["Raw pieces: P − ½ and the axis u"]
  pieces --> gp["CliffordMagRaw: fixed product (P − ½) u, then 68 trained parameters"]
  pieces --> mlp["FlatMlpMag: tanh MLP with 67 trained parameters, must learn the product"]
  gp --> c["Field MSE 0.00196 from 20 labels"]
  mlp --> m["Field MSE 0.323 after 500 labels"]
```

The Clifford side is told to multiply, so the sweep measures what that one built-in operation is worth in labeled data. With 20 fields it is already on the floor, `0.00196 ± 0.00004` over 5 seeds. The MLP is at `0.432 ± 0.057` and reaches only `0.323 ± 0.002` after 500. Fields uniform in a disk of radius 0.8 have `E|B|² = 0.32`, so that is the error of always predicting zero: the MLP never forms the product in this budget. The sweep has no crossover, and saying the gap closes at larger N would be a prediction. A wider MLP, or one given an explicit multiply, is a stronger baseline, and neither is in the sweep.

Equivariance splits the same way. At 20 fields Clifford is between `0.004` and `0.010` and the MLP between `0.18` and `0.40`. At 500 fields the ranges are `0.0002` to `0.002` and `0.02` to `0.06`.

<details>
<summary>Field MSE by training-set size, mean ± 1 sd over 5 seeds, 600 epochs</summary>

| labeled fields | Clifford raw | tanh MLP |
|---:|---:|---:|
| 20 | 0.00196 ± 0.00004 | 0.432 ± 0.057 |
| 50 | 0.00195 ± 0.00005 | 0.353 ± 0.022 |
| 100 | 0.00192 ± 0.00003 | 0.332 ± 0.006 |
| 500 | 0.00188 ± 0.00001 | 0.323 ± 0.002 |

</details>

## Calibration: the flat net wins

![Field MSE against defect level: naive least squares climbs to 0.076, Clifford to 0.017, while flat and oracle least squares stay near 0.002 to 0.003.](docs/figures/mag_misspec.svg)

A real device has a bias, a gain, and a T2 you do not know exactly. Defect level `d` sets a hard-iron offset `h = (0.2d, −0.15d)`, a soft-iron gain `s = (1 + 0.3d, 1 − 0.2d)`, and `T2 = 5(1 − 0.2d)`, applied as `B_eff = diag(s) B + h`. Naive least squares still assumes an ideal sensor with `T2 = 5`. The oracle knows `h`, `s`, and `T2`.

At `d = 1` the naive fit is 40× the noise floor, at `0.0761`. The oracle is back near the floor at `0.00240`, and the flat net tracks it at `0.00278`. Clifford beats the naive fit with `0.0171` and loses to flat by 6×.

The flat net is a general 2×2 linear map of the summed observations plus an offset, which is the form the first-order correction takes. The Clifford net can represent the same correction, but only indirectly. Through one geometric product a vector reaches the output vector by a scaled rotation, `v ↦ v (a + b e12)`, so the images of `e1` and `e2` stay orthogonal and equal in length ([test](crates/clifford-math/src/lib.rs)). An unequal soft-iron gain is not of that form, and the net has to build it from paths that pass through the scalar and bivector grades. The 6× gap is consistent with that handicap. This repo does not isolate the cause.

Equivariance stops being the right target here. A world-frame defect breaks the rotation symmetry of the record itself, and the oracle's equivariance error is `0.30` at `d = 1`.

<details>
<summary>Field MSE by defect level, nets averaged over 3 seeds</summary>

| d | naive least squares | oracle least squares | Clifford | flat |
|---:|---:|---:|---:|---:|
| 0.0 | 0.00191 | 0.00191 | 0.00188 | 0.00188 |
| 0.5 | 0.0221 | 0.00199 | 0.00611 | 0.00207 |
| 1.0 | 0.0761 | 0.00240 | 0.0171 | 0.00278 |

</details>

## Shot noise against the Cramér-Rao bound

![RMS field error against shots per axis on log axes: all three estimators fall as 1/√n along the dashed Cramér-Rao line, and the nets sit about 7% under it at 32 shots.](docs/figures/mag_shots.svg)

Gaussian `σ` is a convenience. A projective readout of `n` shots is a binomial count, so the estimated `P` has variance `P(1 − P)/n`. Each axis adds `(dP/dB)(dP/dB)ᵀ / Var(P)` to a 2×2 Fisher matrix, with slope `dP/dB = ½ V γ T cos φ · u`, and the bound on summed field MSE is the trace of its inverse. Averaged over the test fields, its square root is the dashed line. The number that should travel is `rms / √CRB`, and no unbiased estimator goes below 1.

Sixteen times the shots, 32 to 512, cut rms by about four for every estimator, to `0.045` at 512. At 128 and 512 shots all three sit within 2% of the bound, which is about the sampling noise of 500 test fields. At 32 shots least squares is 6% above it, at `1.056`, and the nets are 7% under, at `0.929`. The bound is for unbiased estimators. A net trained on squared error shrinks toward the middle of the training disk, and that bias can beat the bound on MSE without any extra information in the likelihood.

Multiplying rms by `γ T √n` takes out the shot count and the evolution time. What remains, `1.01` to `1.09` for least squares at every `n`, is set by the contrast, the fringe slope, and the six-axis geometry. The nets match that range from 128 shots up and read `0.96` at 32, which is the same shrinkage.

<details>
<summary>RMS field error and ratio to the bound, nets averaged over 3 seeds</summary>

| shots | least squares | Clifford | flat | √CRB | least squares / bound | Clifford / bound |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.192 | 0.169 | 0.169 | 0.182 | 1.056 | 0.929 |
| 128 | 0.0925 | 0.0898 | 0.0899 | 0.0910 | 1.016 | 0.987 |
| 512 | 0.0448 | 0.0449 | 0.0449 | 0.0454 | 0.986 | 0.988 |

</details>

## What the numbers allow

```mermaid
flowchart TD
  q{"What does the decoder have to add?"}
  q -->|nothing beyond the known model| ls["Least squares: on the noise floor and exactly equivariant"]
  q -->|a scalar readout times its axis| cl["Clifford layer: the product is built in, on the floor from 20 labels"]
  q -->|a world-frame gain and offset| fl["Flat linear layer: within 16% of the oracle"]
```

1. With a known Ramsey likelihood, least squares is already on the noise floor, and both nets only match it.
2. When the inverse needs a scalar readout multiplied onto a direction, that product is one geometric product in Cl(2,0). The 67-parameter tanh MLP in this sweep does not form it from 500 examples.
3. When the inverse needs a world-frame gain and offset removed, the flat net comes within 16% of the oracle, and Clifford is 6× worse than flat.
4. Under binomial readout every estimator follows the Cramér-Rao scaling. The nets go under the unbiased bound only by shrinking toward the training disk.

The claim these runs refuse is that a Clifford network upgrades the sensor. In this regime, sensing means getting `B` out of shots, and that takes an arcsin and a 2×2 solve.

## Beyond the magnetometer

The same stack trains a 2D gravitational n-body message passer. Four bodies each carry a scalar mass and a vector position and velocity, and the net predicts one leapfrog step ([`nbody.rs`](crates/clifford-nn/src/nbody.rs), [`models.rs`](crates/clifford-nn/src/models.rs)). The flat net wins every metric there, equivariance included.

| 1000 training samples, mean of 3 seeds | Clifford | flat |
|---|---:|---:|
| parameters | 184 | 182 |
| one-step MSE | 0.000704 | 0.000628 |
| equivariance error | 0.00845 | 0.00232 |
| RMS position error after a 10-step rollout | 0.137 | 0.0319 |

Every metric changes by less than 4% between 100 and 1000 training samples, so more data does not change the ranking. The algebra helped the magnetometer where its product was the decoder's missing step. On this gravity task the flat message passer is the better fit.

[`clifford-net`](crates/clifford-net/src/lib.rs) serializes a `CliffordLinear` with postcard and averages weights across nodes: two with `average_snapshots` and `federated_round`, any number with `average_many`. In `federated_nbody`, four nodes each train on a quarter of 800 samples for 5 local epochs, average, and repeat for 30 rounds. The merged model's one-step MSE is `0.00070767`, against `0.00070765` for one node trained on all 800 samples for the same 150 epochs, a 0.003% gap. That is a weight average, and it does not change the layer.

## Reproduce

```bash
scripts/reproduce.sh         # tests, the four magnetometer sweeps, the figures
scripts/reproduce.sh --all   # the same, plus the n-body sweep and the federated run
```

Every run is seeded, so a rerun gives the same CSVs apart from the timing columns. A Rust toolchain is all it needs: the figures are SVG files written by a binary in this repo, with no plotting library. Each binary also runs on its own with `cargo run --release -p <crate> --bin <name>`.

| binary | question | output | time |
|---|---|---|---:|
| `train_magnetometer` | clean readout: noise floor and equivariance | `results/magnetometer_sweep.csv` | 8 s |
| `train_mag_misspec` | calibration defects | `results/mag_misspec.csv` | 16 s |
| `train_mag_efficiency` | raw readout: labels needed to form the product | `results/mag_efficiency.csv` | 13 s |
| `train_mag_shots` | binomial readout against the Cramér-Rao bound | `results/mag_shots.csv` | 18 s |
| `plot_mag_results` | the three figures | `docs/figures/*.svg` | under 1 s |
| `train_nbody` | n-body, Clifford against flat | `results/nbody_sweep.csv` | 12 s |
| `federated_nbody` (in `clifford-net`) | federated against single-node training | printed | 3 s |

Times are from one release-build run. The protocol is specified in the [design note](docs/design/2026-10-17-clifford-magnetometer-stream-design.md), and [docs/arxiv/](docs/arxiv/README.md) holds an unsubmitted LaTeX recast of the study.

## Repository map

```text
crates/clifford-math/            Cl(2,0) multivectors, the geometric product, its gradient gp_vjp, rotors
crates/clifford-nn/src/
  lib.rs                         CliffordLinear, FlatLinear, and a rotation-flow toy task
  magnetometer.rs                Ramsey simulator with calibration defects and binomial shots
  mag_models.rs                  CliffordMag, FlatMag, CliffordMagRaw, FlatMlpMag, least squares
  mag_eval.rs                    training, field MSE, equivariance error, Cramér-Rao bound
  nbody.rs, models.rs, eval.rs   n-body simulator, its two nets, and their metrics
  bin/                           one binary per experiment, plus plot_mag_results
crates/clifford-net/             weight snapshots, federated averaging, federated_nbody
docs/                            glossary, whitepaper, paper draft, design notes, figures
results/                         sweep CSVs, generated and gitignored
scripts/reproduce.sh             every number and figure in one command
```

[docs/README.md](docs/README.md) gives a reading order for the documents.

## Limits

- Everything is simulated. The repo has no NV-center, fluxgate, or SQUID log, and the noise and T2 are part of the model.
- The sensor is an ideal planar vector magnetometer, so full rotation symmetry is a property of the simulator. A real NV center has fixed crystal axes. The models already take the axes as data, but a net for that device could not be treated as equivariant by construction.
- Every field stays inside one fringe, which is where an arcsin and a 2×2 solve are strongest. A wrapped-fringe or multi-`T` protocol, or a real vector-magnetometer log run through the same three estimators, could still change the conclusions.
- The algebra is Cl(2,0). A 3D Bloch-sphere magnetometer needs Cl(3,0), which this repo does not implement.
- The MLP baseline is small: one tanh layer, 67 parameters, 600 epochs. A wider MLP, or one given an explicit multiply, is a stronger baseline and is not in the sweep.
- A Clifford net restricted to even weights is exactly equivariant throughout training. None is trained here, so its field error, and whether the calibration gap survives the restriction, are unmeasured.
- Within each experiment both nets use the same learning rate and epoch count, and the sweeps do not vary either.

## Related work

On the network side, Brandstetter, van den Berg, Welling, and Gupta built Clifford layers for PDE modeling ([ICLR 2023, arXiv:2209.04934](https://arxiv.org/abs/2209.04934)), and Ruhe and coauthors developed Geometric Clifford Algebra Networks (ICML 2023) and Clifford group equivariant networks (NeurIPS 2023). Those works cover n-body systems, fluids, and Lorentz-equivariant particle physics. Learned decoders for magnetometers exist too: Meng et al. on vector atomic magnetometry ([Nature Communications 14, 6105, 2023](https://doi.org/10.1038/s41467-023-41676-x)) and Zhang et al. on NV centers (Physical Review A 110, 052417, 2024). The sensing background is Ramsey (1950), Taylor et al. and Maze et al. (2008), and the review by Degen, Reinhard, and Cappellaro (2017). Helstrom (1969) covers the estimation bounds, and Doran and Lasenby's *Geometric Algebra for Physicists* (2003) covers the algebra.

This repo puts the two sides on the same simulated shots: a Clifford layer, a Ramsey likelihood, a classical estimator, and a Cramér-Rao number. Full entries are in [docs/arxiv/refs.bib](docs/arxiv/refs.bib).

## Cite

[CITATION.cff](CITATION.cff) is the software citation. The narrative version is the [writeup](https://www.akshitjoshi.in/technical-writeups/clifford-neural-layer-and-quantum-sensing). The LaTeX draft in [docs/arxiv](docs/arxiv/README.md) is unsubmitted.
