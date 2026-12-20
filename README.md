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

A spin-1/2 sits in an unknown planar field `B`. A Ramsey sequence lets it precess for a time `T`, then a readout gives the probability `P` that it ended in the excited state. The sensor repeats this along six unit axes spread over a half-circle, with the whole set turned to a random orientation for each sample. The second pulse has phase `-π/2`, which puts zero field on the steepest part of the fringe:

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

Inside one fringe that inverse is already solved, so a tie on clean data is the expected result. Field MSE, the mean of `(ΔBx)² + (ΔBy)²` over 500 held-out samples, is `0.00191` for least squares and `0.00188` for both nets at 1000 training fields. That is the readout-noise floor. The fringe slope at zero field is `½V ≈ 0.41`, so `σ = 0.02` costs about `0.05` of field per axis, and six axes combine to an MSE near `0.0016`. The measured floor sits about 20% higher because the slope falls as `cos φ` away from zero field. Averaged over the 500 test fields with that slope, the Cramér-Rao bound for this readout is `0.00189`, 1% under the measured floor ([test](crates/clifford-nn/src/mag_eval.rs)).

Rotation is where the two nets separate. Equivariance error is the RMS gap between rotating an estimate and estimating on the rotated sensor. At 1000 training fields it is `0.00092` for Clifford and `0.00152` for flat. The classical inversion is at `6e-8`. Same field error. Clifford sits closer to the group action: a platform rotation `R` sends `B` to `R B`, and the geometric product obeys `R (a b) R̃ = (R a R̃)(R b R̃)`.

## What the layer multiplies

A usual layer stores `(vx, vy)` as two floats and mixes them with a matrix. Here each channel is one multivector, four coefficients `[s, e1, e2, e12]`: a scalar, a 2D vector, and a bivector (an oriented area in the plane). Grade is which of those pieces you are looking at.

The geometric product in Cl(2,0) uses `e1² = e2² = 1` and `e1 e2 = -e2 e1 = e12`. Multiply a scalar by a vector and you scale that vector. That is `(P - 1/2) * u`. A rotor is the even piece, scalar plus bivector. Sandwiching, `R x R̃`, rotates `x`. `R̃` is the reverse: the bivector flips sign.

`CliffordLinear` is one layer of that product. For each output channel it sums `geometric_product(input_j, weight_ij)`. Every weight is a full multivector, so one input-output pair carries four scalars. The backward pass is `gp_vjp`, the exact vector-Jacobian product of that bilinear map.

`CliffordMag` stacks two of those layers in the same shape as the n-body net in this repo. Each of the six axes is one node. The message reads the vector observation `v = (P - 1/2) u`, which already contains the product. Messages sum, so axis order drops out. The update reads the field from the vector grade. An extra constant channel lets that update learn an additive bias, which is where a hard-iron offset can land. Hidden width 8 is 68 scalar parameters. `FlatMag` is the same message, sum, and update on ordinary floats, matched at 70 parameters. Training is full-batch analytic SGD, learning rate `0.1`, 400 epochs.

Terms: [docs/00-glossary.md](docs/00-glossary.md). The same layer next to a matrix multiply: [docs/clifford-vs-usual.md](docs/clifford-vs-usual.md).

## Take the product away

Hand every model `v = (P - 1/2) u` and a single linear layer can finish the job. That is why Clifford and flat tie. `CliffordMagRaw` is given the pieces separately, `scalar(P - 1/2)` and `vector(u)`, and forms the observable with one geometric product. That product has no weights. The rest of the net is the same 68-parameter message and update. `FlatMlpMag` sees `[P - 1/2, u_x, u_y]` through a tanh hidden layer of 67 parameters and has to learn the bilinear map from labeled fields.

```mermaid
flowchart LR
  pieces["Raw pieces: P minus 1/2, and the axis u"]
  clifford["CliffordMagRaw: one unweighted geometric product"]
  mlp["FlatMlpMag: tanh MLP, 67 parameters"]
  cresult["Field MSE 0.00196 at 20 labels"]
  mresult["Field MSE 0.323 after 500 labels"]

  pieces --> clifford --> cresult
  pieces --> mlp --> mresult
```

Five seeds, 600 epochs. At 20 labeled fields Clifford is at `0.00196 ± 0.00004`. The MLP is at `0.432 ± 0.057`. After 500 fields Clifford is at `0.00188 ± 0.00001` and the MLP is still at `0.323 ± 0.002`. `0.32` is the error of a model that predicts a field near zero on this disk. The MLP never forms the product inside this budget. The sweep has no crossover. Saying the gap closes for larger `N` would be a prediction. A wider MLP, or an MLP that is allowed an explicit multiply, is a stronger baseline, and neither is in the sweep.

Equivariance follows the same split. At 20 fields Clifford is in `0.004` to `0.010`. The MLP is in `0.18` to `0.40`. At 500 fields Clifford is in `0.0002` to `0.002`. The MLP is still in `0.02` to `0.06`.

## Calibration, then shot noise

A real device has a bias, a gain, and a T2 you do not know exactly. Defect level `d` sets a hard-iron offset `h = (0.2 d, -0.15 d)`, a soft-iron diagonal `s = (1 + 0.3 d, 1 - 0.2 d)`, and `T2 = 5 (1 - 0.2 d)`. The naive least-squares fit still assumes an ideal sensor (`h = 0`, `s = 1`, `T2 = 5`). The oracle is told the true `(s, h)`.

| d | naive least squares | oracle | Clifford | flat |
|---:|---:|---:|---:|---:|
| 0.0 | 0.00191 | 0.00191 | 0.00188 | 0.00188 |
| 0.5 | 0.0221 | 0.00199 | 0.00611 | 0.00207 |
| 1.0 | 0.0761 | 0.00240 | 0.0171 | 0.00278 |

At `d = 1` the naive fit is about 40× the noise floor. The oracle is back near the floor, at `0.00240`. The flat net tracks it, at `0.00278`. Clifford beats the naive fit (`0.0171` against `0.0761`) and loses to flat by about 6×. The defect is a world-frame diagonal scale plus an offset. A rotor does not represent that map. A linear map on `v`, plus the constant channel, can absorb `s` and `h`. The flat net is that function class.

Gaussian `σ` is a convenience. A projective readout of `n` shots is a binomial count. Per axis, the slope is `dP/dB_proj = ½ V γ T cos φ`, the variance of the estimated probability is `P(1-P)/n`, and the Cramér-Rao bound is the trace of the inverse Fisher matrix summed over the six axes. The ratio that should travel is `rms / sqrt(CRB)`. A ratio near 1 means the estimator used the shots. A ratio of 0.5 would mean the Fisher matrix is wrong.

| shots | classical rms | Clifford rms | flat rms | sqrt(CRB) | classical / bound | Clifford / bound |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.192 | 0.169 | 0.169 | 0.182 | 1.056 | 0.929 |
| 128 | 0.0925 | 0.0898 | 0.0899 | 0.0910 | 1.016 | 0.987 |
| 512 | 0.0448 | 0.0449 | 0.0449 | 0.0454 | 0.986 | 0.988 |

Error scales as `1/sqrt(n)`. Sixteen times more shots, 32 to 512, cut rms by about four, from `0.192` to `0.045`. At 512 shots all three estimators sit on the bound. At 32 shots the nets are about 7% under the unbiased bound (ratio `0.929`). The Cramér-Rao statement is for unbiased estimators. A net trained on squared error shrinks toward the mean of the training disk, and that bias can beat the unbiased bound on MSE. It is not extra information in the likelihood. The classical inversion stays just above the bound, at `1.056`, which is the shape a correct Fisher matrix produces. Sensitivity in these units, `γ T sqrt(n)` times rms, sits between `1.01` and `1.09`. The shot count, the contrast, and the evolution time set it.

## What the numbers allow

1. On a known Ramsey likelihood, a Clifford net is an efficient function class for the inverse. Least squares already attains it.
2. When the inverse needs a scalar readout multiplied onto a direction, that product is one geometric product in Cl(2,0). A 67-parameter tanh MLP does not form it in 500 examples.
3. When the inverse needs a world-frame gain and bias removed, the flat net is the better function class.
4. Under binomial readout, both nets match the Cramér-Rao scaling. Sensitivity is set by `n`, `V`, and `T`.

The claim these runs refuse is that a Clifford network upgrades the sensor. In this regime, sensing is extracting `B` from shots, and that extraction is an arcsin and a 2×2 solve.

## The rest of the repo

The same stack trains a 2D gravitational n-body message passer, in [`crates/clifford-nn/src/nbody.rs`](crates/clifford-nn/src/nbody.rs) and [`crates/clifford-nn/src/models.rs`](crates/clifford-nn/src/models.rs). Particles carry a scalar mass and a vector position and velocity. On that task the flat net currently reports lower one-step and rollout error than the Clifford net. The algebra is the right function class when the sensor's own product is the missing step, which is the raw-readout experiment above. On this gravity task the flat message passer is the lower-error fit.

[`clifford-net`](crates/clifford-net/src/lib.rs) serializes a `CliffordLinear` with postcard and averages the coefficients across two nodes. That is a weight average. It does not change the layer.

## Run the magnetometer sweeps

```bash
cargo test
cargo run -p clifford-nn --release --bin train_magnetometer
cargo run -p clifford-nn --release --bin train_mag_misspec
cargo run -p clifford-nn --release --bin train_mag_efficiency
cargo run -p clifford-nn --release --bin train_mag_shots
```

`train_magnetometer` is the clean inversion and the equivariance check. `train_mag_misspec` is the defect table. `train_mag_efficiency` is the raw-product sweep. `train_mag_shots` is the binomial readout against the Cramér-Rao bound. CSVs land in `results/`. The protocol is specified in [docs/design/2026-10-17-clifford-magnetometer-stream-design.md](docs/design/2026-10-17-clifford-magnetometer-stream-design.md). An unsubmitted LaTeX recast of the note is in [docs/arxiv/](docs/arxiv/README.md).

## Limits

This is simulation. The repo has no NV-center, fluxgate, or SQUID log. Noise and T2 are part of the model. The sensor is an ideal planar vector magnetometer, so full rotation equivariance is a property of the simulator. A real NV-center has fixed crystal axes. You would pass those axes in as data, which this model already does, and you would stop treating the net as equivariant by construction. The operating point stays inside one fringe, exactly where a 2×2 solve is strong. The algebra is Cl(2,0). A 3D Bloch magnetometer is a later algebra, and rerunning the easy inverse in Cl(3,0) would reproduce the clean-data tie. The measurement that can still change the story is a wrapped-fringe, multi-`T` protocol, or a real vector-magnetometer log, through the same three estimators.
