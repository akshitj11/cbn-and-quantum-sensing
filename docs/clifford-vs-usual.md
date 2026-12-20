# Clifford network vs a usual network

## What stays the same

- You still have **parameters**, a **forward pass**, a **loss**, and **optimization**.
- You still stack **layers** and train on data.
- A distributed network still means **nodes**, **messages**, and **synchronized state**. That part does not depend on Clifford algebra.

## What changes

| Usual network | Clifford network |
|---------------|------------------|
| Features are a flat vector in ℝⁿ | Features are **multivectors** with typed grades: scalar, vector, bivector |
| Layer = matrix multiply + bias | Layer = **geometric product** with learned multivector weights, summed over input channels |
| A matrix entry scales one component into another | The product of two vectors gives their dot product (scalar) and wedge product (bivector) at once, and order matters |
| Rotation robustness has to come from data or augmentation | With even weights (scalar plus bivector) a layer commutes with rotation exactly. Vector parts in the weights break that, and they are also what lets a layer encode a fixed direction such as a sensor offset |
| One number per neuron | One **multivector** per channel, and each grade has a meaning |

## Intuition in one sentence

A usual net treats `(vx, vy)` as two unrelated floats. A Clifford net treats them as a **vector in an algebra** whose product encodes geometry (an area is a bivector), so a single operation can carry a rotation consistently.

## In this repo

- **Math:** `clifford-math` has the Cl(2,0) multivector, the geometric product and its VJP, rotors, and the sandwich product.
- **NN:** `clifford-nn` has `CliffordLinear` and `FlatLinear` with analytic backward passes, the Ramsey magnetometer simulator with its models and evaluation, and the 2D n-body stream.
- **Net:** `clifford-net` serializes layer weights with postcard and averages them across any number of nodes. The federated n-body run uses it with four shards.

[Clifford Neural Layers (Brandstetter et al.)](https://arxiv.org/abs/2209.04934) covers the full PDE and CNN story. This repo is a small CPU-only slice of it.
