# Glossary

Short definitions for the terms the README, the whitepaper, and the code use.

## Algebra

- **Cl(2,0)**: the geometric algebra of the Euclidean plane, built on two basis vectors with e1² = e2² = 1.
- **Grade**: the degree of a basis element. The scalar is grade 0, the vectors e1 and e2 are grade 1, and the bivector e12 is grade 2.
- **Multivector**: a sum of grades. `Multivector2` stores four coefficients `[s, e1, e2, e12]`.
- **Geometric product (GP)**: the one product of the algebra. For two vectors it is the dot product (a scalar) plus the wedge product (a bivector), so order matters: e1 e2 = e12 = −e2 e1.
- **Bivector**: the grade-2 part, e12. It stands for an oriented area in the plane and squares to −1.
- **Even part**: the scalar plus the bivector. Even elements multiply like complex numbers, so they commute with each other and with every rotor.
- **Reverse**: `x̃` flips the sign of the bivector and leaves the other grades alone.
- **Rotor**: a unit even element `R = cos(θ/2) − sin(θ/2) e12` (`rotor_from_angle`). The sandwich `R x R̃` turns the vector part of `x` counter-clockwise by θ and leaves the scalar and bivector unchanged.
- **Clifford linear layer**: for each output channel, the sum over input channels of `GP(input_j, weight_ij)`, with one learned multivector weight per pair (`CliffordLinear`). It is exactly rotation-equivariant when every weight is even. A vector part in any weight breaks that.
- **VJP**: vector-Jacobian product, the backward pass of one operation. `gp_vjp` returns the gradients of a geometric product with respect to both operands.

## Sensing

- **Ramsey sequence**: a π/2 pulse, free precession for a time T, a second π/2 pulse, then a readout of the excited-state probability P. The simulator sets the second pulse's phase to −π/2, which puts the operating point on the steepest part of the fringe: P = ½(1 + V sin φ).
- **Phase**: φ_k = γT(B · u_k), the angle the spin accumulates from the field component along axis u_k.
- **γ**: the gyromagnetic constant, which converts field into precession rate. The simulator uses γ = 1 and T = 1, so field and phase share units.
- **Fringe**: P as a function of φ. Fields are drawn uniformly in the disk |B| ≤ 0.8, so |φ| ≤ 0.8 rad and sin φ stays monotonic. Every record has one inverse.
- **T2 and contrast**: T2 is the coherence time. Decoherence during T scales the fringe by V = exp(−T/T2), which is 0.82 at the default T2 = 5.
- **Readout noise**: the default noise model, Gaussian noise with σ = 0.02 added to each probability.
- **Shot noise**: the alternative model. P is estimated from n projective shots as a binomial count divided by n, with variance P(1 − P)/n.
- **Hard-iron and soft-iron**: sensor defects applied to the field before projection, B_eff = diag(s) B + h. Hard-iron is the offset h and soft-iron is the per-axis gain s. In this simulator both act along the world axes and stay fixed across samples.
- **Naive and oracle fits**: the classical least-squares estimator (`ClassicalEstimator`) under two beliefs. The naive fit assumes h = 0, s = (1, 1), and the nominal T2 = 5. The oracle knows the true h, s, and T2.

## Metrics

- **Field MSE**: the mean of (ΔBx)² + (ΔBy)² over 500 held-out samples. The two components are summed, not averaged.
- **RMS field error**: the square root of the field MSE.
- **Noise floor**: the field MSE least squares reaches on the default protocol (Gaussian readout, no defect), 0.00191. It is set by σ, V, the field range, and the six axes, not by the model.
- **Equivariance error**: the RMS gap between rotating a model's estimate and estimating on a rotated apparatus, averaged over the held-out set and four angles (0.4, 1.2, 2.5, and 4.0 rad). Zero means the estimate turns exactly with the sensor.
- **Fisher information**: F = Σ_k (∂P_k/∂B)(∂P_k/∂B)ᵀ / Var(P_k), a 2×2 matrix measuring how much one record says about B.
- **Cramér-Rao bound (CRB)**: tr(F⁻¹), the smallest field MSE an unbiased estimator can reach from a given number of shots.
- **rms/√CRB**: RMS field error divided by the square root of the bound. Near 1 means the estimator uses the information in the shots. An unbiased estimator sits below 1 only by sampling scatter on a finite test set. A biased one, such as a net that shrinks its estimates toward the centre of the training disk, can sit lower.
- **Sensitivity**: γT√n · rms, the RMS error rescaled by the shot count so runs at different n share one axis. Lower is better. An efficient estimator holds it constant as n grows.
