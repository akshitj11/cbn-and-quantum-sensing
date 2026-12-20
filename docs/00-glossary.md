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
