//! Cl(2,0) Euclidean geometric algebra: multivectors `a + b*e1 + c*e2 + d*e12`.
//!
//! The product of the two basis vectors is the unit bivector. Order matters,
//! and the bivector squares to -1:
//!
//! ```
//! use clifford_math::{geometric_product, Multivector2};
//!
//! let e1 = Multivector2::vector(1.0, 0.0);
//! let e2 = Multivector2::vector(0.0, 1.0);
//! let e12 = geometric_product(e1, e2);
//! assert_eq!(e12, Multivector2::bivector(1.0));
//! assert_eq!(geometric_product(e2, e1), Multivector2::bivector(-1.0));
//! assert_eq!(geometric_product(e12, e12), Multivector2::scalar(-1.0));
//! ```
//!
//! A rotor turns a vector through the sandwich product R x R̃:
//!
//! ```
//! use clifford_math::{rotor_from_angle, sandwich, Multivector2};
//!
//! let quarter_turn = rotor_from_angle(std::f32::consts::FRAC_PI_2);
//! let (x, y) = sandwich(quarter_turn, Multivector2::vector(1.0, 0.0)).vector_part();
//! assert!(x.abs() < 1e-6);
//! assert!((y - 1.0).abs() < 1e-6);
//! ```

use std::ops::{Add, Mul, Neg, Sub};

/// Basis order: scalar, e1, e2, e12.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Multivector2 {
    pub s: f32,
    pub e1: f32,
    pub e2: f32,
    pub e12: f32,
}

impl Multivector2 {
    pub const ZERO: Self = Self {
        s: 0.0,
        e1: 0.0,
        e2: 0.0,
        e12: 0.0,
    };

    pub const ONE: Self = Self {
        s: 1.0,
        e1: 0.0,
        e2: 0.0,
        e12: 0.0,
    };

    pub fn scalar(s: f32) -> Self {
        Self {
            s,
            e1: 0.0,
            e2: 0.0,
            e12: 0.0,
        }
    }

    pub fn vector(x: f32, y: f32) -> Self {
        Self {
            s: 0.0,
            e1: x,
            e2: y,
            e12: 0.0,
        }
    }

    pub fn bivector(xy: f32) -> Self {
        Self {
            s: 0.0,
            e1: 0.0,
            e2: 0.0,
            e12: xy,
        }
    }

    pub fn from_scalar_vector(scalar: f32, vx: f32, vy: f32) -> Self {
        Self {
            s: scalar,
            e1: vx,
            e2: vy,
            e12: 0.0,
        }
    }

    /// Reverse: sign flip on bivector (and trivectors if any).
    pub fn reverse(self) -> Self {
        Self {
            s: self.s,
            e1: self.e1,
            e2: self.e2,
            e12: -self.e12,
        }
    }

    pub fn norm_sq(self) -> f32 {
        self.s * self.s + self.e1 * self.e1 + self.e2 * self.e2 + self.e12 * self.e12
    }

    pub fn norm(self) -> f32 {
        self.norm_sq().sqrt()
    }

    pub fn vector_part(self) -> (f32, f32) {
        (self.e1, self.e2)
    }

    pub fn as_coeffs(self) -> [f32; 4] {
        [self.s, self.e1, self.e2, self.e12]
    }

    pub fn from_coeffs(c: [f32; 4]) -> Self {
        Self {
            s: c[0],
            e1: c[1],
            e2: c[2],
            e12: c[3],
        }
    }
}

impl Add for Multivector2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            s: self.s + rhs.s,
            e1: self.e1 + rhs.e1,
            e2: self.e2 + rhs.e2,
            e12: self.e12 + rhs.e12,
        }
    }
}

impl Sub for Multivector2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Neg for Multivector2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            s: -self.s,
            e1: -self.e1,
            e2: -self.e2,
            e12: -self.e12,
        }
    }
}

impl Mul<f32> for Multivector2 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self {
            s: self.s * rhs,
            e1: self.e1 * rhs,
            e2: self.e2 * rhs,
            e12: self.e12 * rhs,
        }
    }
}

/// Geometric product in Cl(2,0): e1² = e2² = 1, e1 e2 = -e2 e1 = e12.
pub fn geometric_product(a: Multivector2, b: Multivector2) -> Multivector2 {
    let (a0, a1, a2, a12) = (a.s, a.e1, a.e2, a.e12);
    let (b0, b1, b2, b12) = (b.s, b.e1, b.e2, b.e12);

    Multivector2 {
        s: a0 * b0 + a1 * b1 + a2 * b2 - a12 * b12,
        e1: a0 * b1 + a1 * b0 + a12 * b2 - a2 * b12,
        e2: a0 * b2 + a2 * b0 + a1 * b12 - a12 * b1,
        e12: a0 * b12 + a12 * b0 + a1 * b2 - a2 * b1,
    }
}

/// Vector-Jacobian product for the geometric product in Cl(2,0).
///
/// Given `c = geometric_product(a, b)` and an upstream gradient `grad = dL/dc`
/// (as a multivector of the four component derivatives), returns
/// `(dL/da, dL/db)`. The geometric product is bilinear, so each operand's
/// gradient is a fixed linear map of the other operand and the upstream grad.
pub fn gp_vjp(
    a: Multivector2,
    b: Multivector2,
    grad: Multivector2,
) -> (Multivector2, Multivector2) {
    let (a0, a1, a2, a12) = (a.s, a.e1, a.e2, a.e12);
    let (b0, b1, b2, b12) = (b.s, b.e1, b.e2, b.e12);
    let (gs, g1, g2, g12) = (grad.s, grad.e1, grad.e2, grad.e12);

    let grad_a = Multivector2 {
        s: gs * b0 + g1 * b1 + g2 * b2 + g12 * b12,
        e1: gs * b1 + g1 * b0 + g2 * b12 + g12 * b2,
        e2: gs * b2 - g1 * b12 + g2 * b0 - g12 * b1,
        e12: -gs * b12 + g1 * b2 - g2 * b1 + g12 * b0,
    };

    let grad_b = Multivector2 {
        s: gs * a0 + g1 * a1 + g2 * a2 + g12 * a12,
        e1: gs * a1 + g1 * a0 - g2 * a12 - g12 * a2,
        e2: gs * a2 + g1 * a12 + g2 * a0 + g12 * a1,
        e12: -gs * a12 - g1 * a2 + g2 * a1 + g12 * a0,
    };

    (grad_a, grad_b)
}

/// Unit rotor from angle θ: cos(θ/2) - sin(θ/2) e12. Under the sandwich
/// R x R̃ it turns vectors counter-clockwise by θ in the e1-e2 plane.
pub fn rotor_from_angle(theta: f32) -> Multivector2 {
    let half = theta * 0.5;
    Multivector2 {
        s: half.cos(),
        e1: 0.0,
        e2: 0.0,
        e12: -half.sin(),
    }
}

/// Sandwich product R x R̃ for rotors (even subalgebra).
pub fn sandwich(rotor: Multivector2, x: Multivector2) -> Multivector2 {
    geometric_product(geometric_product(rotor, x), rotor.reverse())
}

/// Rotate a 2D vector (x, y) by angle θ using a rotor.
pub fn rotate_vector2(vx: f32, vy: f32, theta: f32) -> (f32, f32) {
    let r = rotor_from_angle(theta);
    let v = Multivector2::vector(vx, vy);
    let out = sandwich(r, v);
    (out.e1, out.e2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn lesson_basis_anticommute() {
        let e1 = Multivector2::vector(1.0, 0.0);
        let e2 = Multivector2::vector(0.0, 1.0);
        let gp = geometric_product(e1, e2);
        assert_relative_eq!(gp.e12, 1.0);
        assert_relative_eq!(geometric_product(e2, e1).e12, -1.0);
    }

    #[test]
    fn lesson_rotor_preserves_vector_norm() {
        let r = rotor_from_angle(0.7);
        let v = Multivector2::vector(3.0, 4.0);
        let rotated = sandwich(r, v);
        assert_relative_eq!(rotated.norm(), v.norm(), epsilon = 1e-5);
    }

    #[test]
    fn lesson_rotor_matches_matrix_rotation() {
        let theta = 1.2;
        let (rx, ry) = rotate_vector2(1.0, 0.0, theta);
        assert_relative_eq!(rx, theta.cos(), epsilon = 1e-5);
        assert_relative_eq!(ry, theta.sin(), epsilon = 1e-5);
    }

    #[test]
    fn lesson_even_weights_commute_with_rotation() {
        // Scalar + bivector weights commute with every rotor, so a product with
        // such a weight rotates with its input: (R x R~) w = R (x w) R~.
        let r = rotor_from_angle(0.9);
        let x = Multivector2::from_coeffs([0.4, -1.2, 0.7, 0.3]);
        let even = Multivector2::from_coeffs([0.8, 0.0, 0.0, -0.5]);
        let lhs = geometric_product(sandwich(r, x), even);
        let rhs = sandwich(r, geometric_product(x, even));
        for (a, b) in lhs.as_coeffs().iter().zip(rhs.as_coeffs().iter()) {
            assert_relative_eq!(*a, *b, epsilon = 1e-5);
        }

        // A vector part in the weight breaks it.
        let odd = Multivector2::from_coeffs([0.8, 0.6, 0.0, -0.5]);
        let lhs = geometric_product(sandwich(r, x), odd);
        let rhs = sandwich(r, geometric_product(x, odd));
        let gap: f32 = lhs
            .as_coeffs()
            .iter()
            .zip(rhs.as_coeffs().iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(gap > 0.1, "gap={gap}");
    }

    #[test]
    fn lesson_vector_path_is_scaled_rotation() {
        // Vector in, vector out through one product: only the weight's scalar
        // and bivector reach the output vector, so the map is v -> v (s + b e12),
        // a rotation scaled by sqrt(s^2 + b^2). A diagonal gain diag(g1, g2)
        // with g1 != g2 is not of this form.
        let m = Multivector2::from_coeffs([1.3, -0.8, 0.5, 0.6]);
        let v = Multivector2::vector(0.7, -0.4);
        let (x, y) = geometric_product(v, m).vector_part();
        assert_relative_eq!(x, m.s * v.e1 - m.e12 * v.e2, epsilon = 1e-6);
        assert_relative_eq!(y, m.s * v.e2 + m.e12 * v.e1, epsilon = 1e-6);
        assert_relative_eq!(x, 1.15, epsilon = 1e-5);
        assert_relative_eq!(y, -0.10, epsilon = 1e-5);

        // The images of e1 and e2 have equal length and stay orthogonal.
        let (ax, ay) = geometric_product(Multivector2::vector(1.0, 0.0), m).vector_part();
        let (bx, by) = geometric_product(Multivector2::vector(0.0, 1.0), m).vector_part();
        let scale = (m.s * m.s + m.e12 * m.e12).sqrt();
        assert_relative_eq!((ax * ax + ay * ay).sqrt(), scale, epsilon = 1e-6);
        assert_relative_eq!((bx * bx + by * by).sqrt(), scale, epsilon = 1e-6);
        assert_relative_eq!(ax * bx + ay * by, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn gp_vjp_matches_finite_difference() {
        let a = Multivector2::from_coeffs([0.3, -1.1, 0.7, 0.4]);
        let b = Multivector2::from_coeffs([-0.2, 0.9, 1.3, -0.6]);
        // Arbitrary upstream gradient on the output components.
        let grad = Multivector2::from_coeffs([0.5, -0.3, 0.8, 0.1]);
        let (grad_a, grad_b) = gp_vjp(a, b, grad);

        let eps = 1e-4;
        // Scalar loss L = <grad, GP(a,b)> (component-wise dot).
        let loss = |a: Multivector2, b: Multivector2| -> f32 {
            let c = geometric_product(a, b);
            let g = grad.as_coeffs();
            let cc = c.as_coeffs();
            (0..4).map(|i| g[i] * cc[i]).sum()
        };

        for k in 0..4 {
            let mut ap = a.as_coeffs();
            let mut am = a.as_coeffs();
            ap[k] += eps;
            am[k] -= eps;
            let fd = (loss(Multivector2::from_coeffs(ap), b)
                - loss(Multivector2::from_coeffs(am), b))
                / (2.0 * eps);
            assert_relative_eq!(grad_a.as_coeffs()[k], fd, epsilon = 1e-3);

            let mut bp = b.as_coeffs();
            let mut bm = b.as_coeffs();
            bp[k] += eps;
            bm[k] -= eps;
            let fd = (loss(a, Multivector2::from_coeffs(bp))
                - loss(a, Multivector2::from_coeffs(bm)))
                / (2.0 * eps);
            assert_relative_eq!(grad_b.as_coeffs()[k], fd, epsilon = 1e-3);
        }
    }

    #[test]
    fn geometric_product_associative() {
        let a = Multivector2::from_scalar_vector(1.0, 2.0, -1.0);
        let b = Multivector2::from_coeffs([0.5, 1.0, 0.0, 0.3]);
        let c = Multivector2::vector(1.0, 1.0);
        let left = geometric_product(geometric_product(a, b), c);
        let right = geometric_product(a, geometric_product(b, c));
        for i in 0..4 {
            assert_relative_eq!(left.as_coeffs()[i], right.as_coeffs()[i], epsilon = 1e-4);
        }
    }
}
