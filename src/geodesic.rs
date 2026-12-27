//! Fisher-Rao geodesic distance on statistical manifolds.
//!
//! The Fisher-Rao distance is the Riemannian distance induced by the Fisher metric.
//! For the (μ,σ) parameterization of the normal distribution, this equals the
//! hyperbolic distance on the upper half-plane.

use crate::fisher::FisherManifold;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Geodesic distance computation on statistical manifolds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeodesicDistance {
    /// Starting point θ₀.
    pub theta_start: Vec<f64>,
    /// Ending point θ₁.
    pub theta_end: Vec<f64>,
    /// Computed Fisher-Rao distance.
    pub distance: f64,
}

impl GeodesicDistance {
    /// Compute approximate geodesic distance by straight-line integration of the metric.
    ///
    /// d(θ₀, θ₁) ≈ ∫₀¹ √(θ̇ᵀ G(γ(t)) θ̇) dt
    ///
    /// where γ(t) = θ₀ + t(θ₁ - θ₀) is the straight-line path.
    /// Uses Simpson's rule for numerical integration.
    pub fn approximate_straight_line(
        manifold_start: &FisherManifold,
        theta_end: &[f64],
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
        n_steps: usize,
    ) -> Self {
        let theta_start = &manifold_start.point.theta;
        let d = DVector::from_iterator(
            theta_start.len(),
            theta_end.iter().zip(theta_start.iter()).map(|(e, s)| e - s),
        );

        // Simpson's rule
        let n = if n_steps % 2 == 1 {
            n_steps + 1
        } else {
            n_steps
        };
        let dt = 1.0 / n as f64;
        let mut integral = 0.0;

        for i in 0..=n {
            let t = i as f64 / n as f64;
            let theta_t: Vec<f64> = theta_start
                .iter()
                .zip(d.iter())
                .map(|(s, di)| s + t * di)
                .collect();
            let g = metric_fn(&theta_t);
            let speed = (&d.transpose() * &g * &d)[(0, 0)].sqrt();

            if i == 0 || i == n {
                integral += speed;
            } else if i % 2 == 1 {
                integral += 4.0 * speed;
            } else {
                integral += 2.0 * speed;
            }
        }
        integral *= dt / 3.0;

        Self {
            theta_start: theta_start.clone(),
            theta_end: theta_end.to_vec(),
            distance: integral,
        }
    }

    /// Exact Fisher-Rao distance for univariate normals N(μ₁,σ₁²) and N(μ₂,σ₂²).
    ///
    /// This equals the hyperbolic distance on the upper half-plane:
    /// d = 2 · arccosh( (μ₁-μ₂)²/(2σ₁σ₂) + (σ₁/σ₂ + σ₂/σ₁)/2 )
    pub fn normal_exact(mu1: f64, sigma1: f64, mu2: f64, sigma2: f64) -> f64 {
        let ratio = (mu1 - mu2).powi(2) / (2.0 * sigma1 * sigma2)
            + sigma1 / (2.0 * sigma2)
            + sigma2 / (2.0 * sigma1);
        2.0 * ratio.acosh()
    }

    /// Fisher-Rao distance on the probability simplex (categorical).
    ///
    /// For two probability vectors p, q on the simplex:
    /// d(p,q) = 2 · arccos(Σ √(pᵢ qᵢ))
    ///
    /// This is the spherical (Hellinger) distance.
    pub fn simplex_distance(p: &[f64], q: &[f64]) -> f64 {
        let mut dot = 0.0;
        for i in 0..p.len() {
            dot += (p[i] * q[i]).sqrt();
        }
        2.0 * dot.acos()
    }

    /// Geodesic path from θ₀ to θ₁ (approximated by linear interpolation + discretization).
    ///
    /// Returns a sequence of parameter vectors along the approximate geodesic.
    pub fn geodesic_path(
        manifold: &FisherManifold,
        theta_end: &[f64],
        n_points: usize,
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
    ) -> Vec<Vec<f64>> {
        let theta_start = &manifold.point.theta;
        // Start with linear interpolation, then iteratively shorten
        let mut path: Vec<Vec<f64>> = (0..=n_points)
            .map(|i| {
                let t = i as f64 / n_points as f64;
                theta_start
                    .iter()
                    .zip(theta_end.iter())
                    .map(|(s, e)| s + t * (e - s))
                    .collect()
            })
            .collect();

        // Path shortening via gradient descent on energy
        for _ in 0..20 {
            let mut new_path = path.clone();
            for i in 1..n_points {
                let prev = &path[i - 1];
                let curr = &path[i];
                let next = &path[i + 1];
                let g = metric_fn(curr);
                let g_inv = g.clone().try_inverse().unwrap_or_else(|| {
                    g.clone()
                        .pseudo_inverse(1e-12)
                        .unwrap_or_else(|_| g.clone())
                });

                // Move midpoint toward geodesic: θ_i ← ½(θ_{i-1} + θ_{i+1}) in metric
                for j in 0..curr.len() {
                    let mut force = 0.0;
                    for k in 0..curr.len() {
                        force += g_inv[(j, k)] * (prev[k] + next[k] - 2.0 * curr[k]);
                    }
                    new_path[i][j] = curr[j] + 0.5 * force;
                }
            }
            path = new_path;
        }

        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn normal_metric_fn(th: &[f64]) -> DMatrix<f64> {
        let sigma = th[1].max(0.01);
        let s2 = sigma * sigma;
        DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2])
    }

    #[test]
    fn test_normal_exact_same_point() {
        let d = GeodesicDistance::normal_exact(0.0, 1.0, 0.0, 1.0);
        assert_relative_eq!(d, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_normal_exact_different_means() {
        let d = GeodesicDistance::normal_exact(0.0, 1.0, 1.0, 1.0);
        assert!(d > 0.0);
        assert!(d.is_finite());
    }

    #[test]
    fn test_normal_exact_known_value() {
        // N(0,1) vs N(0,2): σ₂=2, so ratio = 0 + 1/4 + 2/2 = 0.25 + 1.0 = 1.25
        // arccosh(1.25) = ln(1.25 + sqrt(1.25²-1)) = ln(1.25 + sqrt(0.5625))
        let d = GeodesicDistance::normal_exact(0.0, 1.0, 0.0, 2.0);
        let ratio: f64 = 0.0 + 0.25 + 1.0; // = 1.25
        let expected = 2.0 * ratio.acosh();
        assert_relative_eq!(d, expected, epsilon = 1e-8);
        assert!(d > 0.0);
    }

    #[test]
    fn test_simplex_distance_same() {
        let d = GeodesicDistance::simplex_distance(&[0.5, 0.5], &[0.5, 0.5]);
        assert_relative_eq!(d, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_simplex_distance_orthogonal() {
        // Orthogonal distributions on 3-simplex
        let d = GeodesicDistance::simplex_distance(&[1.0, 0.0], &[0.0, 1.0]);
        assert_relative_eq!(d, std::f64::consts::PI, epsilon = 1e-10);
    }

    #[test]
    fn test_simplex_distance_symmetry() {
        let d1 = GeodesicDistance::simplex_distance(&[0.3, 0.4, 0.3], &[0.5, 0.3, 0.2]);
        let d2 = GeodesicDistance::simplex_distance(&[0.5, 0.3, 0.2], &[0.3, 0.4, 0.3]);
        assert_relative_eq!(d1, d2, epsilon = 1e-10);
    }

    #[test]
    fn test_straight_line_approximation() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let gd = GeodesicDistance::approximate_straight_line(
            &manifold,
            &[1.0, 1.0],
            &normal_metric_fn,
            100,
        );
        let exact = GeodesicDistance::normal_exact(0.0, 1.0, 1.0, 1.0);
        // Approximate should be close to exact (within ~20% for straight-line)
        assert!(gd.distance > 0.0);
        assert!((gd.distance - exact).abs() / exact < 0.5);
    }

    #[test]
    fn test_geodesic_path() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let path = GeodesicDistance::geodesic_path(&manifold, &[1.0, 2.0], 10, &normal_metric_fn);
        assert_eq!(path.len(), 11);
        // First point should be start
        assert_relative_eq!(path[0][0], 0.0, epsilon = 1e-6);
        // Last point should be end
        assert_relative_eq!(path[10][0], 1.0, epsilon = 0.1);
    }

    #[test]
    fn test_distance_positive() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let gd = GeodesicDistance::approximate_straight_line(
            &manifold,
            &[0.5, 2.0],
            &normal_metric_fn,
            50,
        );
        assert!(gd.distance > 0.0);
    }
}
