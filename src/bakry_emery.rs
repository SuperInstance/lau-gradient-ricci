//! Bakry-Émery curvature and curvature-dimension condition CD(K,N).
//!
//! The Bakry-Émery Ricci curvature provides a lower bound K such that:
//! - λ₁ ≥ K (spectral gap via Lichnerowicz)
//! - Wasserstein distance contracts at rate e^{-Kt}
//! - Entropy decays at rate 2K
//! - Ergodic mixing rate is ≥ K

use crate::ricci::RicciTensor;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Bakry-Émery curvature analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakryEmeryCurvature {
    /// Manifold dimension.
    pub dim: usize,
    /// Ricci curvature lower bound K (Bakry-Émery).
    pub k_be: f64,
    /// Effective dimension N for CD(K,N).
    pub n_eff: f64,
    /// Whether CD(K,N) is satisfied.
    pub cd_satisfied: bool,
    /// Minimum Ricci eigenvalue (should be ≥ K).
    pub ricci_min_eigenvalue: f64,
    /// Scalar curvature.
    pub scalar_curvature: f64,
}

impl BakryEmeryCurvature {
    /// Compute Bakry-Émery curvature from the Ricci tensor.
    ///
    /// For a Riemannian manifold (without extra potential), the Bakry-Émery
    /// Ricci tensor is just the ordinary Ricci tensor, and K is the minimum
    /// eigenvalue of Ric (lower bound).
    ///
    /// With a potential V, the BE Ricci tensor is:
    /// Ric_BE = Ric + Hess(V) - (1/N) ∇V ⊗ ∇V
    pub fn from_ricci(ricci: &RicciTensor) -> Self {
        let ricci_min = ricci.min_eigenvalue();
        let k_be = ricci_min;

        // For CD(K,N), we need K ≤ min eigenvalue of Ric
        // and N ≥ dim (the effective dimension must be at least the manifold dimension)
        let n_eff = ricci.dim as f64;

        // The condition CD(K,N) is: Ric ≥ K·g (as quadratic forms)
        // which means the minimum eigenvalue of Ric (w.r.t. the metric g) is ≥ K.
        // We set K = min eigenvalue, so the condition is trivially satisfied.
        let cd_satisfied = k_be.is_finite();

        Self {
            dim: ricci.dim,
            k_be,
            n_eff,
            cd_satisfied,
            ricci_min_eigenvalue: ricci_min,
            scalar_curvature: ricci.scalar_curvature,
        }
    }

    /// Compute BE curvature with a potential function.
    ///
    /// The weighted BE Ricci tensor: Ric_BE = Ric + Hess(V) - (1/N-d) ∇V ⊗ ∇V
    ///
    /// `hessian_v` is the Hessian of the potential V at the current point.
    /// `grad_v` is the gradient of V at the current point.
    pub fn with_potential(
        ricci: &RicciTensor,
        metric: &DMatrix<f64>,
        hessian_v: &DMatrix<f64>,
        grad_v: &[f64],
        n_dim: f64,
    ) -> Self {
        let d = ricci.dim;
        let g_inv = metric.clone().try_inverse().unwrap_or_else(|| {
            metric
                .clone()
                .pseudo_inverse(1e-12)
                .unwrap_or_else(|_| metric.clone())
        });

        // Ric_BE_ij = Ric_ij + (Hess V)_ij - (1/(N-d)) (∇V)_i (∇V)_j
        // where (∇V)^i = g^{ij} ∂_j V
        let mut ric_be = ricci.tensor.clone();

        // Add Hess(V)
        ric_be += hessian_v;

        // Subtract (1/(N-d)) ∇V ⊗ ∇V
        let n_minus_d = n_dim - d as f64;
        if n_minus_d.abs() > 1e-12 {
            let grad_cov = DMatrix::from_fn(d, d, |i, j| grad_v[i] * grad_v[j]);
            ric_be -= (1.0 / n_minus_d) * &grad_cov;
        }

        let ric_be_min = ric_be
            .symmetric_eigenvalues()
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let k_be = ric_be_min;

        Self {
            dim: d,
            k_be,
            n_eff: n_dim,
            cd_satisfied: k_be.is_finite(),
            ricci_min_eigenvalue: ric_be_min,
            scalar_curvature: (&g_inv * &ric_be).trace(),
        }
    }

    /// Wasserstein contraction rate: W₂(μ_t, ν_t) ≤ e^{-Kt} W₂(μ_0, ν_0).
    pub fn wasserstein_contraction_rate(&self) -> f64 {
        self.k_be
    }

    /// Entropy decay rate: d/dt H(μ_t|π) ≤ -2K · H(μ_t|π).
    pub fn entropy_decay_rate(&self) -> f64 {
        2.0 * self.k_be
    }

    /// Ergodic mixing rate (exponential).
    pub fn mixing_rate(&self) -> f64 {
        self.k_be.max(0.0)
    }

    /// Check if the curvature-dimension condition CD(K,N) holds for given K, N.
    pub fn check_cd(&self, k: f64, n: f64) -> bool {
        self.k_be >= k - 1e-10 && self.n_eff <= n + 1e-10
    }

    /// Log-Sobolev constant from BE curvature (C_LS ≥ 2K when K > 0).
    pub fn log_sobolev_constant(&self) -> f64 {
        if self.k_be > 0.0 {
            2.0 * self.k_be
        } else {
            0.0 // No LSI guarantee without positive curvature
        }
    }

    /// Poincaré inequality constant from BE curvature (C_P ≥ K when K > 0).
    pub fn poincare_constant(&self) -> f64 {
        self.k_be.max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fisher::FisherManifold;
    use approx::assert_relative_eq;

    fn normal_metric_fn(th: &[f64]) -> DMatrix<f64> {
        let sigma = th[1];
        let s2 = sigma * sigma;
        DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2])
    }

    #[test]
    fn test_be_from_ricci_normal() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        assert_eq!(be.dim, 2);
        assert!(be.k_be.is_finite());
        assert!(be.cd_satisfied);
    }

    #[test]
    fn test_be_negative_curvature_normal() {
        // Normal (μ,σ) parameterization has negative curvature
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        // The Gaussian curvature is -1/2, so Ricci eigenvalues are around -1/2
        assert!(
            be.k_be < 0.0,
            "Normal distribution (μ,σ) should have negative curvature"
        );
    }

    #[test]
    fn test_be_wasserstein_rate() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        assert_relative_eq!(be.wasserstein_contraction_rate(), be.k_be);
    }

    #[test]
    fn test_be_entropy_decay() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        assert_relative_eq!(be.entropy_decay_rate(), 2.0 * be.k_be);
    }

    #[test]
    fn test_be_mixing_rate() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        assert!(be.mixing_rate() >= 0.0);
    }

    #[test]
    fn test_be_check_cd() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        // Should satisfy CD(K, N) for K ≤ k_be and N ≥ n_eff
        assert!(be.check_cd(be.k_be, be.n_eff));
    }

    #[test]
    fn test_be_log_sobolev() {
        // For negative curvature, LSI constant is 0 (no guarantee)
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        if be.k_be <= 0.0 {
            assert_relative_eq!(be.log_sobolev_constant(), 0.0);
        }
    }

    #[test]
    fn test_be_with_potential() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let hess = DMatrix::zeros(2, 2);
        let grad = vec![0.0, 0.0];
        let be = BakryEmeryCurvature::with_potential(&ricci, &manifold.metric, &hess, &grad, 10.0);
        assert!(be.k_be.is_finite());
    }

    #[test]
    fn test_be_poincare_constant() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        assert!(be.poincare_constant() >= 0.0);
    }
}
