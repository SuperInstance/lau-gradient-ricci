//! Spectral gap from curvature via Lichnerowicz comparison.
//!
//! λ₁ ≥ K · (N/(N-1))  (Lichnerowicz bound for CD(K,N) with N > 1)
//! λ₁ ≥ K              (Bakry-Émery bound for general K)

use crate::bakry_emery::BakryEmeryCurvature;
use serde::{Deserialize, Serialize};

/// Spectral gap analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralGap {
    /// Bakry-Émery curvature K.
    pub k_be: f64,
    /// Effective dimension N.
    pub n_eff: f64,
    /// Lower bound on λ₁ from Lichnerowicz.
    pub lambda_1_lichnerowicz: f64,
    /// Lower bound on λ₁ from Bakry-Émery.
    pub lambda_1_be: f64,
    /// Log-Sobolev constant.
    pub log_sobolev: f64,
    /// Poincaré constant.
    pub poincare: f64,
}

impl SpectralGap {
    /// Compute spectral gap bounds from Bakry-Émery curvature.
    pub fn from_bakry_emery(be: &BakryEmeryCurvature) -> Self {
        let k = be.k_be;
        let n = be.n_eff;

        // Lichnerowicz: λ₁ ≥ K · N/(N-1) for N > 1
        let lambda_lich = if n > 1.0 && k > 0.0 {
            k * n / (n - 1.0)
        } else if k > 0.0 {
            k // 1D case
        } else {
            0.0 // No positive bound when K ≤ 0
        };

        // Bakry-Émery: λ₁ ≥ K (always holds)
        let lambda_be = k.max(0.0);

        Self {
            k_be: k,
            n_eff: n,
            lambda_1_lichnerowicz: lambda_lich,
            lambda_1_be: lambda_be,
            log_sobolev: be.log_sobolev_constant(),
            poincare: be.poincare_constant(),
        }
    }

    /// Best known lower bound on λ₁.
    pub fn best_lower_bound(&self) -> f64 {
        self.lambda_1_lichnerowicz.max(self.lambda_1_be)
    }

    /// Convergence rate estimate from spectral gap.
    ///
    /// For Langevin diffusion on the manifold:
    /// ||μ_t - π||_TV ≤ C · e^{-λ₁ t}
    pub fn convergence_rate(&self) -> f64 {
        self.best_lower_bound()
    }

    /// Half-life of convergence.
    pub fn convergence_half_life(&self) -> f64 {
        let lambda = self.best_lower_bound();
        if lambda > 1e-12 {
            (2.0_f64).ln() / lambda
        } else {
            f64::INFINITY
        }
    }

    /// Time to reach ε-accuracy in total variation.
    pub fn time_to_accuracy(&self, epsilon: f64) -> f64 {
        let lambda = self.best_lower_bound();
        if lambda > 1e-12 && epsilon > 0.0 && epsilon < 1.0 {
            -(epsilon.ln()) / lambda
        } else {
            f64::INFINITY
        }
    }

    /// Wasserstein mixing time: W₂(μ_t, π) ≤ ε.
    /// Rate is e^{-Kt}, so t ≥ -ln(ε)/K.
    pub fn wasserstein_mixing_time(&self, epsilon: f64) -> f64 {
        if self.k_be > 1e-12 && epsilon > 0.0 {
            -(epsilon.ln()) / self.k_be
        } else {
            f64::INFINITY
        }
    }

    /// Summary of spectral properties.
    pub fn summary(&self) -> String {
        format!(
            "Spectral Gap Analysis:\n  K_BE = {:.6}\n  N_eff = {:.2}\n  λ₁ (Lichnerowicz) ≥ {:.6}\n  λ₁ (Bakry-Émery) ≥ {:.6}\n  Best bound: {:.6}\n  Convergence half-life: {:.4}\n  Log-Sobolev: {:.6}\n  Poincaré: {:.6}",
            self.k_be, self.n_eff, self.lambda_1_lichnerowicz,
            self.lambda_1_be, self.best_lower_bound(),
            self.convergence_half_life(),
            self.log_sobolev, self.poincare
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fisher::FisherManifold;
    use crate::ricci::RicciTensor;
    use approx::assert_relative_eq;
    use nalgebra::DMatrix;

    fn normal_metric_fn(th: &[f64]) -> DMatrix<f64> {
        let sigma = th[1];
        let s2 = sigma * sigma;
        DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2])
    }

    #[test]
    fn test_spectral_gap_construction() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        let sg = SpectralGap::from_bakry_emery(&be);
        assert!(sg.lambda_1_be.is_finite());
        assert!(sg.lambda_1_lichnerowicz.is_finite());
    }

    #[test]
    fn test_lichnerowicz_positive_k() {
        // Manually create a BE curvature with positive K
        let be = BakryEmeryCurvature {
            dim: 3,
            k_be: 2.0,
            n_eff: 3.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 2.0,
            scalar_curvature: 6.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        // Lichnerowicz: λ₁ ≥ K · N/(N-1) = 2.0 * 3/2 = 3.0
        assert_relative_eq!(sg.lambda_1_lichnerowicz, 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_lichnerowicz_negative_k() {
        let be = BakryEmeryCurvature {
            dim: 2,
            k_be: -1.0,
            n_eff: 2.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: -1.0,
            scalar_curvature: -2.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        assert_relative_eq!(sg.lambda_1_lichnerowicz, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_convergence_half_life() {
        let be = BakryEmeryCurvature {
            dim: 2,
            k_be: 1.0,
            n_eff: 2.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 1.0,
            scalar_curvature: 2.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        assert!(sg.convergence_half_life().is_finite());
        assert!(sg.convergence_half_life() > 0.0);
    }

    #[test]
    fn test_time_to_accuracy() {
        let be = BakryEmeryCurvature {
            dim: 2,
            k_be: 1.0,
            n_eff: 2.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 1.0,
            scalar_curvature: 2.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        let t = sg.time_to_accuracy(0.01);
        assert!(t.is_finite());
        assert!(t > 0.0);
    }

    #[test]
    fn test_wasserstein_mixing_time() {
        let be = BakryEmeryCurvature {
            dim: 2,
            k_be: 0.5,
            n_eff: 2.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 0.5,
            scalar_curvature: 1.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        let t = sg.wasserstein_mixing_time(0.01);
        assert!(t.is_finite());
        assert!(t > 0.0);
    }

    #[test]
    fn test_best_lower_bound() {
        let be = BakryEmeryCurvature {
            dim: 3,
            k_be: 1.0,
            n_eff: 3.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 1.0,
            scalar_curvature: 3.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        // Lichnerowicz: 1.0 * 3/2 = 1.5
        // BE: 1.0
        // Best: 1.5
        assert_relative_eq!(sg.best_lower_bound(), 1.5, epsilon = 1e-10);
    }

    #[test]
    fn test_summary() {
        let be = BakryEmeryCurvature {
            dim: 2,
            k_be: 1.0,
            n_eff: 2.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 1.0,
            scalar_curvature: 2.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        let s = sg.summary();
        assert!(s.contains("Spectral Gap"));
        assert!(s.contains("Lichnerowicz"));
    }

    #[test]
    fn test_zero_k_infinite_half_life() {
        let be = BakryEmeryCurvature {
            dim: 2,
            k_be: 0.0,
            n_eff: 2.0,
            cd_satisfied: true,
            ricci_min_eigenvalue: 0.0,
            scalar_curvature: 0.0,
        };
        let sg = SpectralGap::from_bakry_emery(&be);
        assert_eq!(sg.convergence_half_life(), f64::INFINITY);
    }
}
