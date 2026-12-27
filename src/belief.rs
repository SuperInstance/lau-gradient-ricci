//! Belief geometry: convergence rate of agent beliefs from the geometry of their belief space.
//!
//! A PLATO agent's beliefs live on a statistical manifold. The Ricci curvature
//! of this manifold determines how quickly beliefs converge:
//! - Positive curvature → fast convergence (beliefs cluster tightly)
//! - Zero curvature → moderate convergence (flat geometry)
//! - Negative curvature → slow convergence (beliefs can diverge)

use crate::bakry_emery::BakryEmeryCurvature;
use crate::fisher::{FisherManifold, StatisticalFamily};
use crate::geodesic::GeodesicDistance;
use crate::ricci::RicciTensor;
use crate::spectral::SpectralGap;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Analysis of an agent's belief space geometry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefGeometry {
    /// The statistical family describing the agent's belief space.
    pub family: StatisticalFamily,
    /// Current belief state (parameter vector).
    pub belief: Vec<f64>,
    /// Scalar curvature of the belief manifold at the current belief.
    pub scalar_curvature: f64,
    /// Bakry-Émery curvature K.
    pub k_be: f64,
    /// Spectral gap lower bound.
    pub spectral_gap: f64,
    /// Convergence half-life.
    pub convergence_half_life: f64,
    /// Wasserstein contraction rate.
    pub wasserstein_rate: f64,
    /// Entropy decay rate.
    pub entropy_decay_rate: f64,
    /// Effective dimension for CD(K,N).
    pub effective_dimension: f64,
}

impl BeliefGeometry {
    /// Full geometric analysis of a belief space.
    ///
    /// `metric_fn` provides the Fisher metric at any parameter point.
    pub fn analyze(
        family: StatisticalFamily,
        belief: Vec<f64>,
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
    ) -> Self {
        let point = crate::fisher::ManifoldPoint::new(belief.clone(), family.clone());
        let g = metric_fn(&belief);
        let manifold = FisherManifold::from_metric(point, g);

        let ricci = RicciTensor::from_manifold(&manifold, metric_fn);
        let be = BakryEmeryCurvature::from_ricci(&ricci);
        let sg = SpectralGap::from_bakry_emery(&be);

        Self {
            family,
            belief,
            scalar_curvature: ricci.scalar_curvature,
            k_be: be.k_be,
            spectral_gap: sg.best_lower_bound(),
            convergence_half_life: sg.convergence_half_life(),
            wasserstein_rate: be.wasserstein_contraction_rate(),
            entropy_decay_rate: be.entropy_decay_rate(),
            effective_dimension: be.n_eff,
        }
    }

    /// Compare two belief states: compute their Fisher-Rao distance.
    pub fn belief_distance(
        belief_a: &[f64],
        belief_b: &[f64],
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
        family: StatisticalFamily,
    ) -> f64 {
        let point = crate::fisher::ManifoldPoint::new(belief_a.to_vec(), family);
        let g = metric_fn(belief_a);
        let manifold = FisherManifold::from_metric(point, g);
        let gd = GeodesicDistance::approximate_straight_line(&manifold, belief_b, metric_fn, 100);
        gd.distance
    }

    /// Check if beliefs have converged within tolerance.
    pub fn beliefs_converged(
        belief_a: &[f64],
        belief_b: &[f64],
        tolerance: f64,
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
        family: StatisticalFamily,
    ) -> bool {
        Self::belief_distance(belief_a, belief_b, metric_fn, family) < tolerance
    }

    /// Predict convergence time from current geometry.
    ///
    /// Uses the spectral gap to estimate how many iterations until
    /// beliefs converge within `epsilon` Fisher-Rao distance.
    pub fn predicted_convergence_time(&self, epsilon: f64) -> f64 {
        if self.spectral_gap > 1e-12 && epsilon > 0.0 {
            -(epsilon.ln()) / self.spectral_gap
        } else {
            f64::INFINITY
        }
    }

    /// Curvature regime classification.
    pub fn curvature_regime(&self) -> CurvatureRegime {
        if self.k_be > 0.1 {
            CurvatureRegime::PositiveConvergent
        } else if self.k_be > -0.1 {
            CurvatureRegime::FlatMarginal
        } else {
            CurvatureRegime::NegativeDivergent
        }
    }

    /// Summary report.
    pub fn report(&self) -> String {
        let regime = self.curvature_regime();
        format!(
            "Belief Geometry Report\n\
             =====================\n\
             Curvature regime: {:?}\n\
             Scalar curvature R = {:.6}\n\
             Bakry-Émery K = {:.6}\n\
             Spectral gap λ₁ ≥ {:.6}\n\
             Convergence half-life: {:.4}\n\
             Wasserstein contraction: {:.6}\n\
             Entropy decay rate: {:.6}\n\
             Effective dimension: {:.2}\n\
             Predicted convergence (ε=0.01): {:.2}",
            regime,
            self.scalar_curvature,
            self.k_be,
            self.spectral_gap,
            self.convergence_half_life,
            self.wasserstein_rate,
            self.entropy_decay_rate,
            self.effective_dimension,
            self.predicted_convergence_time(0.01),
        )
    }
}

/// Curvature regime of a belief space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurvatureRegime {
    /// K > 0: Beliefs converge quickly, tight clustering.
    PositiveConvergent,
    /// K ≈ 0: Beliefs converge at moderate rate.
    FlatMarginal,
    /// K < 0: Beliefs may diverge or converge slowly.
    NegativeDivergent,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normal_metric_fn(th: &[f64]) -> DMatrix<f64> {
        let sigma = th[1].max(0.01);
        let s2 = sigma * sigma;
        DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2])
    }

    fn categorical_metric_fn(th: &[f64]) -> DMatrix<f64> {
        let tk = 1.0 - th.iter().sum::<f64>();
        let dd = th.len();
        let mut gg = DMatrix::zeros(dd, dd);
        for ii in 0..dd {
            for jj in 0..dd {
                gg[(ii, jj)] = if ii == jj {
                    1.0 / th[ii].max(0.001)
                } else {
                    0.0
                } + 1.0 / tk.max(0.001);
            }
        }
        gg
    }

    #[test]
    fn test_belief_geometry_normal() {
        let bg = BeliefGeometry::analyze(
            StatisticalFamily::MultivariateNormal { dim: 1 },
            vec![0.0, 1.0],
            &normal_metric_fn,
        );
        assert!(bg.scalar_curvature.is_finite());
        assert!(bg.k_be.is_finite());
        assert_eq!(bg.effective_dimension, 2.0);
    }

    #[test]
    fn test_belief_geometry_categorical() {
        let bg = BeliefGeometry::analyze(
            StatisticalFamily::Categorical { k: 3 },
            vec![0.3, 0.4],
            &categorical_metric_fn,
        );
        assert!(bg.scalar_curvature.is_finite());
    }

    #[test]
    fn test_curvature_regime_normal() {
        let bg = BeliefGeometry::analyze(
            StatisticalFamily::MultivariateNormal { dim: 1 },
            vec![0.0, 1.0],
            &normal_metric_fn,
        );
        // Normal (μ,σ) has negative curvature
        assert_eq!(bg.curvature_regime(), CurvatureRegime::NegativeDivergent);
    }

    #[test]
    fn test_belief_distance() {
        let d = BeliefGeometry::belief_distance(
            &[0.0, 1.0],
            &[0.5, 1.0],
            &normal_metric_fn,
            StatisticalFamily::MultivariateNormal { dim: 1 },
        );
        assert!(d > 0.0);
        assert!(d.is_finite());
    }

    #[test]
    fn test_beliefs_converged() {
        assert!(BeliefGeometry::beliefs_converged(
            &[0.0, 1.0],
            &[0.001, 1.0],
            0.1,
            &normal_metric_fn,
            StatisticalFamily::MultivariateNormal { dim: 1 },
        ));
    }

    #[test]
    fn test_beliefs_not_converged() {
        assert!(!BeliefGeometry::beliefs_converged(
            &[0.0, 1.0],
            &[5.0, 1.0],
            0.01,
            &normal_metric_fn,
            StatisticalFamily::MultivariateNormal { dim: 1 },
        ));
    }

    #[test]
    fn test_predicted_convergence_time() {
        let bg = BeliefGeometry {
            family: StatisticalFamily::MultivariateNormal { dim: 1 },
            belief: vec![0.0, 1.0],
            scalar_curvature: -1.0,
            k_be: 0.5,
            spectral_gap: 0.5,
            convergence_half_life: 1.386,
            wasserstein_rate: 0.5,
            entropy_decay_rate: 1.0,
            effective_dimension: 2.0,
        };
        let t = bg.predicted_convergence_time(0.01);
        assert!(t.is_finite());
        assert!(t > 0.0);
    }

    #[test]
    fn test_report() {
        let bg = BeliefGeometry::analyze(
            StatisticalFamily::MultivariateNormal { dim: 1 },
            vec![0.0, 1.0],
            &normal_metric_fn,
        );
        let r = bg.report();
        assert!(r.contains("Belief Geometry"));
        assert!(r.contains("Curvature regime"));
    }

    #[test]
    fn test_curvature_regime_positive() {
        let bg = BeliefGeometry {
            family: StatisticalFamily::Generic { dim: 2 },
            belief: vec![0.0, 0.0],
            scalar_curvature: 4.0,
            k_be: 1.0,
            spectral_gap: 1.0,
            convergence_half_life: 0.693,
            wasserstein_rate: 1.0,
            entropy_decay_rate: 2.0,
            effective_dimension: 2.0,
        };
        assert_eq!(bg.curvature_regime(), CurvatureRegime::PositiveConvergent);
    }

    #[test]
    fn test_curvature_regime_flat() {
        let bg = BeliefGeometry {
            family: StatisticalFamily::Generic { dim: 2 },
            belief: vec![0.0, 0.0],
            scalar_curvature: 0.0,
            k_be: 0.0,
            spectral_gap: 0.0,
            convergence_half_life: f64::INFINITY,
            wasserstein_rate: 0.0,
            entropy_decay_rate: 0.0,
            effective_dimension: 2.0,
        };
        assert_eq!(bg.curvature_regime(), CurvatureRegime::FlatMarginal);
    }
}
