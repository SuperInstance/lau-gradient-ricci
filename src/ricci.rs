//! Ricci curvature tensor and scalar curvature.
//!
//! Ric_ij = R^k_{ikj} (contraction of Riemann)
//! R = g^{ij} Ric_ij (scalar curvature)

use crate::fisher::FisherManifold;
use crate::riemann::RiemannTensor;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Ricci curvature tensor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RicciTensor {
    pub dim: usize,
    /// Ric_ij as a matrix.
    pub tensor: DMatrix<f64>,
    /// Scalar curvature R = g^{ij} Ric_ij.
    pub scalar_curvature: f64,
}

impl RicciTensor {
    /// Compute Ricci tensor from Riemann tensor.
    ///
    /// Ric_ij = R^k_{ikj} = Σ_k R^k_{ikj}
    pub fn from_riemann(riemann: &RiemannTensor, metric: &DMatrix<f64>) -> Self {
        let d = riemann.dim;
        let mut ric = DMatrix::zeros(d, d);

        for i in 0..d {
            for j in 0..d {
                let mut val = 0.0;
                for k in 0..d {
                    val += riemann.get(k, i, k, j);
                }
                ric[(i, j)] = val;
            }
        }

        // Scalar curvature: R = g^{ij} Ric_ij
        let g_inv = metric.clone().try_inverse().unwrap_or_else(|| {
            metric
                .clone()
                .pseudo_inverse(1e-12)
                .unwrap_or_else(|_| metric.clone())
        });
        let scalar = (&g_inv * &ric).trace();

        Self {
            dim: d,
            tensor: ric,
            scalar_curvature: scalar,
        }
    }

    /// Full computation pipeline: Fisher metric → Christoffel → Riemann → Ricci.
    pub fn from_manifold(
        manifold: &FisherManifold,
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
    ) -> Self {
        let riemann = RiemannTensor::from_christoffel(manifold, metric_fn);
        Self::from_riemann(&riemann, &manifold.metric)
    }

    /// Get Ric_ij.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.tensor[(i, j)]
    }

    /// Check symmetry: Ric_ij = Ric_ji.
    pub fn is_symmetric(&self, tol: f64) -> bool {
        for i in 0..self.dim {
            for j in 0..self.dim {
                if (self.tensor[(i, j)] - self.tensor[(j, i)]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Minimum eigenvalue of the Ricci tensor (gives curvature bound).
    pub fn min_eigenvalue(&self) -> f64 {
        self.tensor
            .symmetric_eigenvalues()
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
    }

    /// Maximum eigenvalue.
    pub fn max_eigenvalue(&self) -> f64 {
        self.tensor
            .symmetric_eigenvalues()
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Sectional curvature in the plane spanned by unit vectors u, v.
    /// K(u,v) = R(u,v,u,v) / (|u|² |v|² - <u,v>²)
    /// For a 2D manifold, there's only one sectional curvature = scalar_curvature / 2.
    pub fn sectional_curvature_2d(&self) -> f64 {
        assert_eq!(self.dim, 2, "Sectional curvature shortcut only for 2D");
        self.scalar_curvature / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn normal_metric_fn(th: &[f64]) -> DMatrix<f64> {
        let sigma = th[1];
        let s2 = sigma * sigma;
        DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2])
    }

    #[test]
    fn test_ricci_univariate_normal() {
        // For N(μ, σ²) with (μ, σ) parameterization, the Gaussian curvature is 1/4.
        // Scalar curvature R = 2 * K = 1/2... actually for the (μ,σ) parameterization
        // the manifold has negative curvature. Let's just verify the computation runs.
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        assert_eq!(ricci.dim, 2);
        assert!(ricci.is_symmetric(1e-4));
    }

    #[test]
    fn test_ricci_symmetry() {
        let manifold = FisherManifold::univariate_normal(0.5, 1.5);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        assert!(ricci.is_symmetric(1e-4));
    }

    #[test]
    fn test_ricci_categorical() {
        let manifold = FisherManifold::categorical(vec![0.3, 0.4]);
        let metric_fn = |th: &[f64]| -> DMatrix<f64> {
            let tk = 1.0 - th.iter().sum::<f64>();
            let dd = th.len();
            let mut gg = DMatrix::zeros(dd, dd);
            for ii in 0..dd {
                for jj in 0..dd {
                    gg[(ii, jj)] = if ii == jj { 1.0 / th[ii] } else { 0.0 } + 1.0 / tk;
                }
            }
            gg
        };
        let ricci = RicciTensor::from_manifold(&manifold, &metric_fn);
        assert!(ricci.is_symmetric(1e-4));
    }

    #[test]
    fn test_scalar_curvature_defined() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        assert!(ricci.scalar_curvature.is_finite());
    }

    #[test]
    fn test_min_max_eigenvalue() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let min_eig = ricci.min_eigenvalue();
        let max_eig = ricci.max_eigenvalue();
        assert!(min_eig <= max_eig);
        assert!(min_eig.is_finite());
        assert!(max_eig.is_finite());
    }

    #[test]
    fn test_sectional_curvature_2d() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        let k = ricci.sectional_curvature_2d();
        assert!(k.is_finite());
    }

    #[test]
    fn test_ricci_2d_sign() {
        // The (μ,σ) parameterization of the normal distribution has constant
        // negative curvature (it's hyperbolic). Scalar curvature should be negative.
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        // Gaussian curvature of the (μ,σ) half-plane is -1/2
        // Scalar curvature = 2 * K = -1
        assert_relative_eq!(ricci.scalar_curvature, -1.0, epsilon = 0.1);
    }

    #[test]
    fn test_ricci_dimension() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
        assert_eq!(ricci.dim, 2);
    }

    #[test]
    fn test_ricci_get() {
        let t = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]);
        let ricci = RicciTensor {
            dim: 2,
            tensor: t,
            scalar_curvature: 3.0,
        };
        assert_relative_eq!(ricci.get(0, 0), 1.0);
        assert_relative_eq!(ricci.get(1, 1), 2.0);
    }
}
