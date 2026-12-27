//! Fisher information metric tensor on statistical manifolds.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A parametric statistical family for which we can compute the Fisher metric.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StatisticalFamily {
    /// Multivariate normal N(μ, Σ) parameterized by (μ, Σ⁻¹ elements).
    /// Dimension = k for k-dimensional normal.
    MultivariateNormal { dim: usize },
    /// Categorical/multinomial on k categories (k-1 free parameters, simplex).
    Categorical { k: usize },
    /// Exponential family with user-provided sufficient statistics.
    /// `dim` = number of natural parameters.
    ExponentialFamily { dim: usize },
    /// Generic manifold with user-provided Fisher metric at each point.
    Generic { dim: usize },
}

impl StatisticalFamily {
    /// Dimension of the parameter space (manifold dimension).
    pub fn dimension(&self) -> usize {
        match self {
            StatisticalFamily::MultivariateNormal { dim: k } => k + k * (k + 1) / 2,
            StatisticalFamily::Categorical { k } => k - 1,
            StatisticalFamily::ExponentialFamily { dim } => *dim,
            StatisticalFamily::Generic { dim } => *dim,
        }
    }
}

/// A point on a statistical manifold, parameterized by a real vector θ.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifoldPoint {
    /// Parameter vector θ.
    pub theta: Vec<f64>,
    /// The statistical family this point belongs to.
    pub family: StatisticalFamily,
}

impl ManifoldPoint {
    pub fn new(theta: Vec<f64>, family: StatisticalFamily) -> Self {
        assert_eq!(
            theta.len(),
            family.dimension(),
            "Parameter dimension mismatch: got {}, expected {}",
            theta.len(),
            family.dimension()
        );
        Self { theta, family }
    }
}

impl fmt::Display for ManifoldPoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "θ=[")?;
        for (i, v) in self.theta.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{:.4}", v)?;
        }
        write!(f, "]")
    }
}

/// The Fisher information metric (a Riemannian metric on a statistical manifold).
///
/// G_ij(θ) = E_{p(x|θ)}[ ∂_i log p(x|θ) · ∂_j log p(x|θ) ]
///
/// This is the Fisher information matrix, which endows the parameter space with
/// a natural Riemannian structure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FisherManifold {
    /// The statistical family.
    pub family: StatisticalFamily,
    /// Current parameter point θ.
    pub point: ManifoldPoint,
    /// Fisher metric tensor G(θ) as a dense matrix.
    pub metric: DMatrix<f64>,
}

impl FisherManifold {
    /// Create from a precomputed Fisher metric matrix.
    pub fn from_metric(point: ManifoldPoint, metric: DMatrix<f64>) -> Self {
        let d = point.family.dimension();
        assert_eq!(metric.nrows(), d, "Metric rows mismatch");
        assert_eq!(metric.ncols(), d, "Metric cols mismatch");
        Self {
            family: point.family.clone(),
            point,
            metric,
        }
    }

    /// Construct the Fisher metric for a categorical distribution on the simplex.
    ///
    /// For the (k-1)-simplex parameterization θ = (θ₁,...,θ_{k-1}),
    /// θ_k = 1 - Σ θᵢ, the Fisher metric is:
    /// G_ij = δ_ij/θᵢ + 1/θ_k
    pub fn categorical(theta: Vec<f64>) -> Self {
        let k = theta.len() + 1;
        let theta_k = 1.0 - theta.iter().sum::<f64>();
        let d = k - 1;
        let mut g = DMatrix::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                g[(i, j)] = if i == j { 1.0 / theta[i] } else { 0.0 } + 1.0 / theta_k;
            }
        }
        let family = StatisticalFamily::Categorical { k };
        let point = ManifoldPoint::new(theta, family.clone());
        Self {
            family,
            point,
            metric: g,
        }
    }

    /// Fisher metric for univariate normal N(μ, σ²) parameterized by (μ, σ).
    ///
    /// G = diag(1/σ², 2/σ²)
    pub fn univariate_normal(mu: f64, sigma: f64) -> Self {
        let s2 = sigma * sigma;
        let g = DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2]);
        let family = StatisticalFamily::MultivariateNormal { dim: 1 };
        let point = ManifoldPoint::new(vec![mu, sigma], family.clone());
        Self {
            family,
            point,
            metric: g,
        }
    }

    /// Fisher metric for multivariate normal N(μ, Σ) with Σ diagonal.
    /// Parameters: (μ₁,...,μₖ, σ₁,...,σₖ).
    pub fn diagonal_multivariate_normal(means: Vec<f64>, sigmas: Vec<f64>) -> Self {
        let k = means.len();
        assert_eq!(sigmas.len(), k);
        let d = 2 * k;
        let mut g = DMatrix::zeros(d, d);
        for i in 0..k {
            g[(i, i)] = 1.0 / (sigmas[i] * sigmas[i]);
            g[(k + i, k + i)] = 2.0 / (sigmas[i] * sigmas[i]);
        }
        let mut theta = means;
        theta.extend_from_slice(&sigmas);
        let family = StatisticalFamily::Generic { dim: d };
        let point = ManifoldPoint::new(theta, family.clone());
        Self {
            family,
            point,
            metric: g,
        }
    }

    /// Fisher metric for a 2D bivariate normal with full covariance.
    /// Parameters: (μ₁, μ₂, σ₁, σ₂, ρ) where ρ is correlation.
    pub fn bivariate_normal(mu1: f64, mu2: f64, s1: f64, s2: f64, rho: f64) -> Self {
        let s1sq = s1 * s1;
        let s2sq = s2 * s2;
        let r2 = rho * rho;
        let det = 1.0 - r2;

        // 5 parameters: mu1, mu2, sigma1, sigma2, rho
        let g = DMatrix::from_row_slice(
            5,
            5,
            &[
                1.0 / s1sq,
                rho / (s1 * s2 * det),
                0.0,
                0.0,
                0.0,
                rho / (s1 * s2 * det),
                1.0 / s2sq,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                (2.0 - r2 * r2) / (s1sq * det * det),
                -2.0 * rho * rho / (s1 * s2 * det * det),
                -rho * rho / (s1sq * det),
                0.0,
                0.0,
                -2.0 * rho * rho / (s1 * s2 * det * det),
                (2.0 - r2 * r2) / (s2sq * det * det),
                -rho * rho / (s2sq * det),
                0.0,
                0.0,
                -rho * rho / (s1sq * det),
                -rho * rho / (s2sq * det),
                (1.0 + r2) / (det * det),
            ],
        );
        let family = StatisticalFamily::MultivariateNormal { dim: 2 };
        let point = ManifoldPoint::new(vec![mu1, mu2, s1, s2, rho], family.clone());
        Self {
            family,
            point,
            metric: g,
        }
    }

    /// Dimension of the manifold.
    pub fn dim(&self) -> usize {
        self.family.dimension()
    }

    /// Compute the inverse metric G⁻¹.
    pub fn inverse_metric(&self) -> DMatrix<f64> {
        self.metric.clone().try_inverse().unwrap_or_else(|| {
            // Pseudo-inverse fallback
            self.metric
                .clone()
                .pseudo_inverse(1e-12)
                .unwrap_or_else(|_| self.metric.clone())
        })
    }

    /// Compute the volume element √det(G) at the current point.
    pub fn volume_element(&self) -> f64 {
        self.metric.determinant().sqrt().max(0.0)
    }

    /// Compute the KL divergence from this point to another (approximated via Fisher-Rao metric).
    ///
    /// For nearby points: D_KL(p_θ || p_θ') ≈ ½ (θ'-θ)ᵀ G(θ) (θ'-θ)
    pub fn local_kl_divergence(&self, other_theta: &[f64]) -> f64 {
        let d = DVector::from_iterator(
            self.dim(),
            other_theta
                .iter()
                .zip(self.point.theta.iter())
                .map(|(a, b)| a - b),
        );
        let result = &d.transpose() * &self.metric * &d;
        result[(0, 0)] * 0.5
    }

    /// Numerical differentiation of the metric tensor.
    /// Returns ∂G_ij/∂θ_k as a 3D array indexed \[k\]\[i\]\[j\].
    pub fn metric_derivatives(
        &self,
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
    ) -> Vec<DMatrix<f64>> {
        let d = self.dim();
        let eps = 1e-6;
        let mut derivs = Vec::with_capacity(d);
        for k in 0..d {
            let mut theta_p = self.point.theta.clone();
            let mut theta_m = self.point.theta.clone();
            theta_p[k] += eps;
            theta_m[k] -= eps;
            let g_p = metric_fn(&theta_p);
            let g_m = metric_fn(&theta_m);
            derivs.push((&g_p - &g_m) / (2.0 * eps));
        }
        derivs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_categorical_dimension() {
        let family = StatisticalFamily::Categorical { k: 4 };
        assert_eq!(family.dimension(), 3);
    }

    #[test]
    fn test_categorical_fisher_metric() {
        // Uniform on 3 categories: θ = (1/3, 1/3), θ₃ = 1/3
        let manifold = FisherManifold::categorical(vec![1.0 / 3.0, 1.0 / 3.0]);
        let g = &manifold.metric;
        // G_ij = δ_ij * 3 + 3 = 3*δ_ij + 3
        assert_relative_eq!(g[(0, 0)], 6.0, epsilon = 1e-10);
        assert_relative_eq!(g[(0, 1)], 3.0, epsilon = 1e-10);
        assert_relative_eq!(g[(1, 0)], 3.0, epsilon = 1e-10);
        assert_relative_eq!(g[(1, 1)], 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_categorical_fisher_metric_nonuniform() {
        let manifold = FisherManifold::categorical(vec![0.5, 0.3]);
        let g = &manifold.metric;
        // θ₃ = 0.2
        // G_00 = 1/0.5 + 1/0.2 = 2 + 5 = 7
        // G_01 = 1/0.2 = 5
        // G_11 = 1/0.3 + 1/0.2 = 10/3 + 5 = 25/3
        assert_relative_eq!(g[(0, 0)], 7.0, epsilon = 1e-10);
        assert_relative_eq!(g[(0, 1)], 5.0, epsilon = 1e-10);
        assert_relative_eq!(g[(1, 1)], 25.0 / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_univariate_normal_metric() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let g = &manifold.metric;
        assert_relative_eq!(g[(0, 0)], 1.0, epsilon = 1e-10); // 1/σ²
        assert_relative_eq!(g[(1, 1)], 2.0, epsilon = 1e-10); // 2/σ²
        assert_relative_eq!(g[(0, 1)], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_univariate_normal_metric_sigma2() {
        let manifold = FisherManifold::univariate_normal(1.0, 2.0);
        let g = &manifold.metric;
        assert_relative_eq!(g[(0, 0)], 0.25, epsilon = 1e-10); // 1/4
        assert_relative_eq!(g[(1, 1)], 0.5, epsilon = 1e-10); // 2/4
    }

    #[test]
    fn test_diagonal_multivariate_normal() {
        let manifold = FisherManifold::diagonal_multivariate_normal(vec![0.0, 1.0], vec![1.0, 2.0]);
        assert_eq!(manifold.dim(), 4);
        let g = &manifold.metric;
        assert_relative_eq!(g[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(g[(1, 1)], 0.25, epsilon = 1e-10);
        assert_relative_eq!(g[(2, 2)], 2.0, epsilon = 1e-10);
        assert_relative_eq!(g[(3, 3)], 0.5, epsilon = 1e-10);
        // Off-diagonal should be zero
        assert_relative_eq!(g[(0, 1)], 0.0, epsilon = 1e-10);
        assert_relative_eq!(g[(0, 2)], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_inverse_metric() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let g_inv = manifold.inverse_metric();
        assert_relative_eq!(g_inv[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(g_inv[(1, 1)], 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_volume_element() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        // det(G) = 1*2 = 2, √2
        assert_relative_eq!(manifold.volume_element(), 2.0_f64.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_local_kl_divergence() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        // KL from θ=(0,1) to θ'=(0.1, 1.0) ≈ ½ * [0.1, 0] G [0.1, 0]ᵀ = ½ * 0.01 = 0.005
        let kl = manifold.local_kl_divergence(&[0.1, 1.0]);
        assert_relative_eq!(kl, 0.005, epsilon = 1e-8);
    }

    #[test]
    fn test_metric_positive_definite() {
        let manifold = FisherManifold::categorical(vec![0.25, 0.25, 0.25]);
        // All eigenvalues should be positive
        let eig = manifold.metric.symmetric_eigenvalues();
        for i in 0..eig.len() {
            assert!(eig[i] > 0.0, "Eigenvalue {} is not positive: {}", i, eig[i]);
        }
    }

    #[test]
    fn test_metric_symmetry() {
        let manifold = FisherManifold::categorical(vec![0.4, 0.35, 0.15]);
        let g = &manifold.metric;
        for i in 0..g.nrows() {
            for j in 0..g.ncols() {
                assert_relative_eq!(g[(i, j)], g[(j, i)], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn test_manifold_point_display() {
        let family = StatisticalFamily::Categorical { k: 3 };
        let point = ManifoldPoint::new(vec![0.4, 0.3], family);
        let s = format!("{}", point);
        assert!(s.contains("0.4000"));
        assert!(s.contains("0.3000"));
    }
}
