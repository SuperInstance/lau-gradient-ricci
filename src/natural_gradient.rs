//! Natural gradient descent: covariant gradient on the Fisher manifold.
//!
//! The natural gradient accounts for the geometry of the parameter space:
//! ñ̃ = G⁻¹ ∇L(θ)
//!
//! This is the steepest descent direction in Fisher-Rao geometry.

use crate::fisher::FisherManifold;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Result of a natural gradient step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NaturalGradient {
    /// Current parameter θ.
    pub theta: Vec<f64>,
    /// Euclidean gradient ∇L(θ).
    pub euclidean_gradient: Vec<f64>,
    /// Natural gradient G⁻¹∇L(θ).
    pub natural_gradient: Vec<f64>,
    /// Fisher metric at θ.
    pub fisher_metric: DMatrix<f64>,
    /// Step size used.
    pub step_size: f64,
    /// Loss/loss decrease (optional).
    pub loss_value: Option<f64>,
}

impl NaturalGradient {
    /// Compute the natural gradient at a point.
    ///
    /// `grad` is the Euclidean gradient of the loss function.
    pub fn compute(manifold: &FisherManifold, grad: &[f64]) -> Self {
        let _d = manifold.dim();
        let g = &manifold.metric;
        let g_inv = manifold.inverse_metric();

        let grad_vec = DVector::from_row_slice(grad);
        let nat_grad = &g_inv * &grad_vec;

        Self {
            theta: manifold.point.theta.clone(),
            euclidean_gradient: grad.to_vec(),
            natural_gradient: nat_grad.as_slice().to_vec(),
            fisher_metric: g.clone(),
            step_size: 0.0,
            loss_value: None,
        }
    }

    /// Take a natural gradient descent step.
    pub fn step(manifold: &FisherManifold, grad: &[f64], step_size: f64) -> Self {
        let mut ng = Self::compute(manifold, grad);
        ng.step_size = step_size;
        ng.theta = ng
            .theta
            .iter()
            .zip(ng.natural_gradient.iter())
            .map(|(t, g)| t - step_size * g)
            .collect();
        ng
    }

    /// Run natural gradient descent for multiple steps.
    ///
    /// `loss_and_grad_fn` returns (loss, gradient) at each point.
    pub fn optimize(
        initial_theta: Vec<f64>,
        family: crate::fisher::StatisticalFamily,
        loss_and_grad_fn: &dyn Fn(&[f64]) -> (f64, Vec<f64>),
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
        step_size: f64,
        max_steps: usize,
        tolerance: f64,
    ) -> Vec<Self> {
        let mut trajectory = Vec::new();
        let mut theta = initial_theta;
        let mut prev_loss = f64::INFINITY;

        for _ in 0..max_steps {
            let (loss, grad) = loss_and_grad_fn(&theta);
            let g = metric_fn(&theta);
            let point = crate::fisher::ManifoldPoint::new(theta.clone(), family.clone());
            let manifold = FisherManifold::from_metric(point, g);
            let ng = NaturalGradient::step(&manifold, &grad, step_size);

            trajectory.push(NaturalGradient {
                theta: theta.clone(),
                euclidean_gradient: grad,
                natural_gradient: ng.natural_gradient.clone(),
                fisher_metric: manifold.metric.clone(),
                step_size,
                loss_value: Some(loss),
            });

            theta = ng.theta;

            if (prev_loss - loss).abs() < tolerance {
                break;
            }
            prev_loss = loss;
        }

        trajectory
    }

    /// Norm of the natural gradient in the Fisher metric.
    /// ||ñ||_G = √(ñᵀ G ñ) = √(∇Lᵀ G⁻¹ ∇L)
    pub fn riemannian_norm(&self) -> f64 {
        let ng = DVector::from_row_slice(&self.natural_gradient);
        let val = (&ng.transpose() * &self.fisher_metric * &ng)[(0, 0)];
        val.sqrt().max(0.0)
    }

    /// Cosine angle between Euclidean and natural gradients.
    pub fn gradient_angle(&self) -> f64 {
        let eg = DVector::from_row_slice(&self.euclidean_gradient);
        let ng = DVector::from_row_slice(&self.natural_gradient);
        let dot = (&eg.transpose() * &ng)[(0, 0)];
        let norm_e = eg.norm();
        let norm_n = ng.norm();
        if norm_e > 1e-12 && norm_n > 1e-12 {
            (dot / (norm_e * norm_n)).clamp(-1.0, 1.0).acos()
        } else {
            0.0
        }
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
    fn test_natural_gradient_compute() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ng = NaturalGradient::compute(&manifold, &[1.0, 0.5]);
        // G = diag(1, 2), G⁻¹ = diag(1, 0.5)
        // nat_grad = (1.0, 0.25)
        assert_relative_eq!(ng.natural_gradient[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(ng.natural_gradient[1], 0.25, epsilon = 1e-10);
    }

    #[test]
    fn test_natural_gradient_step() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ng = NaturalGradient::step(&manifold, &[1.0, 0.0], 0.1);
        assert_relative_eq!(ng.theta[0], -0.1, epsilon = 1e-10);
        assert_relative_eq!(ng.theta[1], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_riemannian_norm() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ng = NaturalGradient::compute(&manifold, &[1.0, 1.0]);
        // nat_grad = (1.0, 0.5)
        // ||ng||_G² = 1*1*1 + 2*0.5*0.5 = 1 + 0.5 = 1.5
        assert_relative_eq!(ng.riemannian_norm(), 1.5_f64.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_gradient_angle_aligned() {
        // When metric is identity-scaled, gradients are aligned
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let ng = NaturalGradient::compute(&manifold, &[1.0, 0.0]);
        // G⁻¹ grad = (1, 0), parallel to (1, 0)
        assert_relative_eq!(ng.gradient_angle(), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_optimize_simple() {
        // Minimize (θ₀ - 2)² + (θ₁ - 1)² starting from (0, 2)
        let loss_fn = |th: &[f64]| -> (f64, Vec<f64>) {
            let l = (th[0] - 2.0).powi(2) + (th[1] - 1.0).powi(2);
            let g = vec![2.0 * (th[0] - 2.0), 2.0 * (th[1] - 1.0)];
            (l, g)
        };
        let traj = NaturalGradient::optimize(
            vec![0.0, 2.0],
            crate::fisher::StatisticalFamily::MultivariateNormal { dim: 1 },
            &loss_fn,
            &normal_metric_fn,
            0.1,
            100,
            1e-8,
        );
        assert!(traj.len() > 1);
        let final_theta = &traj.last().unwrap().theta;
        // Should converge near (2, 1)
        assert!((final_theta[0] - 2.0).abs() < 0.5);
        assert!((final_theta[1] - 1.0).abs() < 0.5);
    }

    #[test]
    fn test_natural_gradient_categorical() {
        let manifold = FisherManifold::categorical(vec![0.3, 0.3]);
        let ng = NaturalGradient::compute(&manifold, &[1.0, 1.0]);
        assert_eq!(ng.natural_gradient.len(), 2);
        // Should be finite
        for v in &ng.natural_gradient {
            assert!(v.is_finite());
        }
    }
}
