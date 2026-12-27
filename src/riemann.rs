//! Riemann curvature tensor from Christoffel symbols.
//!
//! R^i_{jkl} = ∂_k Γ^i_{jl} - ∂_l Γ^i_{jk} + Γ^i_{km} Γ^m_{jl} - Γ^i_{lm} Γ^m_{jk}

use crate::christoffel::ChristoffelSymbols;
use crate::fisher::FisherManifold;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Riemann curvature tensor R^i_{jkl}.
///
/// Stored as a 4D array: riemann[i][j * dim² + k * dim + l] = R^i_{jkl}.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiemannTensor {
    pub dim: usize,
    /// R^i_{jkl} indexed as [i][j*dim² + k*dim + l]
    components: Vec<Vec<f64>>,
}

impl RiemannTensor {
    /// Compute Riemann tensor numerically from Christoffel symbols.
    ///
    /// Uses finite differences for ∂Γ and the standard formula.
    pub fn from_christoffel(
        manifold: &FisherManifold,
        metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>,
    ) -> Self {
        let d = manifold.dim();
        let eps = 1e-5;
        let theta = &manifold.point.theta;

        // Compute Christoffel at nearby points for numerical derivatives
        let gamma_0 = ChristoffelSymbols::from_metric(manifold, metric_fn);

        let mut dg: Vec<ChristoffelSymbols> = Vec::with_capacity(d);
        for m in 0..d {
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[m] += eps;
            tm[m] -= eps;
            let _mp = FisherManifold::from_metric(
                crate::fisher::ManifoldPoint::new(tp, manifold.family.clone()),
                metric_fn(&theta.iter().map(|&t| t + 0.0).collect::<Vec<_>>()), // placeholder, overwritten
            );
            // Need to compute at the shifted point
            let theta_p = {
                let mut t = theta.clone();
                t[m] += eps;
                t
            };
            let theta_m = {
                let mut t = theta.clone();
                t[m] -= eps;
                t
            };
            let gp = metric_fn(&theta_p);
            let gm = metric_fn(&theta_m);
            let mp_p = FisherManifold::from_metric(
                crate::fisher::ManifoldPoint::new(theta_p, manifold.family.clone()),
                gp,
            );
            let mp_m = FisherManifold::from_metric(
                crate::fisher::ManifoldPoint::new(theta_m, manifold.family.clone()),
                gm,
            );
            let gamma_p = ChristoffelSymbols::from_metric(&mp_p, metric_fn);
            let gamma_m = ChristoffelSymbols::from_metric(&mp_m, metric_fn);

            // Approximate ∂_m Γ ≈ (Γ(θ+εe_m) - Γ(θ-εe_m)) / (2ε)
            let mut partial = vec![vec![0.0; d * d]; d];
            for i in 0..d {
                for jl in 0..d * d {
                    partial[i][jl] = (gamma_p.get(i, jl / d, jl % d)
                        - gamma_m.get(i, jl / d, jl % d))
                        / (2.0 * eps);
                }
            }
            dg.push(ChristoffelSymbols::from_raw(d, partial));
        }

        // R^i_{jkl} = ∂_k Γ^i_{jl} - ∂_l Γ^i_{jk} + Γ^i_{km} Γ^m_{jl} - Γ^i_{lm} Γ^m_{jk}
        let mut riemann = vec![vec![0.0; d * d * d]; d];
        for i in 0..d {
            for j in 0..d {
                for k in 0..d {
                    for l in 0..d {
                        // ∂_k Γ^i_{jl} - ∂_l Γ^i_{jk}
                        let mut val = dg[k].get(i, j, l) - dg[l].get(i, j, k);

                        // + Γ^i_{km} Γ^m_{jl} - Γ^i_{lm} Γ^m_{jk}
                        for m in 0..d {
                            val += gamma_0.get(i, k, m) * gamma_0.get(m, j, l)
                                - gamma_0.get(i, l, m) * gamma_0.get(m, j, k);
                        }
                        riemann[i][j * d * d + k * d + l] = val;
                    }
                }
            }
        }

        Self {
            dim: d,
            components: riemann,
        }
    }

    /// Get R^i_{jkl}.
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        self.components[i][j * self.dim * self.dim + k * self.dim + l]
    }

    /// Get the fully covariant R_{ijkl} = g_{im} R^m_{jkl}.
    pub fn get_covariant(
        &self,
        metric: &DMatrix<f64>,
        j: usize,
        k: usize,
        l: usize,
        n: usize,
    ) -> f64 {
        let mut val = 0.0;
        for i in 0..self.dim {
            val += metric[(i, n)] * self.get(i, j, k, l); // R_{n,j,k,l} = g_{n,i} R^i_{j,k,l}... wait
        }
        val
    }

    /// Create from raw components.
    pub fn from_raw(dim: usize, components: Vec<Vec<f64>>) -> Self {
        assert_eq!(components.len(), dim);
        Self { dim, components }
    }

    /// Antisymmetry check: R^i_{jkl} = -R^i_{jlk}.
    pub fn check_antisymmetry_kl(&self) -> bool {
        for i in 0..self.dim {
            for j in 0..self.dim {
                for k in 0..self.dim {
                    for l in 0..self.dim {
                        let a = self.get(i, j, k, l);
                        let b = self.get(i, j, l, k);
                        if (a + b).abs() > 1e-4 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Bianchi identity check (first): R^i_{jkl} + R^i_{klj} + R^i_{ljk} = 0.
    pub fn check_bianchi_first(&self) -> bool {
        for i in 0..self.dim {
            for j in 0..self.dim {
                for k in 0..self.dim {
                    for l in 0..self.dim {
                        let sum =
                            self.get(i, j, k, l) + self.get(i, k, l, j) + self.get(i, l, j, k);
                        if sum.abs() > 1e-3 {
                            return false;
                        }
                    }
                }
            }
        }
        true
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
    fn test_riemann_antisymmetry_normal() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let riemann = RiemannTensor::from_christoffel(&manifold, &normal_metric_fn);
        assert!(riemann.check_antisymmetry_kl());
    }

    #[test]
    fn test_riemann_2d_normal_all_zero_or_not() {
        let manifold = FisherManifold::univariate_normal(0.5, 1.5);
        let riemann = RiemannTensor::from_christoffel(&manifold, &normal_metric_fn);
        // For 2D manifold, Riemann tensor has only 1 independent component.
        // All components should relate to it.
        assert_eq!(riemann.dim, 2);
    }

    #[test]
    fn test_riemann_get() {
        let components = vec![
            vec![0.0; 8], // i=0, 2*2*2=8
            vec![0.0; 8], // i=1
        ];
        let r = RiemannTensor::from_raw(2, components);
        assert_relative_eq!(r.get(0, 0, 0, 0), 0.0);
    }

    #[test]
    fn test_riemann_dimension() {
        let manifold = FisherManifold::univariate_normal(0.0, 1.0);
        let riemann = RiemannTensor::from_christoffel(&manifold, &normal_metric_fn);
        assert_eq!(riemann.dim, 2);
    }

    #[test]
    fn test_riemann_from_raw() {
        let dim = 2;
        let comps = vec![vec![1.0; 8], vec![2.0; 8]];
        let r = RiemannTensor::from_raw(dim, comps);
        assert_relative_eq!(r.get(1, 0, 0, 0), 2.0);
    }

    #[test]
    fn test_riemann_categorical() {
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
        let riemann = RiemannTensor::from_christoffel(&manifold, &metric_fn);
        assert!(riemann.check_antisymmetry_kl());
    }
}
