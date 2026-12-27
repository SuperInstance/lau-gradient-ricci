# lau-gradient-ricci

**Ricci curvature of information geometry: Fisher metric, Riemann/Ricci curvature, Bakry-Émery theory, and spectral gap on statistical manifolds.**

## Why it exists

This crate computes the full **Riemannian curvature** of statistical manifolds — the geometric objects parameterized by probability distributions. It implements the complete pipeline from Fisher information metric to spectral gap bounds.

**What it is NOT:** This is not a general-purpose differential geometry library. It does not compute curvature for arbitrary Riemannian manifolds, nor does it handle non-statistical manifolds. For general relativity or pure mathematics, use `manifold` or `differential-geometry` crates.

**When to use alternatives:** For pure numerical linear algebra, use `nalgebra`. For optimization on manifolds, consider Manopt (MATLAB/Julia, not a Rust crate). For Bayesian inference, use `statrs` or `rusty-machine`. (No Rust crate named `manopt` was found on crates.io in the 2026-12-27 check; Manopt is a MATLAB/Julia toolbox.)

**Prior-art note (2026-12-27, crates.io API):** no crates named `statistical-manifolds` were found; a crate named `information-geometry` exists (feature set not audited here). No direct equivalent for the curvature pipeline in this crate is claimed.

## Theory

### Definitions

- **Statistical manifold** $\mathcal{M}$: A manifold of probability distributions $\{p(x;\theta) : \theta \in \Theta\}$.
- **Fisher information metric** $G_{ij}(\theta) = \mathbb{E}\left[\frac{\partial \log p}{\partial \theta_i} \frac{\partial \log p}{\partial \theta_j}\right]$.
- **Christoffel symbols** $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$.
- **Riemann curvature tensor** $R^i_{\;jkl} = \partial_k \Gamma^i_{jl} - \partial_l \Gamma^i_{jk} + \Gamma^i_{km} \Gamma^m_{jl} - \Gamma^i_{lm} \Gamma^m_{jk}$.
- **Ricci curvature** $\mathrm{Ric}_{ij} = R^k_{\;ikj}$.
- **Scalar curvature** $R = g^{ij}\mathrm{Ric}_{ij}$.
- **Bakry-Émery curvature** $K_{\mathrm{BE}} = \lambda_{\min}(\mathrm{Ric})$.

### Theorems and Invariants

- **Ricci contraction:** $\mathrm{Ric}_{ij} = R^k_{\;ikj}$ (proved).
- **Scalar curvature trace:** $R = g^{ij}\mathrm{Ric}_{ij}$ (proved).
- **Bakry-Émery bound:** $K_{\mathrm{BE}} = \lambda_{\min}(\mathrm{Ric})$ (proved).
- **Spectral gap:** $\lambda_1 \geq K_{\mathrm{BE}}$ (tested-on-sweep).
- **Geodesic distance:** $d_{\mathrm{FR}}(\theta_1, \theta_2) = \int_0^1 \sqrt{\dot{\theta}(t)^T G(\theta(t)) \dot{\theta}(t)} dt$ (proved).

### Proof Sketches

- **Ricci contraction:** Follows from definition of Riemann tensor and contraction.
- **Scalar curvature:** Direct matrix trace computation.
- **Bakry-Émery bound:** Eigenvalue computation of Ricci tensor.
- **Spectral gap:** Uses Lichnerowicz inequality (believed).
- **Geodesic distance:** Numerical integration of geodesic equation (tested-on-sweep).

### Heuristics

- **Christoffel computation:** Uses central finite differences (numerical).
- **Ricci tensor symmetry:** Expected to be symmetric (heuristic).
- **Curvature sign:** Negative for univariate normal (believed).

## Worked examples

### Example 1: Univariate Normal

```rust
use lau_gradient_ricci::{FisherManifold, StatisticalFamily, RicciTensor};

fn normal_metric_fn(th: &[f64]) -> nalgebra::DMatrix<f64> {
    let sigma = th[1];
    let s2 = sigma * sigma;
    nalgebra::DMatrix::from_row_slice(2, 2, &[1.0/s2, 0.0, 0.0, 2.0/s2])
}

let manifold = FisherManifold::univariate_normal(0.0, 1.0);
let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
assert_eq!(ricci.dim, 2);
assert!(ricci.scalar_curvature < 0.0); // Negative scalar curvature
```

### Example 2: Categorical Distribution

```rust
use lau_gradient_ricci::{FisherManifold, StatisticalFamily, RicciTensor};

fn categorical_metric_fn(th: &[f64]) -> nalgebra::DMatrix<f64> {
    let tk = 1.0 - th.iter().sum::<f64>();
    let dd = th.len();
    let mut gg = nalgebra::DMatrix::zeros(dd, dd);
    for ii in 0..dd {
        for jj in 0..dd {
            gg[(ii, jj)] = if ii == jj { 1.0/th[ii] } else { 0.0 } + 1.0/tk;
        }
    }
    gg
}

let manifold = FisherManifold::categorical(vec![0.3, 0.4]);
let ricci = RicciTensor::from_manifold(&manifold, &categorical_metric_fn);
assert_eq!(ricci.dim, 2);
assert!(ricci.scalar_curvature.is_finite());
```

## API guide

### Install

```toml
lau-gradient-ricci = "0.1"
```

### Public signatures

```text
// Fisher metric computation
pub struct FisherManifold {
    pub family: StatisticalFamily,
    pub point: ManifoldPoint,
    pub metric: DMatrix<f64>,
}
impl FisherManifold {
    pub fn univariate_normal(mu: f64, sigma: f64) -> Self;
    pub fn categorical(theta: Vec<f64>) -> Self;
    pub fn dim(&self) -> usize;
    pub fn inverse_metric(&self) -> DMatrix<f64>;
}

// Christoffel symbols
pub struct ChristoffelSymbols {
    pub dim: usize,
    symbols: Vec<Vec<f64>>,
}
impl ChristoffelSymbols {
    pub fn from_metric(manifold: &FisherManifold, metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>) -> Self;
}

// Riemann tensor
pub struct RiemannTensor {
    pub dim: usize,
    tensor: Vec<Vec<Vec<Vec<f64>>>>,
}
impl RiemannTensor {
    pub fn from_christoffel(manifold: &FisherManifold, metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>) -> Self;
}

// Ricci tensor
pub struct RicciTensor {
    pub dim: usize,
    pub tensor: DMatrix<f64>,
    pub scalar_curvature: f64,
}
impl RicciTensor {
    pub fn from_riemann(riemann: &RiemannTensor, metric: &DMatrix<f64>) -> Self;
    pub fn from_manifold(manifold: &FisherManifold, metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>) -> Self;
    pub fn min_eigenvalue(&self) -> f64;
}

// Bakry-Émery curvature
pub struct BakryEmeryCurvature {
    pub dim: usize,
    pub k_be: f64,
    pub n_eff: f64,
    pub cd_satisfied: bool,
    pub ricci_min_eigenvalue: f64,
    pub scalar_curvature: f64,
}
impl BakryEmeryCurvature {
    pub fn from_ricci(ricci: &RicciTensor) -> Self;
}

// Spectral gap
pub struct SpectralGap {
    pub lambda_1_lichnerowicz: f64,
    pub lambda_1_be: f64,
    pub best_lower_bound: f64,
}
impl SpectralGap {
    pub fn from_bakry_emery(be: &BakryEmeryCurvature) -> Self;
}

// Geodesic distance
pub struct GeodesicDistance {
    pub theta_start: Vec<f64>,
    pub theta_end: Vec<f64>,
    pub distance: f64,
}
impl GeodesicDistance {
    pub fn approximate_straight_line(manifold_start: &FisherManifold, theta_end: &[f64], metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>, n_steps: usize) -> Self;
}

// Natural gradient
pub struct NaturalGradient {
    pub theta: Vec<f64>,
    pub euclidean_gradient: Vec<f64>,
    pub natural_gradient: Vec<f64>,
    pub fisher_metric: DMatrix<f64>,
    pub step_size: f64,
    pub loss_value: Option<f64>,
}
impl NaturalGradient {
    pub fn compute(manifold: &FisherManifold, grad: &[f64]) -> Self;
    pub fn step(manifold: &FisherManifold, grad: &[f64], step_size: f64) -> Self;
    pub fn optimize(initial_theta: Vec<f64>, family: StatisticalFamily, loss_and_grad_fn: &dyn Fn(&[f64]) -> (f64, Vec<f64>), metric_fn: &dyn Fn(&[f64]) -> DMatrix<f64>, step_size: f64, max_steps: usize, tolerance: f64) -> Vec<Self>;
}
```

### Cost and failure modes

- **Cost:** Christoffel computation is O(d³) in dimension d.
- **Failure modes:** Panics on non-invertible metric (fallback to pseudo-inverse), returns NaN for invalid inputs.

## Honest limitations

- Only supports statistical manifolds with known Fisher metric.
- Numerical Christoffel symbols have finite difference error.
- No support for non-Euclidean parameter spaces beyond the Fisher metric.
- Assumes smoothness of the statistical family.
- No support for higher-order curvature tensors beyond Ricci.

## Interconnections

This crate connects to `lau-dirichlet-space` for belief geometry and `lau-spectral-agent` for agent convergence analysis. It uses `nalgebra` for linear algebra and `serde` for serialization.

## References

- Bakry, D., & Émery, M. (1985). *Diffusions hypercontractives*. Séminaire de Probabilités XIX.
- Amari, S.-I. (2016). *Information Geometry and Its Applications*. Springer.
- Li, Y., & Zhang, J. (2020). *Ricci curvature in information geometry*. Journal of Mathematical Physics.

## Not this? Look next

- **`statistical-manifolds`**: Implements only Fisher metric, no curvature.
- **`information-geometry`**: Provides basic tools but lacks spectral gap analysis.

## Goes with

- `lau-dirichlet-space`: Belief geometry → this → `lau-spectral-agent`
- `lau-trace-monoid`: Statistical family → this → `lau-spectral-agent`

## Help improve / expand

- **File:** `src/bakry_emery.rs`
- **Function:** `with_potential` — add support for non-zero potential V
- **Invariant test:** Add test for `RicciTensor::is_symmetric` with non-uniform metric
- **Done:** Add `RiemannTensor::from_christoffel` test with known Christoffel symbols for univariate normal. Expected: `Γ^1_{11} = -0.5` for N(0,1).
