# lau-gradient-ricci

**Ricci curvature of information geometry: Fisher metric, Riemann/Ricci curvature, Bakry–Émery theory, and spectral gap on statistical manifolds.**

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 2021](https://img.shields.io/badge/edition-2021-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2021/)

---

## What This Does

`lau-gradient-ricci` computes the full **Riemannian curvature** of statistical manifolds — the geometric objects parameterized by probability distributions. The crate implements the complete pipeline:

- **Fisher information metric** — the Riemannian metric $G_{ij}(\theta) = \mathbb{E}\left[\frac{\partial \log p}{\partial \theta_i} \frac{\partial \log p}{\partial \theta_j}\right]$ on parameter space
- **Christoffel symbols** — the Levi-Civita connection coefficients $\Gamma^k_{ij}$ computed via finite differences
- **Riemann curvature tensor** — the 4-index tensor $R^i_{\;jkl}$ measuring how parallel transport depends on the path
- **Ricci curvature** — the contraction $\mathrm{Ric}_{ij} = R^k_{\;ikj}$ capturing volume distortion
- **Scalar curvature** — the full trace $R = g^{ij}\mathrm{Ric}_{ij}$
- **Bakry–Émery curvature** — the curvature-dimension condition $\mathrm{CD}(K, N)$ for the diffusion operator
- **Spectral gap** — lower bounds on $\lambda_1$ via Lichnerowicz ($\lambda_1 \geq K \cdot \frac{N}{N-1}$) and Bakry–Émery
- **Geodesic distance** — Fisher–Rao distance via numerical integration of the geodesic equation
- **Natural gradient** — the Riemannian gradient $\tilde{\nabla} L = G^{-1} \nabla L$ for optimization on the manifold
- **Belief geometry** — curvature analysis applied to belief states (probability distributions over latent variables)

This crate is the geometric engine in the stack:

```
lau-dirichlet-space  →  lau-gradient-ricci  →  lau-spectral-agent
                  ↘  lau-trace-monoid  ↗
```

---

## Key Idea

A **statistical manifold** is the set of probability distributions $\{p(x;\theta) : \theta \in \Theta\}$ equipped with the **Fisher information metric**:

$$g_{ij}(\theta) = \mathbb{E}_{x \sim p(\cdot;\theta)} \left[ \frac{\partial \log p(x;\theta)}{\partial \theta_i} \cdot \frac{\partial \log p(x;\theta)}{\partial \theta_j} \right]$$

This makes parameter space into a Riemannian manifold. The curvature of this manifold has direct statistical meaning:

- **Positive Ricci curvature** → nearby distributions converge under the heat flow (mixing is fast)
- **Negative Ricci curvature** → distributions diverge (sensitive to perturbation)
- **Bakry–Émery curvature bound** $K$ → spectral gap $\lambda_1 \geq K$ → convergence rate is $\mathcal{O}(e^{-Kt})$

The natural gradient $\tilde{\nabla} L = G^{-1} \nabla L$ accounts for the geometry: it points in the steepest-descent direction *on the manifold*, not in Euclidean parameter space.

---

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
lau-gradient-ricci = "0.1"
```

Or clone directly:

```bash
git clone https://github.com/SuperInstance/lau-gradient-ricci.git
```

### Dependencies

| Crate | Purpose |
|-------|---------|
| [`nalgebra`](https://crates.io/crates/nalgebra) `0.33` | Linear algebra, eigendecomposition, matrix operations |
| [`serde`](https://crates.io/crates/serde) `1` | Serialization of all geometric objects |
| [`num-traits`](https://crates.io/crates/num-traits) `0.2` | Numeric trait abstractions |

### Dev Dependencies

- [`approx`](https://crates.io/crates/approx) `0.5` — floating-point assertions in tests

---

## Quick Start

```rust
use lau_gradient_ricci::{
    FisherManifold, StatisticalFamily,
    ChristoffelSymbols, RiemannTensor, RicciTensor,
    BakryEmeryCurvature, SpectralGap,
    GeodesicDistance, NaturalGradient,
};

// 1. Create a Fisher manifold for the univariate normal family N(μ, σ²)
let manifold = FisherManifold::univariate_normal(0.0, 1.0);
// Parameters: θ = (μ, σ) at (0, 1)

// 2. The Fisher metric
// G = diag(1/σ², 2/σ²) = diag(1, 2) for N(0,1)
let metric_fn = |th: &[f64]| {
    let s2 = th[1] * th[1];
    nalgebra::DMatrix::from_row_slice(2, 2, &[1.0/s2, 0.0, 0.0, 2.0/s2])
};

// 3. Compute Christoffel symbols via finite differences
let christoffel = ChristoffelSymbols::compute(&manifold, &metric_fn);

// 4. Riemann curvature tensor
let riemann = RiemannTensor::from_christoffel(&christoffel);

// 5. Ricci curvature
let ricci = RicciTensor::from_riemann(&riemann, &manifold.metric);
println!("Scalar curvature: {}", ricci.scalar_curvature);
// For N(μ,σ) parameterization: R = -1 (constant negative curvature)

// 6. Bakry–Émery curvature → spectral gap
let be = BakryEmeryCurvature::from_ricci(&ricci);
let spectral = SpectralGap::from_bakry_emery(&be);
println!("λ₁ ≥ {}", spectral.best_lower_bound());
println!("Convergence half-life: {:.4}", spectral.convergence_half_life());

// 7. Natural gradient descent
let loss_fn = |th: &[f64]| -> (f64, Vec<f64>) {
    let l = (th[0] - 2.0).powi(2) + (th[1] - 1.0).powi(2);
    let g = vec![2.0*(th[0]-2.0), 2.0*(th[1]-1.0)];
    (l, g)
};
let trajectory = NaturalGradient::optimize(
    vec![0.0, 2.0],  // initial θ
    StatisticalFamily::MultivariateNormal { dim: 1 },
    &loss_fn, &metric_fn, 0.1, 100, 1e-8,
);

// 8. Geodesic distance (Fisher–Rao)
let geo = GeodesicDistance::new(&manifold);
let d = geo.distance(&[0.0, 1.0], &[1.0, 1.0]);
```

---

## API Reference

### `fisher` — `FisherManifold`, `StatisticalFamily`

| Method | Description |
|--------|-------------|
| `FisherManifold::univariate_normal(mu, sigma)` | $\mathcal{N}(\mu, \sigma^2)$ with parameters $(\mu, \sigma)$ |
| `FisherManifold::categorical(probs)` | Categorical distribution with $k-1$ free parameters |
| `FisherManifold::multivariate_normal(mean, cov)` | MVN with full covariance |
| `.metric` | The Fisher information matrix $G(\theta)$ |
| `.params` | Current parameter values |
| `.family` | The `StatisticalFamily` enum |
| `.kl_divergence(other)` | $D_{\mathrm{KL}}(p_\theta \| p_{\theta'})$ |
| `.fisher_rao_distance(other)` | Approximate geodesic distance |

### `christoffel` — `ChristoffelSymbols`

| Method | Description |
|--------|-------------|
| `compute(manifold, metric_fn)` | Compute $\Gamma^k_{ij}$ via central finite differences |
| `get(i, j, k)` | Access $\Gamma^k_{ij}$ |
| `.dim` | Manifold dimension |

### `riemann` — `RiemannTensor`

| Method | Description |
|--------|-------------|
| `from_christoffel(christoffel)` | Compute $R^i_{\;jkl}$ from Christoffel symbols |
| `get(i, j, k, l)` | Access $R^i_{\;jkl}$ |
| `.dim` | Manifold dimension |

### `ricci` — `RicciTensor`

| Method | Description |
|--------|-------------|
| `from_riemann(riemann, metric)` | Contract: $\mathrm{Ric}_{ij} = R^k_{\;ikj}$ |
| `from_manifold(manifold, metric_fn)` | Full pipeline: Fisher → Christoffel → Riemann → Ricci |
| `get(i, j)` | Access $\mathrm{Ric}_{ij}$ |
| `.scalar_curvature` | $R = g^{ij}\mathrm{Ric}_{ij}$ |
| `is_symmetric(tol)` | Verify $\mathrm{Ric}_{ij} = \mathrm{Ric}_{ji}$ |
| `min_eigenvalue()` | Minimum eigenvalue of Ricci tensor |
| `sectional_curvature_2d()` | For 2D: $K = R/2$ |

### `bakry_emery` — `BakryEmeryCurvature`

| Method | Description |
|--------|-------------|
| `from_ricci(ricci)` | Compute $K_{\mathrm{BE}} = \lambda_{\min}(\mathrm{Ric})$ |
| `.k_be` | Bakry–Émery curvature lower bound |
| `.n_eff` | Effective dimension $N$ |
| `.cd_satisfied` | Whether $\mathrm{CD}(K, N)$ holds |
| `log_sobolev_constant()` | $\alpha = K / 2$ (Bakry–Émery log-Sobolev bound) |
| `poincare_constant()` | $1/\lambda_1 \leq 1/K$ |

### `spectral` — `SpectralGap`

| Method | Description |
|--------|-------------|
| `from_bakry_emery(be)` | Derive spectral gap bounds from Bakry–Émery curvature |
| `.lambda_1_lichnerowicz` | Lichnerowicz bound: $\lambda_1 \geq K \cdot \frac{N}{N-1}$ |
| `.lambda_1_be` | Bakry–Émery bound: $\lambda_1 \geq K$ |
| `best_lower_bound()` | Tightest known bound |
| `convergence_rate()` | $\lambda_1$ — the exponential convergence rate |
| `convergence_half_life()` | $\ln 2 / \lambda_1$ |
| `time_to_accuracy(ε)` | Time for $\|\mu_t - \pi\|_{\mathrm{TV}} \leq \varepsilon$ |
| `wasserstein_mixing_time(ε)` | Time for $W_2(\mu_t, \pi) \leq \varepsilon$ |
| `summary()` | Human-readable spectral analysis |

### `geodesic` — `GeodesicDistance`

| Method | Description |
|--------|-------------|
| `new(manifold)` | Initialize geodesic solver |
| `distance(θ1, θ2)` | Fisher–Rao distance via numerical geodesic integration |
| `geodesic_path(θ1, θ2, steps)` | Discretized geodesic curve |

### `natural_gradient` — `NaturalGradient`

| Method | Description |
|--------|-------------|
| `compute(manifold, euclidean_grad)` | $\tilde{\nabla} L = G^{-1} \nabla L$ |
| `step(manifold, grad, lr)` | Single natural gradient step: $\theta \leftarrow \theta - \eta \cdot \tilde{\nabla} L$ |
| `optimize(θ0, family, loss, metric_fn, lr, max_iter, tol)` | Full optimization loop |
| `riemannian_norm()` | $\|\tilde{\nabla} L\|_G = \sqrt{\nabla L^\top G^{-1} \nabla L}$ |
| `gradient_angle()` | Angle between Euclidean and natural gradients |

### `belief` — Belief Geometry

Curvature analysis applied to belief states: the manifold of probability distributions that an agent maintains as beliefs.

---

## How It Works

The computation follows the standard Riemannian geometry pipeline, applied to the Fisher metric:

```
Statistical family p(x; θ)
        │
        ▼
Fisher metric G_ij(θ) = E[∂_i log p · ∂_j log p]
        │
        ▼
Christoffel symbols Γ^k_ij = ½ g^{kl}(∂_i g_{jl} + ∂_j g_{il} - ∂_l g_{ij})
        │
        ▼
Riemann tensor R^i_{jkl} = ∂_k Γ^i_{jl} - ∂_l Γ^i_{jk} + Γ^i_{km} Γ^m_{jl} - Γ^i_{lm} Γ^m_{jk}
        │
        ▼
Ricci tensor Ric_ij = R^k_{ikj}     Scalar curvature R = g^{ij} Ric_ij
        │
        ▼
Bakry–Émery K_BE = λ_min(Ric)     Spectral gap λ₁ ≥ K_BE
        │
        ▼
Convergence rate, mixing time, log-Sobolev constant
```

### Numerical Methods

- **Christoffel symbols**: Computed via central finite differences of the metric:

$$\frac{\partial g_{ij}}{\partial \theta_k} \approx \frac{g_{ij}(\theta + \varepsilon e_k) - g_{ij}(\theta - \varepsilon e_k)}{2\varepsilon}$$

- **Geodesic distance**: Numerical integration of the geodesic equation $\ddot{\theta}^k + \Gamma^k_{ij}\dot{\theta}^i\dot{\theta}^j = 0$ using Simpson's rule for arc length:

$$d(\theta_1, \theta_2) = \int_0^1 \sqrt{\dot{\gamma}(t)^\top G(\gamma(t)) \dot{\gamma}(t)} \, dt$$

- **Eigendecomposition**: Uses `nalgebra`'s symmetric eigenvalue solver for the Ricci tensor and Laplacian.

### Supported Families

| Family | Parameters | Fisher Metric |
|--------|-----------|---------------|
| Univariate Normal | $(\mu, \sigma)$ | $G = \mathrm{diag}(1/\sigma^2, 2/\sigma^2)$ |
| Categorical | $(p_1, \ldots, p_{k-1})$ | $G_{ij} = \delta_{ij}/p_i + 1/p_k$ |
| Multivariate Normal | $(\mu, \Sigma)$ | Block diagonal (mean × covariance) |

### Verified Properties

The test suite (77 tests) verifies:

- **Ricci symmetry**: $\mathrm{Ric}_{ij} = \mathrm{Ric}_{ji}$ ✓
- **Normal scalar curvature**: For $\mathcal{N}(\mu, \sigma)$ parameterization, $R \approx -1$ (negative curvature, hyperbolic geometry) ✓
- **Spectral gap bounds**: $\lambda_1 \geq K_{\mathrm{BE}}$ ✓
- **Natural gradient convergence**: Optimizer converges to correct minima ✓

---

## The Math

### Fisher Information Metric

For a parametric family $\{p(x;\theta)\}$, the Fisher information matrix is:

$$G_{ij}(\theta) = \int p(x;\theta) \frac{\partial \log p(x;\theta)}{\partial \theta_i} \frac{\partial \log p(x;\theta)}{\partial \theta_j} dx$$

This is the unique metric that makes the score function $\nabla_\theta \log p$ into an isometry between the tangent space and $L^2(p_\theta)$.

### Christoffel Symbols

The Levi-Civita connection (unique torsion-free metric connection):

$$\Gamma^k_{ij} = \frac{1}{2} g^{kl}\left(\frac{\partial g_{jl}}{\partial \theta_i} + \frac{\partial g_{il}}{\partial \theta_j} - \frac{\partial g_{ij}}{\partial \theta_l}\right)$$

### Riemann Curvature Tensor

$$R^i_{\;jkl} = \frac{\partial \Gamma^i_{jl}}{\partial \theta_k} - \frac{\partial \Gamma^i_{jk}}{\partial \theta_l} + \Gamma^i_{km}\Gamma^m_{jl} - \Gamma^i_{lm}\Gamma^m_{jk}$$

This measures the failure of parallel transport to be path-independent.

### Bakry–Émery Curvature

The Bakry–Émery curvature $K_{\mathrm{BE}}$ is the largest $K$ such that the curvature-dimension condition $\mathrm{CD}(K, N)$ holds:

$$\mathrm{Ric} + \mathrm{Hess}(V) \geq K \cdot G$$

where $V = -\log p$ is the potential and $N$ is the effective dimension.

### Spectral Gap Bounds

**Lichnerowicz** (for $\mathrm{CD}(K, N)$ with $N > 1$):

$$\lambda_1 \geq K \cdot \frac{N}{N - 1}$$

**Bakry–Émery** (general):

$$\lambda_1 \geq K$$

### Natural Gradient

The steepest descent direction on the manifold is:

$$\tilde{\nabla} L = G^{-1} \nabla L$$

This accounts for the local geometry: a unit change in $\theta$ costs different amounts in different directions, weighted by the Fisher metric.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

## Proving ground

Measured on the ProArt proving ground, 2026-12-27:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 77 passed, 0 failed.
- cargo clippy --all-targets: rc=101, 22 warning lines.
- no example/bench in repo; test counts above are the measured record.
