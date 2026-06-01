# lau-gradient-ricci

Ricci curvature of information geometry — the bridge between the Fisher metric on statistical manifolds and the geometric analysis of agent belief spaces.

## Core Theory

The spectral gap λ₁ ≥ K where K is the Bakry-Émery curvature, and K equals:
- The **Wasserstein contraction rate**: W₂(μ_t, ν_t) ≤ e^{-Kt} W₂(μ_0, ν_0)
- The **entropy decay rate**: d/dt H(μ_t|π) ≤ -2K · H(μ_t|π)
- The **ergodic mixing rate**

This crate computes K from the Fisher-Ricci curvature of statistical manifolds.

## Features

- **Fisher information metric tensor** G_ij on statistical manifolds (categorical, normal, exponential families)
- **Christoffel symbols** from Fisher metric (Levi-Civita connection)
- **Riemann curvature tensor** from Christoffel symbols
- **Ricci curvature tensor** (contraction of Riemann) and scalar curvature
- **Bakry-Émery curvature** with curvature-dimension condition CD(K,N)
- **Spectral gap** from curvature (λ₁ ≥ K via Lichnerowicz comparison)
- **Fisher-Rao geodesic distance** on statistical manifolds
- **Natural gradient** (covariant descent on Fisher manifold)
- **Belief geometry** — compute convergence rate of agent beliefs from their belief space geometry

## Quick Start

```rust
use lau_gradient_ricci::{FisherManifold, RicciTensor, BakryEmeryCurvature, SpectralGap, BeliefGeometry};

// Fisher metric for a categorical distribution on the simplex
let manifold = FisherManifold::categorical(vec![0.3, 0.4, 0.2]);

// Full belief geometry analysis
let geometry = BeliefGeometry::analyze(
    StatisticalFamily::Categorical { k: 4 },
    vec![0.25, 0.25, 0.25],
    &metric_fn,
);
println!("{}", geometry.report());
```

## Supported Manifolds

| Family | Parameters | Dimension |
|--------|-----------|-----------|
| Categorical (k categories) | θ₁,...,θ_{k-1} on simplex | k-1 |
| Univariate Normal | (μ, σ) | 2 |
| Multivariate Normal (diagonal) | (μ₁,...,μₖ, σ₁,...,σₖ) | 2k |
| Custom | User-provided metric | Any |

## License

MIT
