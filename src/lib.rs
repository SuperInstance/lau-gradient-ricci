// Deliberate allows (STANDARDS): the tensor kernels index with the loop
// variables because the code mirrors index notation (R^i_{jkl}, partial[i][jl]);
// iterator rewrites would obscure the formulas. type_complexity: the natural-
// gradient solver takes two closures whose full types are the API.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]
#![doc = include_str!("../README.md")]
//! # lau-gradient-ricci
//!
//! Ricci curvature of information geometry — the bridge between the Fisher metric
//! on statistical manifolds and the geometric analysis of agent belief spaces.
//!
//! ## Core Results
//!
//! The spectral gap λ₁ ≥ K where K is the Bakry-Émery curvature, and K equals:
//! - the Wasserstein contraction rate
//! - the entropy decay rate
//! - the ergodic mixing rate
//!
//! This crate computes K from the Fisher-Ricci curvature.

pub mod bakry_emery;
pub mod belief;
pub mod christoffel;
pub mod fisher;
pub mod geodesic;
pub mod natural_gradient;
pub mod ricci;
pub mod riemann;
pub mod spectral;

pub use bakry_emery::BakryEmeryCurvature;
pub use belief::BeliefGeometry;
pub use christoffel::ChristoffelSymbols;
pub use fisher::{FisherManifold, StatisticalFamily};
pub use geodesic::GeodesicDistance;
pub use natural_gradient::NaturalGradient;
pub use ricci::RicciTensor;
pub use riemann::RiemannTensor;
pub use spectral::SpectralGap;
