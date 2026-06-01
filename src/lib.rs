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

pub mod fisher;
pub mod christoffel;
pub mod riemann;
pub mod ricci;
pub mod bakry_emery;
pub mod spectral;
pub mod geodesic;
pub mod natural_gradient;
pub mod belief;

pub use fisher::{FisherManifold, StatisticalFamily};
pub use christoffel::ChristoffelSymbols;
pub use riemann::RiemannTensor;
pub use ricci::RicciTensor;
pub use bakry_emery::BakryEmeryCurvature;
pub use spectral::SpectralGap;
pub use geodesic::GeodesicDistance;
pub use natural_gradient::NaturalGradient;
pub use belief::BeliefGeometry;
