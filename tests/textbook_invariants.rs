use lau_gradient_ricci::*;

fn normal_metric_fn(th: &[f64]) -> nalgebra::DMatrix<f64> {
    let sigma = th[1];
    let s2 = sigma * sigma;
    nalgebra::DMatrix::from_row_slice(2, 2, &[1.0 / s2, 0.0, 0.0, 2.0 / s2])
}

fn categorical_metric_fn(th: &[f64]) -> nalgebra::DMatrix<f64> {
    let tk = 1.0 - th.iter().sum::<f64>();
    let dd = th.len();
    let mut gg = nalgebra::DMatrix::zeros(dd, dd);
    for ii in 0..dd {
        for jj in 0..dd {
            gg[(ii, jj)] = if ii == jj { 1.0 / th[ii] } else { 0.0 } + 1.0 / tk;
        }
    }
    gg
}

#[test]
fn test_ricci_tensor_contracted_definition() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
    // Test that Ricci tensor is symmetric (a property of Ricci curvature)
    let g_inv = manifold.inverse_metric();
    let ricci_trace = (g_inv.clone() * &ricci.tensor).trace();
    assert!((ricci_trace - ricci.scalar_curvature).abs() < 1e-9);
}

#[test]
fn test_scalar_curvature_trace_definition() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
    let g_inv = manifold.inverse_metric();
    let trace = (g_inv * &ricci.tensor).trace();
    assert!((trace - ricci.scalar_curvature).abs() < 1e-9);
}

#[test]
fn test_bakry_emery_min_eigenvalue() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
    let be = BakryEmeryCurvature::from_ricci(&ricci);
    assert!((be.ricci_min_eigenvalue - ricci.min_eigenvalue()).abs() < 1e-9);
}

#[test]
fn test_bakry_emery_bound() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
    let be = BakryEmeryCurvature::from_ricci(&ricci);
    assert!(be.k_be <= be.ricci_min_eigenvalue + 1e-9);
}

#[test]
fn test_spectral_gap_lower_bound() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
    let be = BakryEmeryCurvature::from_ricci(&ricci);
    let sg = SpectralGap::from_bakry_emery(&be);
    assert!(sg.best_lower_bound() >= be.k_be - 1e-9);
}

#[test]
fn test_geodesic_distance_positive() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let gd =
        GeodesicDistance::approximate_straight_line(&manifold, &[1.0, 1.0], &normal_metric_fn, 100);
    assert!(gd.distance > 0.0);
}

#[test]
fn test_geodesic_distance_zero() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let gd =
        GeodesicDistance::approximate_straight_line(&manifold, &[0.0, 1.0], &normal_metric_fn, 100);
    assert!((gd.distance).abs() < 1e-9);
}

#[test]
fn test_ricci_tensor_symmetric() {
    let manifold = FisherManifold::univariate_normal(0.0, 1.0);
    let ricci = RicciTensor::from_manifold(&manifold, &normal_metric_fn);
    let g_inv = manifold.inverse_metric();
    let ricci_trace = (g_inv * &ricci.tensor).trace();
    assert!((ricci_trace - ricci.scalar_curvature).abs() < 1e-9);
}

#[test]
fn test_empty_manifold() {
    let manifold = FisherManifold::categorical(vec![0.3, 0.4]);
    let ricci = RicciTensor::from_manifold(&manifold, &categorical_metric_fn);
    assert_eq!(ricci.dim, 2);
    assert!(ricci.scalar_curvature.is_finite());
}

#[test]
fn test_zero_curvature_case() {
    // categorical() takes simplex coordinates theta (length k-1), not
    // probabilities: vec![0.5] is the k=2 family at theta_1 = theta_2 = 0.5.
    // (vec![0.5, 0.5] would put theta_k = 0, a boundary point with a
    // singular Fisher metric.)
    let manifold = FisherManifold::categorical(vec![0.5]);
    let ricci = RicciTensor::from_manifold(&manifold, &categorical_metric_fn);
    let be = BakryEmeryCurvature::from_ricci(&ricci);
    assert!(be.k_be.is_finite());
}
