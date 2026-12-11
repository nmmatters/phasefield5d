"""Tests for phasefield5d.analysis.correlation (1D and 2D fields)."""
import numpy as np
import pytest

from phasefield5d.analysis.correlation import (
    analyze_time_resolved_correlations,
    load_results,
    save_results,
    spatial_corr_matrix,
    spatial_corr_matrix_1d,
    spatial_corr_matrix_2d,
    spectra,
)


def _random_field(shape, n_comp=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(*shape, n_comp))


def test_2d_zero_lag_is_normalized_covariance():
    Y = _random_field((24, 32))
    C = spatial_corr_matrix_2d(Y, max_lag=4)
    Yc = (Y - Y.mean(axis=(0, 1))).reshape(-1, Y.shape[-1])
    expected = np.corrcoef(Yc.T)
    np.testing.assert_allclose(C[0], expected, atol=1e-12)
    np.testing.assert_allclose(C, np.transpose(C, (0, 2, 1)), atol=1e-12)


def test_2d_shell_average_of_field_varying_along_x_only():
    # X(x, y) = f(x): along y the field is constant (correlation 1). The ℓ = 1
    # shell (|r| rounds to 1) holds (±1,0) and (±1,±1) with C_1d(1), and (0,±1) with 1.
    f = _random_field((40,), n_comp=2, seed=1)
    Y = np.repeat(f[:, None, :], 40, axis=1)
    C2 = spatial_corr_matrix_2d(Y, max_lag=2)
    C1 = spatial_corr_matrix_1d(f, max_lag=2)
    for c in range(2):
        np.testing.assert_allclose(C2[1, c, c], (6.0 * C1[1, c, c] + 2.0) / 8.0, atol=1e-12)


def test_2d_power_spectrum_peaks_at_wavelength():
    n, dx, period = 64, 1e-9, 8
    x = np.arange(n)
    wave = np.cos(2 * np.pi * x / period)
    Y = np.stack([wave[:, None] + 0 * x[None, :],
                  np.cos(2 * np.pi * x / period)[None, :] + 0 * x[:, None]], axis=-1)
    k, R_kij, S_kii = spectra(Y, dx=dx)
    assert k.shape == (n // 2 + 1,)
    k_peak = 2 * np.pi / (period * dx)
    for c in range(2):
        assert np.isclose(k[np.argmax(S_kii[:, c])], k_peak)
    np.testing.assert_allclose(np.diagonal(R_kij[1:], axis1=1, axis2=2)[S_kii[1:] > 1e-6 * S_kii.max()], 1.0)


def test_dispatch_and_periodic_flag():
    assert spatial_corr_matrix(_random_field((50,)), max_lag=5).shape == (6, 3, 3)
    assert spatial_corr_matrix(_random_field((16, 20)), max_lag=None).shape == (5, 3, 3)
    with pytest.raises(ValueError):
        spatial_corr_matrix_2d(_random_field((16, 16)), periodic=False)
    with pytest.raises(ValueError):
        spatial_corr_matrix(_random_field((4, 4, 4)))


@pytest.mark.parametrize("shape", [(64,), (32, 32)])
def test_time_resolved_analysis_1d_and_2d(tmp_path, shape):
    rng = np.random.default_rng(3)
    states = [(1, 2.0, 1.0, 0.2 + 0.01 * rng.normal(size=(*shape, 4))),
              (0, 0.0, 1.0, 0.2 + 0.01 * rng.normal(size=(*shape, 4)))]   # out of order

    def iter_states(_):
        yield from states

    def to_full(X):
        return np.concatenate([1.0 - X.sum(axis=-1, keepdims=True), X], axis=-1)

    res = analyze_time_resolved_correlations(
        None, iter_states, to_full, dx=1e-9, compute_kspace=True)
    assert res["ndim"] == len(shape)
    np.testing.assert_array_equal(res["time"], [0.0, 2.0])
    n_lag = min(shape) // 4 + 1
    assert res["C_lij"].shape == (2, n_lag, 5, 5)
    assert res["S_kii"].shape == (2, min(shape) // 2 + 1, 5)

    path = tmp_path / "corr.npz"
    res["elements"] = ["Fe", "Mn", "Ni", "Co", "Cu"]
    save_results(res, path)
    loaded = load_results(path)
    assert loaded["ndim"] == len(shape)
    np.testing.assert_allclose(loaded["C_lij"], res["C_lij"])
