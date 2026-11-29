"""Tests for the allocation-free flux kernels, the packed CALPHAD grid,
reproducible initial states and CALPHAD file selection (no CALPHAD data needed)."""
import itertools

import numpy as np
import pandas as pd
import pytest

numba = pytest.importorskip("numba")


def _fields(shape, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.dirichlet(np.ones(5), size=shape)[..., 1:].copy()
    M = 10.0 ** rng.uniform(-21, -19, size=(*shape, 5))
    mu = rng.normal(0.0, 1e4, size=(*shape, 4))
    return X, M, mu


def _reference_divergence(X, M, mu, dx):
    """NumPy reference: dX/dt = Σ_d (L₊ g₊ − L₋ g₋)/dx with explicit face matrices."""
    from phasefield5d.solver.mobility import calculate_mobility_matrix_pm
    from phasefield5d.solver.operators import calculate_gradients_pm
    Lp, Lm = calculate_mobility_matrix_pm(X, M)
    gp, gm = calculate_gradients_pm(mu, dx)
    Jp = np.einsum("...ab,...b->...a", Lp, gp)
    Jm = np.einsum("...ab,...b->...a", Lm, gm)
    return (Jp - Jm).sum(axis=0) / dx


# ---------------------------------------------------------------------------
# Flux kernels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim,n", [(1, 64), (2, 16), (3, 8)])
def test_divergence_from_mu_matches_numpy_reference(dim, n):
    from phasefield5d.solver.fluxes import get_divergence_from_mu_function
    X, M, mu = _fields((n,) * dim)
    dx = 1e-9
    out = np.empty_like(X)
    get_divergence_from_mu_function(dim)(X, M, mu, 1.0 / dx, out)
    ref = _reference_divergence(X, M, mu, dx)
    np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-12 * np.abs(ref).max())


@pytest.mark.parametrize("dim,n", [(1, 64), (2, 16), (3, 8)])
def test_kernel_variants_agree_and_conserve_mass(dim, n):
    from phasefield5d.solver.fluxes import (
        get_divergence_from_mu_function, get_divergence_direct_function, get_flux_function)
    from phasefield5d.solver.operators import calculate_gradients_pm
    X, M, mu = _fields((n,) * dim, seed=1)
    dx = 2e-9
    a = np.empty_like(X)
    b = np.empty_like(X)
    get_divergence_from_mu_function(dim)(X, M, mu, 1.0 / dx, a)
    gp, gm = calculate_gradients_pm(mu, dx)
    get_divergence_direct_function(dim)(X, M, gp, gm, 1.0 / dx, b)
    fp, fm = np.empty_like(gp), np.empty_like(gp)
    get_flux_function(dim)(X, M, gp, gm, fp, fm)
    c = (fp - fm).sum(axis=0) / dx
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-14 * np.abs(a).max())
    # Periodic, conservative scheme: Σ dX/dt = 0 per component
    axes = tuple(range(dim))
    assert np.all(np.abs(a.sum(axis=axes)) <= 1e-10 * np.abs(a).sum(axis=axes))


# ---------------------------------------------------------------------------
# Packed simplex grid
# ---------------------------------------------------------------------------

def _synthetic_table(step, n_props=9, seed=0):
    N = int(round(1.0 / step))
    rows = [(a, b, c, d)
            for a, b, c in itertools.product(range(N + 1), repeat=3) if a + b + c <= N
            for d in range(N - a - b - c + 1)]
    coords = np.array(rows, dtype=float) * step
    vals = np.random.default_rng(seed).normal(size=(len(rows), n_props))
    return pd.DataFrame(np.hstack([coords, vals]))


def test_simplex_grid_matches_dense_grid():
    from phasefield5d.solver.interpolation import (
        build_4d_grid, build_simplex_grid, build_calphad_kdtree, interpolator_nb)
    from math import comb
    step = 0.05
    df = _synthetic_table(step)
    _, dense = build_4d_grid(df, step)
    packed = build_simplex_grid(df, step)
    assert packed.values.shape[0] == comb(20 + 4, 4)
    assert packed.shape == dense.shape
    tree, cv = build_calphad_kdtree(df)
    rng = np.random.default_rng(2)
    X = rng.dirichlet(np.ones(5), size=5000)[:, 1:]
    X[:500] = rng.dirichlet(np.full(5, 0.1), size=500)[:, 1:]     # near faces / edges
    np.testing.assert_array_equal(
        interpolator_nb(X, packed, step, tree, cv),
        interpolator_nb(X, dense, step, tree, cv),
    )
    # node() lookup agrees with the dense array
    for idx in [(0, 0, 0, 0), (3, 4, 5, 6), (20, 0, 0, 0), (0, 0, 0, 20)]:
        np.testing.assert_array_equal(packed.node(*idx), dense[idx])
    assert np.isnan(packed.node(10, 10, 1, 0)).all()   # outside the simplex


def test_simplex_kernel_never_reads_outside_simplex():
    """Points the sum-mask lets through but whose hypercube leaves the simplex
    (possible with negative components) must go to the KD-tree fallback."""
    from phasefield5d.solver.interpolation import (
        build_simplex_grid, build_calphad_kdtree, interpolator_nb)
    step = 0.1
    df = _synthetic_table(step)
    packed = build_simplex_grid(df, step)
    tree, cv = build_calphad_kdtree(df)
    X = np.array([[0.95, -0.05, -0.05, -0.05]])     # Σ = 0.8 passes the sum mask
    out = interpolator_nb(X, packed, step, tree, cv)
    assert np.isfinite(out).all()
    _, nn = tree.query(X)
    np.testing.assert_array_equal(out, cv[nn])


# ---------------------------------------------------------------------------
# Initial state: seed and load_path
# ---------------------------------------------------------------------------

def test_fluctuations_reproducible_with_seed():
    from phasefield5d.solver.system import apply_fluctuations
    X0 = np.array([0.1, 0.2, 0.3, 0.2])
    a = apply_fluctuations(X0, (32, 32), 1e-5, rng=np.random.default_rng(7))
    b = apply_fluctuations(X0, (32, 32), 1e-5, rng=np.random.default_rng(7))
    c = apply_fluctuations(X0, (32, 32), 1e-5, rng=np.random.default_rng(8))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    # zero-mean over 5 species: |noise| ≤ (1 + 4/5)·amplitude
    assert np.abs(a - X0).max() <= 1.8e-5


def test_config_seed_always_recorded():
    from phasefield5d.solver.config import parse_args_to_config
    assert parse_args_to_config(["--seed", "42"]).seed == 42
    s = parse_args_to_config([]).seed
    assert isinstance(s, int) and s >= 0


def test_load_initial_state_from_file_and_run_dir(tmp_path):
    from phasefield5d.solver.io import save_current_state
    from phasefield5d.solver.modifiers import load_initial_state
    (tmp_path / "data").mkdir()
    X = np.random.default_rng(0).random((16, 4)) * 0.2
    save_current_state(str(tmp_path), 0, 1.5e-3, 0.0, X, postfix="_initial")
    for p in (tmp_path, tmp_path / "data" / "step_000000000_initial.npz"):
        comp, dt = load_initial_state(str(p))
        np.testing.assert_array_equal(comp, X)
        assert dt == 1.5e-3
    with pytest.raises(FileNotFoundError):
        load_initial_state(str(tmp_path / "nope"))


# ---------------------------------------------------------------------------
# CALPHAD file selection
# ---------------------------------------------------------------------------

def test_find_calphad_file_exact_temperature(tmp_path):
    from phasefield5d.thermodynamics.io import find_calphad_file
    for name in ("tchea4_mobfe5_873k_n100.dat", "tchea4_mobfe5_1873k_n100.dat",
                 "tchea4_mobfe5_723k_n100.dat", "tchea4_elemental_gibbs_free_energy.csv"):
        (tmp_path / name).write_text("")
    assert find_calphad_file("873K", tmp_path).endswith("tchea4_mobfe5_873k_n100.dat")
    assert find_calphad_file("1873k", tmp_path).endswith("tchea4_mobfe5_1873k_n100.dat")
    with pytest.raises(FileNotFoundError):
        find_calphad_file("73k", tmp_path)
    (tmp_path / "FeMnNiCoCu_fcc_873K.txt").write_text("")
    with pytest.raises(ValueError, match="Several files"):
        find_calphad_file("873k", tmp_path)


# ---------------------------------------------------------------------------
# Parallel element-wise updates on strided views
# ---------------------------------------------------------------------------

def test_strided_update_kernels_match_numpy():
    from phasefield5d.solver.operators import subtract_scaled, add_outer, add_scaled
    rng = np.random.default_rng(3)
    buf = rng.normal(size=(24, 20, 9))
    mu = buf[..., :4]                      # strided view, like the solver's μ
    lap = rng.normal(size=(24, 20, 4))
    kappa = rng.random((1, 4))
    s = rng.normal(size=(24, 20))
    l = rng.normal(size=4)

    expected = mu - lap * kappa
    subtract_scaled(mu, kappa, lap)
    np.testing.assert_array_equal(mu, expected)

    expected = mu + s[..., None] * l
    add_outer(mu, s, l)
    np.testing.assert_array_equal(mu, expected)

    X = rng.random((24, 20, 4))
    dX = rng.normal(size=X.shape)
    expected = X + dX * 0.37
    add_scaled(X, dX, 0.37)
    np.testing.assert_array_equal(X, expected)
