"""Smoke tests — check imports and basic numerical behaviour without CALPHAD data."""
import numpy as np
import pytest


def _has_numba() -> bool:
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


requires_numba = pytest.mark.skipif(
    not _has_numba(),
    reason="numba not installed — install with: pip install numba",
)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

@requires_numba
def test_laplacian_1d():
    from phasefield5d.solver.operators import calculate_laplacian
    c = np.random.rand(32, 2)
    L = calculate_laplacian(c, 1.0)
    assert L.shape == c.shape
    # periodic, so the sum must be zero
    np.testing.assert_allclose(L.sum(axis=0), 0.0, atol=1e-10)


@requires_numba
def test_laplacian_2d():
    from phasefield5d.solver.operators import calculate_laplacian
    c = np.random.rand(16, 16, 2)
    L = calculate_laplacian(c, 1.0)
    assert L.shape == c.shape
    np.testing.assert_allclose(L.sum(axis=(0, 1)), 0.0, atol=1e-10)


@requires_numba
def test_gradients_pm_1d():
    from phasefield5d.solver.operators import calculate_gradients_pm
    c = np.random.rand(32, 2)
    gp, gm = calculate_gradients_pm(c, 1.0)
    assert gp.shape == (1, 32, 2)
    assert gm.shape == (1, 32, 2)


@requires_numba
def test_gradients_pm_2d():
    from phasefield5d.solver.operators import calculate_gradients_pm
    c = np.random.rand(16, 16, 2)
    gp, gm = calculate_gradients_pm(c, 1.0)
    assert gp.shape == (2, 16, 16, 2)


# ---------------------------------------------------------------------------
# Fourier grids
# ---------------------------------------------------------------------------

def test_fourier_grid_1d():
    from phasefield5d.solver.system import build_fourier_grid_1d_along_direction
    k_grid, k_norm = build_fourier_grid_1d_along_direction(64, 1e-9, [1, 0, 0])
    assert k_grid.shape == (3, 33)
    assert k_norm.shape == (33,)
    assert k_grid[0, 0] == pytest.approx(0.0)


def test_fourier_grid_2d_plane_normal():
    from phasefield5d.solver.system import build_fourier_grid_2d_in_plane
    k_grid, k_norm = build_fourier_grid_2d_in_plane(32, 32, 1e-9, [0, 0, 1])
    assert k_grid.shape == (3, 32, 17)   # ny//2+1 = 17
    assert k_norm.shape == (32, 17)
    # k=0 should be at [0, 0]
    assert k_norm[0, 0] == pytest.approx(0.0)


def test_fourier_grid_3d():
    from phasefield5d.solver.system import build_fourier_grid_3d
    k_grid, k_norm = build_fourier_grid_3d(16, 16, 16, 1e-9)
    assert k_grid.shape == (3, 16, 16, 9)   # nz//2+1 = 9
    assert k_norm.shape == (16, 16, 9)


# ---------------------------------------------------------------------------
# Elastic kernels
# ---------------------------------------------------------------------------

def test_khachaturyan_kernel_1d():
    from phasefield5d.solver.system import build_fourier_grid_1d_along_direction
    from phasefield5d.solver.elastic import build_khachaturyan_kernel
    k_grid, k_norm = build_fourier_grid_1d_along_direction(64, 1e-9, [1, 0, 0])
    K = build_khachaturyan_kernel(k_grid, k_norm, 189.8, 123.8, 139.2)
    assert K.shape == k_norm.shape
    assert np.isfinite(K).all()
    assert K[0] == pytest.approx(0.0)   # k=0 → B(n)=0


def test_khachaturyan_kernel_2d():
    from phasefield5d.solver.system import build_fourier_grid_2d_in_plane
    from phasefield5d.solver.elastic import build_khachaturyan_kernel
    k_grid, k_norm = build_fourier_grid_2d_in_plane(32, 32, 1e-9, [0, 0, 1])
    K = build_khachaturyan_kernel(k_grid, k_norm, 189.8, 123.8, 139.2)
    assert K.shape == k_norm.shape
    assert np.isfinite(K).all()


# ---------------------------------------------------------------------------
# make_elastic_updater shape check
# ---------------------------------------------------------------------------

def test_elastic_updater_k_shape_1d():
    from phasefield5d.solver.system import build_fourier_grid_1d_along_direction
    from phasefield5d.solver.elastic import build_khachaturyan_kernel, make_elastic_updater
    from phasefield5d.solver.config import SimulationConfig
    import numpy as np

    n = 64
    dx = 1e-9
    k_grid, k_norm = build_fourier_grid_1d_along_direction(n, dx, [1, 0, 0])
    K = build_khachaturyan_kernel(k_grid, k_norm, 189.8, 123.8, 139.2)

    lam = np.eye(4) * 1e9

    class _Cfg:
        include_cubic_anisotropy = True
        initial_composition = np.array([0.1, 0.2, 0.2, 0.2])

    updater = make_elastic_updater(_Cfg(), lam, K, (n, 4), np.float64)
    mu = np.zeros((n, 4))
    X  = np.random.rand(n, 4) * 0.1 + 0.1
    updater(mu, X)   # should not raise


def test_elastic_updater_k_shape_2d():
    from phasefield5d.solver.system import build_fourier_grid_2d_in_plane
    from phasefield5d.solver.elastic import build_khachaturyan_kernel, make_elastic_updater
    import numpy as np

    nx, ny, dx = 16, 16, 1e-9
    k_grid, k_norm = build_fourier_grid_2d_in_plane(nx, ny, dx, [0, 0, 1])
    K = build_khachaturyan_kernel(k_grid, k_norm, 189.8, 123.8, 139.2)

    lam = np.eye(4) * 1e9

    class _Cfg:
        include_cubic_anisotropy = True
        initial_composition = np.array([0.1, 0.2, 0.2, 0.2])

    updater = make_elastic_updater(_Cfg(), lam, K, (nx, ny, 4), np.float64)
    mu = np.zeros((nx, ny, 4))
    X  = np.random.rand(nx, ny, 4) * 0.1 + 0.1
    updater(mu, X)   # should not raise


# ---------------------------------------------------------------------------
# Mobility matrix
# ---------------------------------------------------------------------------

@requires_numba
def test_mobility_matrix_shape_1d():
    from phasefield5d.solver.mobility import calculate_mobility_matrix_pm
    X = np.random.rand(32, 4) * 0.1 + 0.05
    M = np.random.rand(32, 5) * 1e-20
    mp, mm = calculate_mobility_matrix_pm(X, M)
    assert mp.shape == (1, 32, 4, 4)
    assert mm.shape == (1, 32, 4, 4)


@requires_numba
def test_mobility_matrix_shape_2d():
    from phasefield5d.solver.mobility import calculate_mobility_matrix_pm
    X = np.random.rand(8, 8, 4) * 0.1 + 0.05
    M = np.random.rand(8, 8, 5) * 1e-20
    mp, mm = calculate_mobility_matrix_pm(X, M)
    assert mp.shape == (2, 8, 8, 4, 4)


# ---------------------------------------------------------------------------
# Adaptive time
# ---------------------------------------------------------------------------

def test_adaptive_time_clamps():
    from phasefield5d.solver.system import apply_adaptive_time
    dt = apply_adaptive_time(1e-5, 1e3, 1.0, 1e-2,
                             composition_change_lower_limit=1e-5,
                             composition_change_upper_limit=1e-3)
    assert dt <= 0.005 * 1.0   # CTLD cap
    assert dt <= 1e-2           # CFL cap


def test_early_stage_uses_fixed_dt():
    from phasefield5d.solver.system import select_time_increment
    kw = dict(composition_change_lower_limit=1e-5, composition_change_upper_limit=1e-3)
    # Before time_linear_end: fixed dt, regardless of the composition change rate
    for xdot in (1e-12, 1.0, 1e6):
        assert select_time_increment(0.5, 2.0, 1e-3, 1e-3, xdot, 1.0, 1.0, **kw) == 1e-3
    # ...but never above the CFL bound
    assert select_time_increment(0.5, 2.0, 1e-3, 1e-3, 1.0, 1.0, 1e-4, **kw) == 1e-4
    # After time_linear_end: adaptive (tiny change rate → dt doubles)
    assert select_time_increment(2.0, 2.0, 1e-3, 1e-3, 1e-12, 1.0, 1.0, **kw) == 2e-3


# ---------------------------------------------------------------------------
# CFL bound
# ---------------------------------------------------------------------------

@requires_numba
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_laplacian_eigenvalue_bound_covers_stencil(dim):
    """The checkerboard mode is the stiffest mode of the FD Laplacian: λ = −4·dim/dx²."""
    from phasefield5d.solver.operators import calculate_laplacian
    from phasefield5d.solver.system import laplacian_eigenvalue_bound
    dx, n = 0.5, 8
    idx = np.indices((n,) * dim).sum(axis=0)
    c = ((-1.0) ** idx)[..., None]
    lam_true = -(calculate_laplacian(c, dx) / c).max()
    np.testing.assert_allclose(lam_true, 4.0 * dim / dx**2)
    assert laplacian_eigenvalue_bound(dx, dim) >= lam_true


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cfl_dt_is_stable_for_forward_euler(dim):
    """Amplification factor |1 − dt·M(κλ² + |H|λ)| ≤ 1 at the stiffest discrete mode."""
    from phasefield5d.solver.system import cahn_hilliard_cfl_dt
    dx, M, H, kappa = 1e-9, 1e-20, 1e4, 1e-15
    lam = 4.0 * dim / dx**2
    dt = cahn_hilliard_cfl_dt(dx, M, H, kappa, safety=1.0, dim=dim)
    assert abs(1.0 - dt * M * (kappa * lam**2 + H * lam)) <= 1.0 + 1e-12


def test_mobility_matrix_bound_dominates_spectral_radius():
    from phasefield5d.solver.system import mobility_matrix_bound
    rng = np.random.default_rng(1)
    X = rng.dirichlet(np.ones(5), size=200)[:, 1:]           # (200, 4), Σ < 1
    Mob = 10.0 ** rng.uniform(-22, -18, size=(200, 5))
    rho_max = 0.0
    for x, m in zip(X, Mob):
        v_dep = -x
        v_sol = np.eye(4) - x[None, :]
        L = (1 - x.sum()) * m[0] * np.outer(v_dep, v_dep) + np.einsum(
            "k,ka,kb->ab", x * m[1:], v_sol, v_sol)
        rho_max = max(rho_max, np.linalg.eigvalsh(L).max())
    bound = mobility_matrix_bound(X, Mob)
    assert bound >= rho_max
    assert bound <= 5.0 * rho_max   # not uselessly loose (trace ≤ rank · ρ)


# ---------------------------------------------------------------------------
# Out-of-bounds detection
# ---------------------------------------------------------------------------

def test_out_of_bounds_clean():
    from phasefield5d.solver.system import out_of_bounds
    X = np.full((16, 4), 0.1)
    assert not out_of_bounds(X)


def test_out_of_bounds_nan():
    from phasefield5d.solver.system import out_of_bounds
    X = np.full((16, 4), 0.1)
    X[5, 2] = np.nan
    assert out_of_bounds(X)


# ---------------------------------------------------------------------------
# Elastic anisotropy values  (would have caught the series-average bug)
# ---------------------------------------------------------------------------

def test_phi_111_exact():
    """φ([111]) = 3c11 / (c11 + 2c12 + 4c44) analytically."""
    from phasefield5d.elasticity.anisotropy import _phi
    c11, c12, c44 = 189.8e9, 123.8e9, 139.2e9
    expected = 3 * c11 / (c11 + 2 * c12 + 4 * c44)
    got = _phi(np.array([1.0, 1.0, 1.0]), c11, c12, c44)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def _phi_christoffel(n, c11, c12, c44):
    """Brute force: c11 · n·Ω·n with Ω⁻¹_ik = C_ijkl n_j n_l (cubic)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    xi = c11 - c12 - 2 * c44
    G = c44 * np.eye(3) + (c12 + c44) * np.outer(n, n) + xi * np.diag(n**2)
    return c11 * n @ np.linalg.solve(G, n)


def test_phi_matches_christoffel_all_directions():
    """φ(n) must be exact for general directions, not only in the {100} planes."""
    from phasefield5d.elasticity.anisotropy import _phi
    c11, c12, c44 = 189.8, 123.8, 139.2
    rng = np.random.default_rng(0)
    for n in [*rng.standard_normal((500, 3)), [1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 2, 3]]:
        np.testing.assert_allclose(_phi(np.asarray(n, float), c11, c12, c44),
                                   _phi_christoffel(n, c11, c12, c44), rtol=1e-12)


def test_phi_average_converged():
    """⟨φ⟩ from the quadrature agrees with a large Monte-Carlo average."""
    from phasefield5d.elasticity.anisotropy import _phi_average, phi_cubic
    c11, c12, c44 = 189.8, 123.8, 139.2
    n = np.random.default_rng(1).standard_normal((2_000_000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    mc = phi_cubic(*n.T, c11, c12, c44)
    q = _phi_average(c11, c12, c44)
    assert abs(q - mc.mean()) < 4 * mc.std() / np.sqrt(len(mc))
    assert abs(q - _phi_average(c11, c12, c44, n_theta=512, n_az=1024)) < 1e-12


def test_kernel_zero_mean():
    """B(n) averages to 0 over uniformly distributed directions (no DC bias).

    The average must be over directions on the sphere.  The points of a cubic
    FFT grid are *not* uniform in direction (the cube corners over-weight the
    ⟨111⟩-type directions), so a plain grid mean is ~19 % of max|B| even for an
    exact kernel.
    """
    from phasefield5d.solver.elastic import build_khachaturyan_kernel
    c11, c12, c44 = 189.8, 123.8, 139.2
    n = np.random.default_rng(2).standard_normal((1_000_000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    K = build_khachaturyan_kernel(n.T, np.ones(len(n)), c11, c12, c44)
    sem = K.std() / np.sqrt(len(K))
    assert abs(K.mean()) < 4 * sem, f"kernel mean {K.mean():.3e} vs SEM {sem:.3e}"
    assert abs(K.mean()) < 1e-3 * np.abs(K).max()


def test_softest_resolvable_direction():
    """2D uses the softest *in-plane* direction; `direction` is the plane normal."""
    from phasefield5d.solver.system import softest_resolvable_direction
    c = (189.8, 123.8, 139.2)                      # A > 1: <100> is elastically soft
    n, b = softest_resolvable_direction(*c, 2, [1, 1, 0])
    np.testing.assert_allclose(np.abs(n), [0, 0, 1], atol=1e-12)     # [001] lies in (110)
    assert np.dot(n, [1, 1, 0]) == pytest.approx(0.0, abs=1e-12)
    n1, b1 = softest_resolvable_direction(*c, 1, [1, 1, 0])           # 1D: as given
    np.testing.assert_allclose(n1, np.array([1, 1, 0]) / np.sqrt(2))
    assert b < 0 < b1
    n3, b3 = softest_resolvable_direction(*c, 3, [1, 1, 1])           # 3D: global minimum
    assert b3 == pytest.approx(b) and np.isclose(np.abs(n3).max(), 1.0)


# ---------------------------------------------------------------------------
# Free-energy reference: which coherency kernel
# ---------------------------------------------------------------------------

def test_random_solution_kernel_is_full_kernel():
    """random_solution = elastic_free kernel + its orientational mean ⟨B⟩ (= old Y(n))."""
    from phasefield5d.elasticity.anisotropy import (
        coherency_kernel, calculate_khachaturyan_elastic_anisotropy,
    )
    c11, c12, c44 = 189.8, 123.8, 139.2
    n = np.random.default_rng(3).standard_normal((1000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    b_free = coherency_kernel(*n.T, c11, c12, c44, "elastic_free")
    b_full = coherency_kernel(*n.T, c11, c12, c44, "random_solution")
    shift = b_full - b_free
    np.testing.assert_allclose(shift, shift[0], rtol=1e-12)          # constant offset
    assert np.all(b_full > 0)                                         # coherency always costs
    for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
        B, Y = calculate_khachaturyan_elastic_anisotropy(np.array(d, float), c11, c12, c44)
        u = np.array(d, float) / np.linalg.norm(d)
        assert coherency_kernel(*u, c11, c12, c44, "random_solution") == pytest.approx(Y)
        assert coherency_kernel(*u, c11, c12, c44, "elastic_free") == pytest.approx(B)
    with pytest.raises(ValueError):
        coherency_kernel(1.0, 0.0, 0.0, c11, c12, c44, "unknown")


def test_kernel_reference_on_grid_and_direction():
    """k = 0 stays zero for both references; the soft direction is <100> for both."""
    from phasefield5d.solver.elastic import build_khachaturyan_kernel
    from phasefield5d.solver.system import softest_resolvable_direction
    c = (189.8, 123.8, 139.2)
    k = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    knorm = np.linalg.norm(k, axis=0)
    for ref in ("elastic_free", "random_solution"):
        K = build_khachaturyan_kernel(k, knorm, *c, reference=ref)
        assert K[0] == 0.0 and np.all(np.isfinite(K))
        n, b = softest_resolvable_direction(*c, 2, [1, 1, 0], reference=ref)
        np.testing.assert_allclose(np.abs(n), [0, 0, 1], atol=1e-12)
    _, b_free = softest_resolvable_direction(*c, 2, [1, 1, 0], reference="elastic_free")
    _, b_full = softest_resolvable_direction(*c, 2, [1, 1, 0], reference="random_solution")
    assert b_free < 0 < b_full


def test_free_energy_reference_config_and_tag():
    from phasefield5d.solver.config import parse_args_to_config
    from phasefield5d.solver.io import get_model_tag
    assert parse_args_to_config([]).free_energy_reference == "elastic_free"
    cfg = parse_args_to_config(["--free_energy_reference", "random_solution"])
    assert cfg.free_energy_reference == "random_solution"
    with pytest.raises(SystemExit):
        parse_args_to_config(["--free_energy_reference", "cahn"])
    assert get_model_tag("senkov", True, [1, 1, 0], 2) == "elastic_cubic_normal110"
    assert (get_model_tag("senkov", True, [0, 0, 1], 2, "random_solution")
            == "elastic_cubic_randomsolution_normal001")
    assert get_model_tag("senkov", False, [1, 0, 0], 2, "random_solution") == "chemical"
