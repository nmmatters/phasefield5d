"""Cahn-Hilliard flux computation for 1D, 2D, and 3D.

All kernels are allocation-free inside their parallel loops: face midpoints,
chemical-potential gradients and face fluxes are evaluated as scalars on the
fly instead of being stored in small per-cell ``np.empty`` arrays (which Numba
places on the heap, not the stack).

Sign convention: the "flux" returned here is  +L ∇μ  at a face, so that
dX/dt = ∇·(L ∇μ) = Σ_faces (flux_+ − flux_−) / dx.
"""
import numba as nb
import numpy as np


# ---------------------------------------------------------------------------
# Single-face kernels (inlined into the loops below)
# ---------------------------------------------------------------------------
# The dyadic lattice-fixed mobility matrix at a face is
#     L_ab = w_fe v_fe,a v_fe,b + Σ_k w_k v_k,a v_k,b
# with v_fe = −X, v_k = e_k − X, w_fe = X_fe M_fe, w_k = X_k M_k (all evaluated
# at the face midpoint).  L g is evaluated in O(S) without forming L:
#     (L g)_a = w_fe (−X_a)(−X·g) + w_a (g_a − X·g) − X_a Σ_k w_k (g_k − X·g)
# The operation order matches the previous array-based implementation, so
# results are bit-identical to it.

@nb.njit(inline="always", fastmath=False)
def _face_flux(S, Xc, Mc, Xn, Mn, g, out):
    """out[a] = (L g)_a at the face between cells c and n (allocation-free)."""
    sumX = 0.0
    for a in range(S):
        sumX += 0.5 * (Xc[a] + Xn[a])
    w_fe = (1.0 - sumX) * (0.5 * (Mc[0] + Mn[0]))

    dot_Xg = 0.0
    for b in range(S):
        dot_Xg += 0.5 * (Xc[b] + Xn[b]) * g[b]
    dot_fe = -dot_Xg

    sum_wk_dotk = 0.0
    for k in range(S):
        sum_wk_dotk += 0.5 * (Xc[k] + Xn[k]) * (0.5 * (Mc[1 + k] + Mn[1 + k])) * (g[k] - dot_Xg)

    for a in range(S):
        xa = 0.5 * (Xc[a] + Xn[a])
        wa = xa * (0.5 * (Mc[1 + a] + Mn[1 + a]))
        out[a] = w_fe * (-xa) * dot_fe + wa * (g[a] - dot_Xg) - xa * sum_wk_dotk


@nb.njit(inline="always", fastmath=False)
def _face_flux_add(S, Xc, Mc, Xn, Mn, g, sign, out):
    """out[a] += sign · (L g)_a  — like _face_flux but accumulating (sign = ±1)."""
    sumX = 0.0
    for a in range(S):
        sumX += 0.5 * (Xc[a] + Xn[a])
    w_fe = (1.0 - sumX) * (0.5 * (Mc[0] + Mn[0]))

    dot_Xg = 0.0
    for b in range(S):
        dot_Xg += 0.5 * (Xc[b] + Xn[b]) * g[b]
    dot_fe = -dot_Xg

    sum_wk_dotk = 0.0
    for k in range(S):
        sum_wk_dotk += 0.5 * (Xc[k] + Xn[k]) * (0.5 * (Mc[1 + k] + Mn[1 + k])) * (g[k] - dot_Xg)

    for a in range(S):
        xa = 0.5 * (Xc[a] + Xn[a])
        wa = xa * (0.5 * (Mc[1 + a] + Mn[1 + a]))
        out[a] += sign * (w_fe * (-xa) * dot_fe + wa * (g[a] - dot_Xg) - xa * sum_wk_dotk)


@nb.njit(inline="always", fastmath=False)
def _face_flux_add_from_mu(S, Xc, Mc, muc, Xn, Mn, mun, inv_dx, out):
    """out[a] += (L G)_a with the face gradient G_b = (μ_n,b − μ_c,b)/dx.

    Taking G pointing from the cell to its neighbour makes every face enter the
    divergence with a + sign:  for the "minus" face G = −g_minus, and L is
    linear in g, so  (flux_+ − flux_−)  ==  L g_+ + L G_−  exactly.
    """
    sumX = 0.0
    for a in range(S):
        sumX += 0.5 * (Xc[a] + Xn[a])
    w_fe = (1.0 - sumX) * (0.5 * (Mc[0] + Mn[0]))

    dot_Xg = 0.0
    for b in range(S):
        dot_Xg += 0.5 * (Xc[b] + Xn[b]) * ((mun[b] - muc[b]) * inv_dx)
    dot_fe = -dot_Xg

    sum_wk_dotk = 0.0
    for k in range(S):
        gk = (mun[k] - muc[k]) * inv_dx
        sum_wk_dotk += 0.5 * (Xc[k] + Xn[k]) * (0.5 * (Mc[1 + k] + Mn[1 + k])) * (gk - dot_Xg)

    for a in range(S):
        xa = 0.5 * (Xc[a] + Xn[a])
        wa = xa * (0.5 * (Mc[1 + a] + Mn[1 + a]))
        ga = (mun[a] - muc[a]) * inv_dx
        out[a] += w_fe * (-xa) * dot_fe + wa * (ga - dot_Xg) - xa * sum_wk_dotk


# ---------------------------------------------------------------------------
# Face fluxes stored per face (save steps only — total_flux diagnostic)
# ---------------------------------------------------------------------------

def get_flux_function(system_dim):
    """Return a flux function specialised for the given spatial dimension.

    The returned callable has signature:
        f(composition, mobilities, grad_mu_p, grad_mu_m, fluxes_p, fluxes_m)

    ``fluxes_p`` and ``fluxes_m`` are **pre-allocated output arrays** that are
    filled in-place.  They must have shape ``(dim, *spatial, n_comp)``.
    Nothing is returned; all output is via those two buffers.
    """
    if system_dim == 1:
        return _compute_fluxes_pm_1d
    elif system_dim == 2:
        return _compute_fluxes_pm_2d
    elif system_dim == 3:
        return _compute_fluxes_pm_3d
    else:
        raise ValueError(f"Unsupported system_dim={system_dim}. Choose 1, 2, or 3.")


@nb.njit(parallel=True, fastmath=False)
def _compute_fluxes_pm_1d(current_composition, mobilities,
                           grad_mu_plus, grad_mu_minus,
                           fluxes_p, fluxes_m):
    """current_composition (Nx,S), mobilities (Nx,S+1), grads/fluxes (1,Nx,S)."""
    X, M = current_composition, mobilities
    Nx, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        _face_flux(S, X[i], M[i], X[ip], M[ip], grad_mu_plus[0, i], fluxes_p[0, i])
        _face_flux(S, X[i], M[i], X[im], M[im], grad_mu_minus[0, i], fluxes_m[0, i])


@nb.njit(parallel=True, fastmath=False)
def _compute_fluxes_pm_2d(current_composition, mobilities,
                           grad_mu_plus, grad_mu_minus,
                           fluxes_p, fluxes_m):
    """current_composition (Nx,Ny,S), mobilities (Nx,Ny,S+1), grads/fluxes (2,Nx,Ny,S)."""
    X, M = current_composition, mobilities
    Nx, Ny, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        for j in range(Ny):
            jp = j + 1 if j + 1 < Ny else 0
            jm = j - 1 if j - 1 >= 0 else Ny - 1
            Xc, Mc = X[i, j], M[i, j]
            _face_flux(S, Xc, Mc, X[ip, j], M[ip, j], grad_mu_plus[0, i, j], fluxes_p[0, i, j])
            _face_flux(S, Xc, Mc, X[im, j], M[im, j], grad_mu_minus[0, i, j], fluxes_m[0, i, j])
            _face_flux(S, Xc, Mc, X[i, jp], M[i, jp], grad_mu_plus[1, i, j], fluxes_p[1, i, j])
            _face_flux(S, Xc, Mc, X[i, jm], M[i, jm], grad_mu_minus[1, i, j], fluxes_m[1, i, j])


@nb.njit(parallel=True, fastmath=False)
def _compute_fluxes_pm_3d(current_composition, mobilities,
                           grad_mu_plus, grad_mu_minus,
                           fluxes_p, fluxes_m):
    """current_composition (Nx,Ny,Nz,S), mobilities (...,S+1), grads/fluxes (3,Nx,Ny,Nz,S)."""
    X, M = current_composition, mobilities
    Nx, Ny, Nz, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        for j in range(Ny):
            jp = j + 1 if j + 1 < Ny else 0
            jm = j - 1 if j - 1 >= 0 else Ny - 1
            for k in range(Nz):
                kp = k + 1 if k + 1 < Nz else 0
                km = k - 1 if k - 1 >= 0 else Nz - 1
                Xc, Mc = X[i, j, k], M[i, j, k]
                _face_flux(S, Xc, Mc, X[ip, j, k], M[ip, j, k],
                           grad_mu_plus[0, i, j, k], fluxes_p[0, i, j, k])
                _face_flux(S, Xc, Mc, X[im, j, k], M[im, j, k],
                           grad_mu_minus[0, i, j, k], fluxes_m[0, i, j, k])
                _face_flux(S, Xc, Mc, X[i, jp, k], M[i, jp, k],
                           grad_mu_plus[1, i, j, k], fluxes_p[1, i, j, k])
                _face_flux(S, Xc, Mc, X[i, jm, k], M[i, jm, k],
                           grad_mu_minus[1, i, j, k], fluxes_m[1, i, j, k])
                _face_flux(S, Xc, Mc, X[i, j, kp], M[i, j, kp],
                           grad_mu_plus[2, i, j, k], fluxes_p[2, i, j, k])
                _face_flux(S, Xc, Mc, X[i, j, km], M[i, j, km],
                           grad_mu_minus[2, i, j, k], fluxes_m[2, i, j, k])


# ---------------------------------------------------------------------------
# Fused flux + divergence from precomputed gradients
# (superseded by the from-mu kernels below; kept for testing / external use)
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, fastmath=False)
def _compute_divergence_direct_1d(current_composition, mobilities,
                                   grad_mu_plus, grad_mu_minus, inv_dx, out):
    X, M = current_composition, mobilities
    Nx, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        o = out[i]
        for s in range(S):
            o[s] = 0.0
        _face_flux_add(S, X[i], M[i], X[ip], M[ip], grad_mu_plus[0, i], 1.0, o)
        _face_flux_add(S, X[i], M[i], X[im], M[im], grad_mu_minus[0, i], -1.0, o)
        for s in range(S):
            o[s] *= inv_dx


@nb.njit(parallel=True, fastmath=False)
def _compute_divergence_direct_2d(current_composition, mobilities,
                                   grad_mu_plus, grad_mu_minus, inv_dx, out):
    X, M = current_composition, mobilities
    Nx, Ny, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        for j in range(Ny):
            jp = j + 1 if j + 1 < Ny else 0
            jm = j - 1 if j - 1 >= 0 else Ny - 1
            Xc, Mc, o = X[i, j], M[i, j], out[i, j]
            for s in range(S):
                o[s] = 0.0
            _face_flux_add(S, Xc, Mc, X[ip, j], M[ip, j], grad_mu_plus[0, i, j], 1.0, o)
            _face_flux_add(S, Xc, Mc, X[im, j], M[im, j], grad_mu_minus[0, i, j], -1.0, o)
            _face_flux_add(S, Xc, Mc, X[i, jp], M[i, jp], grad_mu_plus[1, i, j], 1.0, o)
            _face_flux_add(S, Xc, Mc, X[i, jm], M[i, jm], grad_mu_minus[1, i, j], -1.0, o)
            for s in range(S):
                o[s] *= inv_dx


@nb.njit(parallel=True, fastmath=False)
def _compute_divergence_direct_3d(current_composition, mobilities,
                                   grad_mu_plus, grad_mu_minus, inv_dx, out):
    X, M = current_composition, mobilities
    Nx, Ny, Nz, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        for j in range(Ny):
            jp = j + 1 if j + 1 < Ny else 0
            jm = j - 1 if j - 1 >= 0 else Ny - 1
            for k in range(Nz):
                kp = k + 1 if k + 1 < Nz else 0
                km = k - 1 if k - 1 >= 0 else Nz - 1
                Xc, Mc, o = X[i, j, k], M[i, j, k], out[i, j, k]
                for s in range(S):
                    o[s] = 0.0
                _face_flux_add(S, Xc, Mc, X[ip, j, k], M[ip, j, k], grad_mu_plus[0, i, j, k], 1.0, o)
                _face_flux_add(S, Xc, Mc, X[im, j, k], M[im, j, k], grad_mu_minus[0, i, j, k], -1.0, o)
                _face_flux_add(S, Xc, Mc, X[i, jp, k], M[i, jp, k], grad_mu_plus[1, i, j, k], 1.0, o)
                _face_flux_add(S, Xc, Mc, X[i, jm, k], M[i, jm, k], grad_mu_minus[1, i, j, k], -1.0, o)
                _face_flux_add(S, Xc, Mc, X[i, j, kp], M[i, j, kp], grad_mu_plus[2, i, j, k], 1.0, o)
                _face_flux_add(S, Xc, Mc, X[i, j, km], M[i, j, km], grad_mu_minus[2, i, j, k], -1.0, o)
                for s in range(S):
                    o[s] *= inv_dx


def get_divergence_direct_function(system_dim):
    """Return the fused flux-divergence kernel (from precomputed gradients).

    Signature: f(composition, mobilities, grad_mu_p, grad_mu_m, inv_dx, out).

    .. note::
        Superseded by :func:`get_divergence_from_mu_function` in the main
        simulation loop, which also avoids the upstream gradient arrays.
    """
    if system_dim == 1:
        return _compute_divergence_direct_1d
    elif system_dim == 2:
        return _compute_divergence_direct_2d
    elif system_dim == 3:
        return _compute_divergence_direct_3d
    else:
        raise ValueError(f"Unsupported system_dim={system_dim}. Choose 1, 2, or 3.")


# ---------------------------------------------------------------------------
# Fully fused gradient + flux + divergence (main-loop kernels)
# ---------------------------------------------------------------------------

@nb.njit(parallel=True, fastmath=False)
def _compute_divergence_from_mu_1d(current_composition, mobilities, mu, inv_dx, out):
    X, M = current_composition, mobilities
    Nx, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        o = out[i]
        for s in range(S):
            o[s] = 0.0
        _face_flux_add_from_mu(S, X[i], M[i], mu[i], X[ip], M[ip], mu[ip], inv_dx, o)
        _face_flux_add_from_mu(S, X[i], M[i], mu[i], X[im], M[im], mu[im], inv_dx, o)
        for s in range(S):
            o[s] *= inv_dx


@nb.njit(parallel=True, fastmath=False)
def _compute_divergence_from_mu_2d(current_composition, mobilities, mu, inv_dx, out):
    X, M = current_composition, mobilities
    Nx, Ny, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        for j in range(Ny):
            jp = j + 1 if j + 1 < Ny else 0
            jm = j - 1 if j - 1 >= 0 else Ny - 1
            Xc, Mc, muc, o = X[i, j], M[i, j], mu[i, j], out[i, j]
            for s in range(S):
                o[s] = 0.0
            _face_flux_add_from_mu(S, Xc, Mc, muc, X[ip, j], M[ip, j], mu[ip, j], inv_dx, o)
            _face_flux_add_from_mu(S, Xc, Mc, muc, X[im, j], M[im, j], mu[im, j], inv_dx, o)
            _face_flux_add_from_mu(S, Xc, Mc, muc, X[i, jp], M[i, jp], mu[i, jp], inv_dx, o)
            _face_flux_add_from_mu(S, Xc, Mc, muc, X[i, jm], M[i, jm], mu[i, jm], inv_dx, o)
            for s in range(S):
                o[s] *= inv_dx


@nb.njit(parallel=True, fastmath=False)
def _compute_divergence_from_mu_3d(current_composition, mobilities, mu, inv_dx, out):
    X, M = current_composition, mobilities
    Nx, Ny, Nz, S = X.shape
    for i in nb.prange(Nx):
        ip = i + 1 if i + 1 < Nx else 0
        im = i - 1 if i - 1 >= 0 else Nx - 1
        for j in range(Ny):
            jp = j + 1 if j + 1 < Ny else 0
            jm = j - 1 if j - 1 >= 0 else Ny - 1
            for k in range(Nz):
                kp = k + 1 if k + 1 < Nz else 0
                km = k - 1 if k - 1 >= 0 else Nz - 1
                Xc, Mc, muc, o = X[i, j, k], M[i, j, k], mu[i, j, k], out[i, j, k]
                for s in range(S):
                    o[s] = 0.0
                _face_flux_add_from_mu(S, Xc, Mc, muc, X[ip, j, k], M[ip, j, k], mu[ip, j, k], inv_dx, o)
                _face_flux_add_from_mu(S, Xc, Mc, muc, X[im, j, k], M[im, j, k], mu[im, j, k], inv_dx, o)
                _face_flux_add_from_mu(S, Xc, Mc, muc, X[i, jp, k], M[i, jp, k], mu[i, jp, k], inv_dx, o)
                _face_flux_add_from_mu(S, Xc, Mc, muc, X[i, jm, k], M[i, jm, k], mu[i, jm, k], inv_dx, o)
                _face_flux_add_from_mu(S, Xc, Mc, muc, X[i, j, kp], M[i, j, kp], mu[i, j, kp], inv_dx, o)
                _face_flux_add_from_mu(S, Xc, Mc, muc, X[i, j, km], M[i, j, km], mu[i, j, km], inv_dx, o)
                for s in range(S):
                    o[s] *= inv_dx


def get_divergence_from_mu_function(system_dim):
    """Return the fully fused gradient+flux+divergence kernel.

    Signature: f(composition, mobilities, mu, inv_dx, out) — writes dX/dt into
    ``out``.  No gradient or flux arrays are materialised and nothing is
    allocated inside the parallel loop.
    """
    if system_dim == 1:
        return _compute_divergence_from_mu_1d
    elif system_dim == 2:
        return _compute_divergence_from_mu_2d
    elif system_dim == 3:
        return _compute_divergence_from_mu_3d
    else:
        raise ValueError(f"Unsupported system_dim={system_dim}. Choose 1, 2, or 3.")
