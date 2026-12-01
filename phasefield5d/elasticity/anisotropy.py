"""Cubic elastic anisotropy functions for the Khachaturyan and Cahn formalisms.

Scalar functions evaluate the elastic kernel at a single wave-vector direction n.
Vectorized FFT kernels live in phasefield5d.solver.elastic.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Cahn formalism
# ---------------------------------------------------------------------------

def calculate_cahns_elastic_anisotropy(n, c11, c12, c44):
    """Cahn's Y(n) [GPa] for unit direction vector n."""
    n1, n2, n3 = n / np.linalg.norm(n)
    a = c11 + 2 * c12
    b = n1**2 * n2**2 + n2**2 * n3**2 + n3**2 * n1**2
    return a * (3.0 - a / (c11 + 2.0 * (2.0 * c44 - c11 + c12) * b))


# ---------------------------------------------------------------------------
# Khachaturyan formalism  (B(n) relative to isotropic average)
# ---------------------------------------------------------------------------

def phi_cubic(n1, n2, n3, c11, c12, c44):
    """φ(n) = c11 · n·Ω(n)·n for a cubic crystal (vectorised over unit vectors).

    Ω(n) is the inverse of the Christoffel matrix
        Ω⁻¹_ik = c44 δ_ik + (c12 + c44) n_i n_k + ξ δ_ik n_i²,   ξ = c11 − c12 − 2c44.
    Writing Ω⁻¹ = D + (c12+c44) n nᵀ with D diagonal and applying Sherman–Morrison
    gives the closed form

        n·Ω·n = (1 + 2(ξ/c44) f1 + 3(ξ/c44)² f2)
                / (c11 + ξ(c11+c12)/c44 · f1 + (ξ/c44)² (c11 + 2c12 + c44) · f2)

    with f1 = Σ_{i<j} n_i² n_j² and f2 = n1² n2² n3².  Exact for all directions:
    φ[100] = 1,  φ[110] = 2c11/(c11+c12+2c44),  φ[111] = 3c11/(c11+2c12+4c44).

    (Before 2026-11-29 the f2 coefficient was c11 + c12 + 2c44, which is exact
    only where f2 = 0, i.e. in the {100} planes.)
    """
    xi = c11 - c12 - 2.0 * c44
    r = xi / c44
    f1 = n1**2 * n2**2 + n2**2 * n3**2 + n3**2 * n1**2
    f2 = n1**2 * n2**2 * n3**2
    return c11 * (1.0 + 2.0 * r * f1 + 3.0 * r**2 * f2) / (
        c11 + r * (c11 + c12) * f1 + r**2 * (c11 + 2.0 * c12 + c44) * f2
    )


def _phi(n, c11, c12, c44):
    n1, n2, n3 = n / np.linalg.norm(n)
    return phi_cubic(n1, n2, n3, c11, c12, c44)


def _phi_average(c11, c12, c44, n_theta: int = 256, n_az: int = 512) -> float:
    """Orientational average ⟨φ⟩ over the unit sphere.

    φ is a rational function of the direction cosines, so ⟨φ⟩ has no simple
    closed form (the old series 1 + 4a/(5b) + … is only valid for weak
    anisotropy).  It is integrated with a deterministic product rule:
    Gauss–Legendre in cos θ × uniform trapezoid in azimuth, which converges
    spectrally for this smooth periodic integrand (≈1e-12 at the defaults).
    """
    x, w = np.polynomial.legendre.leggauss(n_theta)          # x = cos θ, Σw = 2
    az = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
    s = np.sqrt(1.0 - x**2)[:, None]
    n1 = s * np.cos(az)[None, :]
    n2 = s * np.sin(az)[None, :]
    n3 = np.broadcast_to(x[:, None], n1.shape)
    phi = phi_cubic(n1, n2, n3, c11, c12, c44)
    return float((w[:, None] * phi).sum() / (2.0 * n_az))


FREE_ENERGY_REFERENCES = ("elastic_free", "random_solution")


def coherency_kernel(n1, n2, n3, c11, c12, c44, reference="elastic_free"):
    """Coherency kernel [GPa] for unit directions n, depending on what G contains.

    The isotropic part of the coherency energy, ⟨B⟩·δX², and the elastic energy
    of the random solution, ⟨B⟩·X(1−X), add up to a constant in a closed system.
    Which kernel is consistent therefore depends on the free-energy reference:

    ``"elastic_free"``
        G is purely chemical (contains no elastic energy).  The isotropic part
        cancels up to a constant, leaving the anisotropic part only:
        B(n) − ⟨B⟩ = −(c11+2c12)²/c11 · (φ(n) − ⟨φ⟩)   (zero orientational mean).
    ``"random_solution"``
        G already contains the elastic energy of the (relaxed) random solid
        solution, as an assessed CALPHAD free energy does.  Modulations then pay
        the full coherency energy:
        B(n) = 3(c11+2c12) − (c11+2c12)²/c11 · φ(n)   (≥ 0, stabilizing).

    Vectorised over n1, n2, n3 (direction cosines of unit vectors).
    """
    phi = phi_cubic(n1, n2, n3, c11, c12, c44)
    prefac = (c11 + 2.0 * c12) ** 2 / c11
    if reference == "elastic_free":
        return -prefac * (phi - _phi_average(c11, c12, c44))
    if reference == "random_solution":
        return 3.0 * (c11 + 2.0 * c12) - prefac * phi
    raise ValueError(
        f"Unknown free-energy reference {reference!r}; expected one of {FREE_ENERGY_REFERENCES}"
    )


def calculate_khachaturyan_elastic_anisotropy(n, c11, c12, c44):
    """Return (B_n, Y_n) [GPa] for unit direction n.

    B_n = -(c11+2c12)²/c11 × (φ(n) − φ_avg)  — anisotropic part
    Y_n = 3(c11+2c12) - (c11+2c12)²/c11 × φ(n) — total kernel
    """
    phi = _phi(n, c11, c12, c44)
    phi_avg = _phi_average(c11, c12, c44)
    prefac = (c11 + 2 * c12)**2 / c11
    B_n = -prefac * (phi - phi_avg)
    Y_n = 3 * (c11 + 2 * c12) - prefac * phi
    return B_n, Y_n


# ---------------------------------------------------------------------------
# Orientation sampling (for analysis / polar plots)
# ---------------------------------------------------------------------------

def generate_cubic_orientations(n_r=30, n_alpha=72, include_high_symmetry=True):
    """Sample unit directions on the upper hemisphere via stereographic projection."""
    r = np.linspace(0.0, 0.999, n_r)
    alpha = np.linspace(0.0, 2 * np.pi, n_alpha, endpoint=False)
    r_grid, alpha_grid = np.meshgrid(r, alpha, indexing="ij")
    x = r_grid * np.cos(alpha_grid)
    y = r_grid * np.sin(alpha_grid)
    r2 = x**2 + y**2
    denom = 1.0 + r2
    n = np.stack([2.0 * x / denom, 2.0 * y / denom, (1.0 - r2) / denom], axis=-1).reshape(-1, 3)

    if include_high_symmetry:
        n = np.vstack([n, [[0, 0, 1], [1, 0, 0], [0, 1, 0]]])

    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return np.unique(np.round(n, 8), axis=0)
