"""Main Cahn-Hilliard simulation driver for Fe-Mn-Ni-Co-Cu.

Entry points: ``simulate-spinodal`` (console script), ``python -m
phasefield5d.simulate`` and ``python examples/simulate.py`` all call
:func:`main`.
"""
import shutil
import sys
from pathlib import Path
import numpy as np
import time as runtime


def _default_data_path() -> str:
    """CALPHAD data directory when --data_path is not given.

    Prefers <repo_root>/data/FeMnNiCoCu_fcc (source checkout / editable install),
    falling back to ./data/FeMnNiCoCu_fcc relative to the working directory.
    """
    repo_data = Path(__file__).resolve().parent.parent / "data" / "FeMnNiCoCu_fcc"
    if repo_data.is_dir():
        return str(repo_data)
    return str(Path.cwd() / "data" / "FeMnNiCoCu_fcc")

from numba import set_num_threads, get_num_threads

from phasefield5d.solver.config import parse_args_to_config
from phasefield5d.thermodynamics.io import load_calphad_dataframe
from phasefield5d.elasticity.constants import load_material_constants, load_elastic_constants
from phasefield5d.elasticity.energies import calculate_molar_volume
# For a different alloy system, replace the two lines above with, e.g.:
#   from phasefield5d.materials import build_alloy_constants, voigt_elastic_constants
#   alloy, ri, mu, nu, vi, qi = build_alloy_constants(["Fe","Cr","Ni","Co"], "senkov")
#   c11, c12, c44 = voigt_elastic_constants(["Fe","Cr","Ni","Co"], cfg.initial_composition)

from phasefield5d.solver.interpolation import build_simplex_grid, build_calphad_kdtree, interpolator_nb
from phasefield5d.solver.system import (
    apply_fluctuations,
    out_of_bounds,
    select_time_increment,
    get_time_increment,
    get_system_dimensions,
    cahn_hilliard_cfl_dt,
    mobility_matrix_bound,
    softest_resolvable_direction,
    build_fourier_grid_1d_along_direction,
    build_fourier_grid_2d_in_plane,
    build_fourier_grid_3d,
    compute_initial_kinetics,
)
from phasefield5d.solver.operators import (
    calculate_laplacian, calculate_gradients_pm, abs_max,
    clamp_simplex, subtract_scaled, add_scaled,
)
from phasefield5d.solver.fluxes import get_flux_function, get_divergence_from_mu_function
from phasefield5d.solver.elastic import (
    build_khachaturyan_kernel,
    calculate_linear_elastic_coupling_matrix,
    make_elastic_updater,
    get_elastic_matrix,
)
from phasefield5d.solver.io import (
    should_save,
    make_path,
    save_snapshot_figure,
    save_current_state,
    init_traces,
    update_traces,
    finalize_traces,
)
from phasefield5d.solver.modifiers import load_initial_state
from phasefield5d.utils.diagnostics import print_time_diagnositcs, debugging_update


def _utf8_console():
    """Log output contains Greek letters (λ, κ, μ); on Windows a redirected
    stdout defaults to cp1252 and would raise UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _utf8_console()
    cfg = parse_args_to_config(argv)

    set_num_threads(cfg.threads)
    print("Using", get_num_threads(), "threads for Numba parallel loops")

    # -----------------------------------------------------------------------
    # Material parameters
    # -----------------------------------------------------------------------
    alloy, ri, mu, nu, vi, qi = load_material_constants(cfg.atomic_radius_tag, alloy=cfg.elements)
    c11, c12, c44 = load_elastic_constants()

    # -----------------------------------------------------------------------
    # CALPHAD data (built once; reused for kinetics and the main loop)
    # -----------------------------------------------------------------------
    data_path = cfg.data_path if cfg.data_path else _default_data_path()
    calphad_dataframe = load_calphad_dataframe(cfg.temperature, path=data_path, elements=cfg.elements)
    data_grid = build_simplex_grid(calphad_dataframe, cfg.resolution)   # packed, ~0.35 GB at 0.01
    tree, calphad_values = build_calphad_kdtree(calphad_dataframe)

    # Reference-point interpolation: chemical potentials and mobilities at X0
    X0_pts = np.asarray(cfg.initial_composition, dtype=float)[None, :]
    ref_data = interpolator_nb(
        X0_pts, data_grid, resolution=cfg.resolution,
        tree=tree, calphad_values=calphad_values,
    )[0]  # (n_props,)
    n_comp       = len(cfg.initial_composition)
    # Upper bound on ρ(L) at X0; refreshed from the live field in the main loop
    mobility_max = mobility_matrix_bound(X0_pts, ref_data[None, n_comp:])

    # -----------------------------------------------------------------------
    # Elastic coupling
    # -----------------------------------------------------------------------
    linear_elastic_coupling_matrix = None
    elastic_kernel = None
    elastic_matrix_scalar = None

    if cfg.include_cubic_anisotropy:
        linear_elastic_coupling_matrix = calculate_linear_elastic_coupling_matrix(
            cfg.initial_composition, ri
        )
        linear_elastic_coupling_matrix *= calculate_molar_volume(cfg.initial_composition, vi)
        # Linear stability uses the elastically softest direction the simulation
        # can resolve: 1D → the propagation direction; 2D → softest in-plane
        # direction (``direction`` is the plane normal); 3D → softest overall.
        kinetics_direction, b_soft = softest_resolvable_direction(
            c11, c12, c44, cfg.system_dim, cfg.direction,
            reference=cfg.free_energy_reference,
        )
        print(f"Free-energy reference: {cfg.free_energy_reference}")
        print(f"Elastic direction for linear stability: "
              f"[{', '.join(f'{v:.3f}' for v in kinetics_direction)}]  B = {b_soft:.2f} GPa")
        elastic_matrix_scalar = get_elastic_matrix(
            cfg.initial_composition, vi, ri, c11, c12, c44, kinetics_direction,
            reference=cfg.free_energy_reference,
        )

    # -----------------------------------------------------------------------
    # CTLD and system dimensions
    # -----------------------------------------------------------------------
    ctld, wavenumber_max, chemical_hessian = compute_initial_kinetics(
        initial_composition=cfg.initial_composition,
        resolution=cfg.resolution,
        kappa_value=cfg.kappa_value,
        kappa_i=cfg.kappa_i,
        data_grid=data_grid,
        tree=tree,
        calphad_values=calphad_values,
        elastic_matrix=elastic_matrix_scalar,
        n_k=10_000,
        return_hessian=True,
    )

    time_linear_end = ctld * cfg.time_linear_end_multiplier
    time_increment  = get_time_increment(ctld, cfg.steps_per_ctld)

    wavelength_max, cell_size, system_length, number_of_cells = get_system_dimensions(
        wavenumber_max,
        ppw=cfg.ppw,
        mw=cfg.mw,
        dim=cfg.system_dim,
    )

    # -----------------------------------------------------------------------
    # Elastic kernel (now that system dimensions are known)
    # -----------------------------------------------------------------------
    if cfg.include_cubic_anisotropy:
        if cfg.system_dim == 1:
            k_grid, k_norm = build_fourier_grid_1d_along_direction(
                number_of_cells[0], cell_size, cfg.direction
            )
        elif cfg.system_dim == 2:
            k_grid, k_norm = build_fourier_grid_2d_in_plane(
                number_of_cells[0], number_of_cells[1], cell_size, cfg.direction
            )
        elif cfg.system_dim == 3:
            k_grid, k_norm = build_fourier_grid_3d(
                number_of_cells[0], number_of_cells[1], number_of_cells[2], cell_size
            )

        elastic_kernel = build_khachaturyan_kernel(
            k_grid, k_norm, c11, c12, c44, reference=cfg.free_energy_reference
        )

    # -----------------------------------------------------------------------
    # CFL time-step bound
    # -----------------------------------------------------------------------
    # Stiffness of the local term: spectral norm of the chemical Hessian plus a
    # bound on the elastic contribution max_k |B(k)| · ‖Vm Λ‖₂ (Λ rank-1, PSD).
    hessian_max = float(np.linalg.norm(chemical_hessian, 2))
    if cfg.include_cubic_anisotropy:
        hessian_max += float(np.abs(elastic_kernel).max()) * float(
            np.linalg.norm(linear_elastic_coupling_matrix, 2)
        )
    kappa_max = cfg.kappa_value * float(np.max(cfg.kappa_i))

    def _cfl_dt(mob_bound):
        return cahn_hilliard_cfl_dt(
            cell_size, mob_bound, hessian_max, kappa_max, cfg.safety, dim=cfg.system_dim
        )

    time_increment_cfl = _cfl_dt(mobility_max)
    print_time_diagnositcs(time_increment, ctld, time_increment_cfl, cfg.steps_per_ctld, cfg.safety)
    if time_increment > time_increment_cfl:
        print(f"WARNING: early-stage dt={time_increment:.2e} s exceeds the CFL bound "
              f"{time_increment_cfl:.2e} s; the CFL bound will be used instead. "
              f"Increase --steps_per_ctld to silence this.")
    time_increment_fixed = time_increment   # constant dt for the early (linear) stage

    # -----------------------------------------------------------------------
    # Run directory
    # -----------------------------------------------------------------------
    path = make_path(
        cfg=cfg,
        hessian_max=hessian_max,
        mobility_max=mobility_max,
        number_of_cells=number_of_cells,
        cell_size=cell_size,
        system_length=system_length,
        ctld=ctld,
        wavenumber_max=wavenumber_max,
        wavelength_max=wavelength_max,
        time_increment=time_increment,
    )

    # -----------------------------------------------------------------------
    # Initial composition field and work arrays
    # -----------------------------------------------------------------------
    if cfg.load_path:
        current_composition, _ = load_initial_state(cfg.load_path)
        expected = (*number_of_cells, n_comp)
        if current_composition.shape != expected:
            raise ValueError(
                f"--load_path state has shape {current_composition.shape}, but this run "
                f"needs {expected} (check --mw, --ppw, --system_dim, --kappa_value)."
            )
        print(f"Initial composition loaded from {cfg.load_path}")
    else:
        rng = np.random.default_rng(cfg.seed)
        current_composition = apply_fluctuations(
            cfg.initial_composition, number_of_cells, cfg.fluctuation, rng=rng
        ).astype(np.float64)
        print(f"Initial fluctuations generated with seed {cfg.seed}")

    spatial_shape = current_composition.shape[:-1]
    field_dtype   = current_composition.dtype
    dim           = len(spatial_shape)

    composition_laplacian          = np.empty_like(current_composition)
    chemical_potentials_gradient_p = np.empty((dim, *spatial_shape, n_comp), dtype=field_dtype)
    chemical_potentials_gradient_m = np.empty_like(chemical_potentials_gradient_p)

    elastic_update = make_elastic_updater(
        cfg, linear_elastic_coupling_matrix, elastic_kernel,
        current_composition.shape, field_dtype,
        fft_workers=cfg.fft_workers,
    )
    compute_fluxes      = get_flux_function(cfg.system_dim)
    kappa               = cfg.kappa_i * cfg.kappa_value
    inv_cell_size       = 1.0 / cell_size
    axes_spatial        = tuple(range(dim))
    axes_spatial_plus_face = tuple(range(dim + 1))

    # -----------------------------------------------------------------------
    # Initial save
    # -----------------------------------------------------------------------
    time, timestep = 0.0, 0
    save_current_state(path, timestep, 0, time, current_composition, postfix="_initial")
    save_snapshot_figure(path, timestep, time, current_composition,
                         cfg.initial_composition, cell_size, alloy, postfix="_initial")
    traces = init_traces(n_comp)
    ctld_flag = True
    last_data_step = last_snap_step = None   # avoid re-writing the last frame at the end

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------
    # Pre-allocate ALL per-step work buffers (allocated once, reused every step)
    interpolated_data = np.empty(
        (*current_composition.shape[:-1], data_grid.shape[-1]), dtype=np.float64
    )
    fluxes_p              = np.empty((dim, *spatial_shape, n_comp), dtype=field_dtype)
    fluxes_m              = np.empty_like(fluxes_p)
    composition_change    = np.empty_like(current_composition)
    mask_buffer           = np.empty(int(np.prod(spatial_shape)), dtype=np.bool_)
    # Fully fused gradient+flux+divergence kernel — no gp/gm/fp/fm stored in hot path
    compute_divergence_from_mu = get_divergence_from_mu_function(cfg.system_dim)

    _oob_interval = 100   # out-of-bounds check every N steps (not every step)
    _cfl_interval = 100   # recompute CFL bound from the field every N steps

    composition_change_max = 0.0
    print("Initializing simulation...")
    start_time = runtime.perf_counter()
    _last_pct = -1

    for timestep in range(cfg.total_timesteps):
        if timestep % _oob_interval == 0 and out_of_bounds(current_composition):
            debugging_update(current_composition, timestep, time_increment,
                             composition_change_max, axes_spatial)
            save_current_state(path, timestep, time_increment, time,
                               current_composition, postfix="_out_of_bound")
            save_snapshot_figure(path, timestep, time, current_composition,
                                 cfg.initial_composition, cell_size, alloy,
                                 postfix="_out_of_bound")
            break

        # CALPHAD interpolation (writes into pre-alloc buffers)
        interpolator_nb(
            current_composition, data_grid,
            resolution=cfg.resolution,
            tree=tree, calphad_values=calphad_values,
            out=interpolated_data, mask_buffer=mask_buffer,
        )

        chemical_potentials = interpolated_data[..., :n_comp]    # J/mol
        mobilities          = interpolated_data[..., n_comp:]    # m² mol / (J s)

        # Refresh the CFL bound from the live field (mobility varies as phases form)
        if timestep % _cfl_interval == 0:
            time_increment_cfl = _cfl_dt(
                mobility_matrix_bound(current_composition, mobilities)
            )

        # Gradient energy: μ[..., s] -= κ_s ∇²X_s  (parallel; μ is a strided view)
        calculate_laplacian(current_composition, cell_size, composition_laplacian)
        subtract_scaled(chemical_potentials, kappa, composition_laplacian)

        # Elastic contribution
        elastic_update(chemical_potentials, current_composition)

        # Fully fused gradient+flux+divergence: reads mu directly, no gp/gm/fp/fm stored
        compute_divergence_from_mu(
            current_composition, mobilities,
            chemical_potentials, inv_cell_size, composition_change,
        )
        composition_change_max = float(abs_max(composition_change))

        # Time step: fixed during the early (linear) stage, adaptive afterwards
        if ctld_flag and time >= time_linear_end:
            print(f"Early-stage regime ended at step {timestep}, time {time:.3e} s "
                  f"(target {cfg.time_linear_end_multiplier}×ctld = {time_linear_end:.3e} s); "
                  f"switching to adaptive dt")
            ctld_flag = False
            if cfg.log_name:
                shutil.copy2(cfg.log_name, path)

        time_increment = select_time_increment(
            time, time_linear_end, time_increment_fixed,
            time_increment, composition_change_max, ctld, time_increment_cfl,
            composition_change_lower_limit=cfg.lower_limit,
            composition_change_upper_limit=cfg.upper_limit,
        )

        # Progress report every 1 %
        pct = timestep * 100 // cfg.total_timesteps
        if pct != _last_pct:
            elapsed = runtime.perf_counter() - start_time
            print(f"  {pct:3d}%  step {timestep:>10d}  t={time:.3e} s  "
                  f"dt={time_increment:.2e} s  max_dX={composition_change_max:.2e}  "
                  f"[{elapsed/3600:.2f}h elapsed]", flush=True)
            _last_pct = pct

        # Decide save schedule BEFORE modifying composition_change in-place
        save_data, save_snapshot = should_save(
            timestep, ctld, time + time_increment, cfg.total_timesteps,
            early_frames=cfg.early_stage_frames,
            burst_duration_ctld=cfg.late_burst_duration_ctld,
            burst_frames=cfg.late_burst_frames,
            tail_dt_ctld=cfg.late_tail_frames,
            snapshot_factor=10,
        )
        if save_data:
            # Pre-compute diagnostics while composition_change is still unscaled
            net = np.sum(composition_change, axis=axes_spatial)
            max_change_per_comp = np.max(np.abs(composition_change), axis=axes_spatial)
            # Fill gp/gm then fp/fm for total_flux diagnostic (save steps only — rare)
            calculate_gradients_pm(
                chemical_potentials, cell_size,
                chemical_potentials_gradient_p, chemical_potentials_gradient_m,
            )
            compute_fluxes(
                current_composition, mobilities,
                chemical_potentials_gradient_p, chemical_potentials_gradient_m,
                fluxes_p, fluxes_m,
            )

        # Forward-Euler update X += dt · dX/dt  (one parallel pass, no temporaries)
        time += time_increment
        add_scaled(current_composition, composition_change, time_increment)

        # Clamp to simplex — single Numba pass, no sum/mask temporaries
        clamp_simplex(current_composition)

        if save_data:
            mass = np.sum(current_composition, axis=axes_spatial)
            total_flux = np.sum(fluxes_p - fluxes_m, axis=axes_spatial_plus_face)

            # --- accuracy / stability diagnostics (items 1-4) ---
            # item 1: composition bounds (independent components + Fe)
            comp_min = np.min(current_composition, axis=axes_spatial)   # shape (n_comp,)
            comp_max = np.max(current_composition, axis=axes_spatial)   # shape (n_comp,)
            # X_Fe = 1 - sum_s X_s; its minimum is 1 minus the spatial max of the sum
            comp_fe_min = 1.0 - float(np.max(current_composition.sum(axis=-1)))

            # item 2: per-component composition variance — spinodal amplitude signal
            comp_var = np.var(current_composition, axis=axes_spatial)   # shape (n_comp,)

            # item 3: gradient (interfacial) energy proxy
            #   f_grad = ∫ (κ/2)|∇X|² dV  = −(dx^dim / 2) Σ_voxel X · κ∇²X
            #   (integration by parts, periodic BCs)
            # Recompute κ∇²X for the post-update composition (rare save-step cost;
            # composition_laplacian is stale and will be overwritten next iteration anyway).
            calculate_laplacian(current_composition, cell_size, composition_laplacian)
            composition_laplacian *= kappa
            f_grad = -0.5 * (cell_size ** dim) * float(
                np.sum(current_composition * composition_laplacian)
            )

            save_current_state(path, timestep, time_increment, time, current_composition)
            last_data_step = timestep
            update_traces(
                traces, timestep, time, time_increment, time_increment_cfl,
                net, composition_change_max,
                max_change_per_comp,
                mass, total_flux,
                comp_min, comp_max, comp_fe_min, comp_var, f_grad,
            )
        if save_snapshot:
            save_snapshot_figure(path, timestep, time, current_composition,
                                 cfg.initial_composition, cell_size, alloy)
            last_snap_step = timestep

    # -----------------------------------------------------------------------
    # Final save (skipped if the last loop iteration already wrote this step)
    # -----------------------------------------------------------------------
    if last_data_step != timestep:
        save_current_state(path, timestep, time_increment, time, current_composition)
    if last_snap_step != timestep:
        save_snapshot_figure(path, timestep, time, current_composition,
                             cfg.initial_composition, cell_size, alloy)
    finalize_traces(path, traces)

    print("Simulation complete. Files saved.")
    print(f"Runtime: {runtime.perf_counter() - start_time:.3f} s")
    if cfg.log_name:
        shutil.copy2(cfg.log_name, path)


if __name__ == "__main__":
    main()
