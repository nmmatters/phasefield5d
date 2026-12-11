# phasefield5d

**Multi-component Cahn–Hilliard phase-field simulation for spinodal decomposition in High Entropy Alloys.**

Designed for 4+1 component alloy systems (4 independent composition fields + 1 dependent component). The default system is Fe–Mn–Ni–Co–Cu; arbitrary HEA compositions are supported through the built-in materials library.

---

## Example

![1D spinodal decomposition – Fe₂₀Mn₁₀Ni₂₀Co₃₀Cu₂₀ at 873 K](media/fe20mn10ni20co30cu20_873k_1d.gif)

*1D spinodal decomposition in Fe₂₀Mn₁₀Ni₂₀Co₃₀Cu₂₀ at 873 K. Each curve shows the relative composition deviation X<sub>s</sub> − X<sub>0</sub> for one element as a function of position. The characteristic wavelength set by the initial spinodal instability is visible in the early stage; domains coarsen over time as the system approaches the miscibility gap boundary.*

---

## What it does

Starting from a homogeneous alloy with small random composition fluctuations, the code time-evolves the coupled Cahn–Hilliard equations using:

- **CALPHAD thermodynamics** — chemical potentials μ(X, T) and mobilities M(X, T) are interpolated from pre-computed ThermoCalc tables
- **Cubic anisotropic elasticity** — Khachaturyan elastic driving force, computed in Fourier space with a rank-1 fast path (one FFT pair regardless of the number of components)
- **Adaptive time stepping** — fixed Δt (CTLD / `steps_per_ctld`) during the early linear stage, then step size controlled by the composition change rate relative to the characteristic time of linear decomposition (CTLD); always capped by a forward-Euler stability (CFL) bound built from the discrete Laplacian spectrum, the chemical + elastic Hessian, and the live mobility field
- **1D, 2D, and 3D** periodic simulation domains

Output: time series of composition fields (`.npz`), figures, scalar trace CSV, and optionally VTK/VTI files for ParaView.

---

## Installation

```bash
git clone https://github.com/nmmatters/phasefield5d.git
cd phasefield5d
pip install -e .
```

**Required dependencies** (installed automatically):
`numpy`, `scipy`, `numba`, `pandas`, `matplotlib`

**Optional — extended materials library** (mendeleev fallback for elements not in the built-in database):
```bash
pip install -e ".[materials]"
```

**Optional — development / testing:**
```bash
pip install -e ".[dev]"
pytest tests/
```

---

## CALPHAD data

The actual thermodynamic tables are **not included in this repository** (file size). The expected directory structure is:

```
data/
└── FeMnNiCoCu_fcc/
    ├── FeMnNiCoCu_fcc_873K.txt        ← tab-separated, one row per composition point
    └── tchea4_elemental_gibbs_free_energy.csv
```

The table for `--temperature 873K` is the **one** file whose name contains the tag `873K` as a standalone token (case-insensitive, e.g. `..._873k_n100.dat`; `1873K` does not match). Several matches are an error.

See [`data/FeMnNiCoCu_fcc/DATA_FORMAT.md`](data/FeMnNiCoCu_fcc/DATA_FORMAT.md) for the full column specification and how to export compatible tables from ThermoCalc.

---

## Quick start

### Single simulation (1D)
```bash
python examples/simulate.py \
    --temperature 873K \
    --initial_composition 0.1,0.2,0.3,0.2 \
    --kappa_value 7.6e-15 \
    --system_dim 1 \
    --direction 1,0,0 \
    --total_timesteps 500000001 \
    --threads 4
```

Or equivalently via `run/launch.py` — edit the sweep lists at the top of that file and run:
```bash
python run/launch.py
```
Each combination is launched as a separate subprocess with stdout/stderr captured to a timestamped log file under `logs/`.

### Background run with nohup (Linux/HPC)

Use `-u` for unbuffered output so progress lines appear in the log in real time:

```bash
nohup python -u examples/simulate.py \
    --temperature 873k \
    --initial_composition 0.1,0.2,0.2,0.3 \
    --kappa_value 5e-16 \
    --system_dim 1 \
    --direction 1,0,0 \
    --mw 20 \
    --ppw 8 \
    --total_timesteps 500001 \
    --threads 4 \
    > logs/quickstart.log 2>&1 &

echo "PID: $!"
```

Monitor progress:
```bash
tail -f logs/quickstart.log
```

### Console script (after `pip install`)
```bash
simulate-spinodal --temperature 873K --initial_composition 0.1,0.2,0.3,0.2 ...
```

---

## Key parameters

| Parameter | Default | Description |
|---|---|---|
| `--elements` | `Fe,Mn,Ni,Co,Cu` | All 5 elements; first is the dependent component (Fe = 1 − Σ Xᵢ) |
| `--temperature` | `873K` | Temperature tag; must match filename in CALPHAD data directory |
| `--data_path` | *(repo)/data/FeMnNiCoCu_fcc* | Path to CALPHAD data directory. Defaults to `data/FeMnNiCoCu_fcc` inside the repo root, resolved relative to the script — not CWD |
| `--initial_composition` | `0.1,0.2,0.2,0.5` | Mole fractions of the 4 independent components (Mn, Ni, Co, Cu) |
| `--system_dim` | `1` | Simulation dimensionality: 1, 2, or 3 |
| `--direction` | `1,0,0` | **1D**: propagation direction. **2D**: plane normal (simulation plane is perpendicular to this vector). **3D**: ignored |
| `--kappa_value` | `5e-16` | Gradient energy coefficient κ [J·m²/mol] |
| `--kappa_i` | `1,1,1,1` | Per-component scaling of κ |
| `--include_cubic_anisotropy` | `True` | Enable/disable elastic driving force (`--no_include_cubic_anisotropy` to disable) |
| `--free_energy_reference` | `elastic_free` | What the free energy G already contains; selects the coherency kernel. `elastic_free`: G is purely chemical → anisotropic kernel B(n) − ⟨B⟩ (zero orientational mean; soft directions promote decomposition). `random_solution`: G already includes the elastic energy of the random solid solution (as assessed CALPHAD data do) → full kernel B(n) ≥ 0 (coherency suppresses decomposition). The isotropic part ⟨B⟩·δX² and the random-solution term ⟨B⟩·X(1−X) sum to a constant in a closed system, which is why the reference decides. Runs with `random_solution` go to `elastic_cubic_randomsolution_…` |
| `--total_timesteps` | `100 000` | Maximum number of time steps |
| `--steps_per_ctld` | `1 000` | Target steps per characteristic time of linear decomposition (sets initial Δt) |
| `--time_linear_end_multiplier` | `2` | Switch from fixed Δt to adaptive stepping after this multiple of CTLD (early linear regime) |
| `--mw` | `100` | System length as multiple of the dominant spinodal wavelength |
| `--ppw` | `16` | Spatial resolution: grid points per dominant wavelength |
| `--threads` | `1` | Numba parallel threads (optimal ~16 for 3D) |
| `--fft_workers` | `1` | scipy.fft threads for elastic kernel (`-1` = all cores) |
| `--atomic_radius_tag` | `senkov` | Atomic radius convention: `senkov`, `kittel`, `riedlich`, `miracle` |
| `--fluctuation` | `1e-5` | Amplitude of initial random composition fluctuations |
| `--seed` | *(random)* | Seed for the initial fluctuations. If omitted, one is drawn and written to `metadata.json`, so every run can be reproduced |
| `--load_path` | *(empty)* | Start from a saved state instead of random noise: a `.npz` file or a run directory (uses its `data/step_000000000_initial.npz`). Grid size must match |
| `--output_dir` | `./results` | Root directory for run output (`run/launch.py` passes `<repo>/results`) |

---

## Using a different alloy system

The materials library supports any combination of the 15 built-in elements:

> **Fe, Mn, Ni, Co, Cu, Cr, Al, Ti, V, Mo, W, Nb, Ta, Hf, Zr**

For elements outside this list, [mendeleev](https://mendeleev.readthedocs.io/) is used as a fallback (install with `pip install mendeleev`).

To run a simulation with a different 5-component alloy, pass `--elements` on the command line:

```bash
python examples/simulate.py \
    --elements Fe,Cr,Ni,Co,Cu \
    --temperature 1000k \
    --initial_composition 0.2,0.2,0.2,0.2 \
    ...
```

The CALPHAD column names (`x(Cr)`, `Gm.x(Ni)`, `Mob(Fe)`, …) are derived automatically from `--elements`, so no code changes are needed for the data loader.

For the elastic constants, replace `load_elastic_constants()` in `phasefield5d/simulate.py` with a Voigt mixing estimate:

```python
from phasefield5d.materials import voigt_elastic_constants
c11, c12, c44 = voigt_elastic_constants(cfg.elements, cfg.initial_composition)
```

> **Note:** The CALPHAD tables (thermodynamic and mobility data) must be re-generated for the new alloy system in ThermoCalc. The solver is fixed to 5 components (4 independent + 1 dependent); the number of elements cannot be changed without rewriting the 4D interpolation module.

---

## Simplex clamping

At each time step, the code checks whether the sum of composition components exceeds 1 (which would violate the mole-fraction constraint X_Fe = 1 − Σ X_i). If so, affected grid points are renormalised:

```python
sums = current_composition.sum(axis=-1)
mask = sums > 1.0
current_composition[mask] /= sums[mask, None]
```

This clamp is a **safety net for large systems** where numerical diffusion can cause small drift at the Fe = 0 boundary over many time steps. It does not trigger under normal conditions. If you observe it firing frequently, it indicates either an excessively large time step (reduce `--upper_limit`) or a composition trajectory approaching a miscibility-gap boundary where the adaptive stepper should naturally slow down.

---

## Repository structure

```
phasefield5d/
├── phasefield5d/               # Installable Python package
│   ├── materials/              # Per-element property database + alloy builder
│   │   ├── database.py         # Curated data for 15 HEA elements
│   │   ├── elements.py         # get_element_data() with mendeleev fallback
│   │   └── alloy.py            # build_alloy_constants(), voigt_elastic_constants()
│   ├── elasticity/
│   │   ├── constants.py        # Material constant loaders
│   │   ├── energies.py         # Vegard-law misfit strains, molar volume
│   │   └── anisotropy.py       # Khachaturyan / Cahn B(n), Y(n) kernels
│   ├── thermodynamics/
│   │   └── io.py               # CALPHAD table loading
│   ├── kinetics/
│   │   └── operators.py        # Linear stability analysis (eigenvalue problem)
│   ├── solver/
│   │   ├── config.py           # SimulationConfig dataclass + argparse CLI
│   │   ├── operators.py        # Laplacian and ±gradient operators (Numba)
│   │   ├── fluxes.py           # Composition flux divergence
│   │   ├── mobility.py         # Dyadic mobility matrix (Numba)
│   │   ├── interpolation.py    # 4D CALPHAD grid interpolation (Numba + KD-tree)
│   │   ├── elastic.py          # FFT elastic driving force (rank-1 fast path)
│   │   ├── system.py           # Timestepping, CTLD, Fourier grid builders
│   │   ├── io.py               # Save states, figures, traces, metadata
│   │   └── post_process.py     # Convert .npz snapshots to VTK / VTI
│   ├── utils/                  # Shared helpers (figures, diagnostics, transforms)
│   ├── analysis/               # Post-simulation analysis tools
│   │   └── correlation.py      # Spatial correlation analysis (autocorr, cross-corr, spectral)
│   ├── simulate.py             # Simulation driver (main loop)
│   └── cli.py                  # `simulate-spinodal` entry point
├── notebooks/
│   └── correlation_analysis.ipynb  # Interactive visualisation of correlation results
├── examples/
│   └── simulate.py             # Thin wrapper around phasefield5d.simulate.main
├── run/
│   └── launch.py               # Parameter sweep launcher (subprocess-based)
├── data/FeMnNiCoCu_fcc/        # NOT in repo — see data/FeMnNiCoCu_fcc/DATA_FORMAT.md
├── logs/                       # Created at runtime by launch.py
├── tests/
│   ├── test_smoke.py           # Geometry, elastic kernels, timestepping (no CALPHAD)
│   └── test_materials.py       # Materials library (23 tests, no CALPHAD)
└── pyproject.toml
```

---

## Output

Each run creates a timestamped directory tree under `results/` in the current working directory (or under `--output_dir`):

```
results/
└── Fe60Mn10Ni20Co5Cu5_at_873k_1dim/       ← composition + temperature + dimensionality
    └── elastic_cubic_direction100/          ← model tag
        └── cells1600_dx1e-08_..._20250101_120000/
            ├── metadata.json               # all simulation parameters
            ├── timeseries_info.csv         # per-save scalars (see below)
            ├── timeseries_info.json        # column schema for the CSV
            ├── data/
            │   ├── step_000000000_initial.npz
            │   └── step_000001234.npz      # composition array + timestep/time/dt
            └── snapshots/
                ├── step_000000000_initial.png
                └── step_000001234.png      # 1D line / 2D colourmap / 3D mid-slice
```

**`timeseries_info.csv` columns** (one row per save event):

| Column(s) | Description |
|---|---|
| `timestep`, `time`, `dt`, `t_cfl` | Step index, physical time (s), time increment (s), CFL bound (s; recomputed from the live mobility field every 100 steps) |
| `cfl_ratio` | `dt / t_cfl` — CFL safety margin (< 1 = stable) |
| `net[4]` | Spatial sum of unscaled dX/dt per component; ≈ 0 for periodic CH (no source) |
| `composition_change_max`, `_s{0..3}` | Max \|dX/dt\| over space (all components; then per component) |
| `mass[4]` | Total moles per component — mass conservation check (should be constant) |
| `total_flux[4]` | Net face-flux sum per component; ≈ 0 for periodic BCs |
| `comp_min_s{0..3}`, `comp_max_s{0..3}` | Spatial min/max of each independent component |
| `comp_fe_min` | `1 − max(ΣX_s)` — lower bound on the implicit Fe fraction |
| `comp_var_s{0..3}` | Spatial variance of each component — spinodal decomposition amplitude |
| `f_grad` | Gradient (interfacial) energy proxy: `−½ dx^d Σ X·κ∇²X` |

`.npz` files store `current_composition` with shape `(Nx[, Ny[, Nz]], 4)` and scalar keys `timestep`, `time`, `dt`.

**Regenerate snapshot PNGs** from `.npz` data (useful after visualisation code changes):

```bash
make-snapshots results/my_run/

# Skip frames that already exist
make-snapshots results/my_run/ --no-overwrite
```

**Generate an animated GIF** from the snapshot PNGs (requires `pillow`):

```bash
pip install "phasefield5d[gif]"

# One GIF per skip rate (every frame, every 5th, every 10th) — saved next to snapshots/
make-gif results/my_run/

# Single GIF, every 5th frame, 80 ms per frame
make-gif results/my_run/snapshots/ --skip 5 --duration 80

# From Python
from phasefield5d.solver.post_process import batch_generate_gifs
batch_generate_gifs("results/my_run/snapshots/", skips=[1, 5, 10])
```

**Generate an MP4** (requires `imageio[ffmpeg]`):

```bash
pip install "phasefield5d[mp4]"

# One MP4 per skip rate — saved next to snapshots/
make-mp4 results/my_run/

# Single MP4, every 5th frame, 30 fps
make-mp4 results/my_run/snapshots/ --skip 5 --fps 30

# From Python
from phasefield5d.solver.post_process import batch_generate_mp4s
batch_generate_mp4s("results/my_run/snapshots/", skips=[1, 5, 10])
```

**Run spatial correlation analysis** (time-resolved autocorrelation and cross-correlation matrices; 1D and 2D runs, in 2D radially averaged over |r| and |k|):

```bash
# Compute and save to <run_dir>/correlation_results.npz
make-correlations results/my_run/

# With options
make-correlations results/my_run/ --max-lag 200 --kspace --no-periodic   # --no-periodic: 1D only

# From Python
from phasefield5d.analysis.correlation import analyze_run, save_results
results = analyze_run("results/my_run/", compute_kspace=True)
save_results(results, "results/my_run/correlation_results.npz")
```

Then open `notebooks/correlation_analysis.ipynb` for interactive visualisation (colour limits, selected time steps, axis scales).

**Convert to VTK/VTI** for ParaView (3D runs; works for any dimensionality):

```bash
# Binary VTI — recommended (default)
make-vtk results/my_run/

# With physical spacing (metres)
make-vtk results/my_run/ --spacing 1e-10 1e-10 1e-10

# Legacy ASCII VTK — maximum compatibility
make-vtk results/my_run/ --format vtk

# From Python
from phasefield5d.solver.post_process import batch_npz_to_vti
batch_npz_to_vti("results/my_run/data/", spacing=(1e-10, 1e-10, 1e-10))
```

---

## How to Cite

If you use **phasefield5d** in published work, please cite both the software
and the accompanying paper (once published):

### Software

```bibtex
@software{phasefield5d,
  author       = {Marschall, Niklas},
  title        = {{phasefield5d}: Multi-component {Cahn--Hilliard} phase-field
                  simulation for spinodal decomposition in high-entropy alloys},
  date         = {2026-05-22},
  version      = {0.1.0},
  url          = {https://github.com/nmmatters/phasefield5d},
  note         = {MIT Licence}
}
```

### Paper

> *[Authors, Title, Journal, Year — to be updated upon publication]*

```bibtex
@article{phasefield5d_paper,
  author  = {},
  title   = {},
  journal = {},
  year    = {},
  volume  = {},
  pages   = {},
  doi     = {}
}
```

---

## License

MIT — see `LICENSE`.
