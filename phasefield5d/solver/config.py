"""Simulation configuration: dataclass + argparse parser."""
import argparse
from dataclasses import dataclass
from typing import List

import numpy as np


def parse_float_list(s: str, *, expected_len: int | None = None) -> List[float]:
    vals = [float(x) for x in s.replace(";", ",").split(",") if x.strip() != ""]
    if expected_len is not None and len(vals) != expected_len:
        raise argparse.ArgumentTypeError(f"Expected {expected_len} values, got {len(vals)}")
    return vals


def composition_type(s: str, *, ncomp: int) -> np.ndarray:
    return np.array(parse_float_list(s, expected_len=ncomp), dtype=float)


def add_bool_flag(parser, name: str, default: bool = False, help_on: str = "", help_off: str = ""):
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true",
                       help=help_on or f"Enable {name.replace('-', ' ')}.")
    group.add_argument(f"--no_{name}", dest=dest, action="store_false",
                       help=help_off or f"Disable {name.replace('-', ' ')}.")
    parser.set_defaults(**{dest: default})


@dataclass
class SimulationConfig:
    # alloy
    elements: List[str]          # all elements, first = dependent (e.g. ["Fe","Mn","Ni","Co","Cu"])
    # thermodynamics
    temperature: str
    data_path: str
    resolution: float
    system_dim: int
    atomic_radius_tag: str
    # composition
    initial_composition: np.ndarray
    fluctuation: float
    # system size
    mw: int
    ppw: int
    # energy gradient
    kappa_value: float
    kappa_i: np.ndarray
    # elasticity (cubic anisotropy only)
    include_cubic_anisotropy: bool
    free_energy_reference: str  # "elastic_free" or "random_solution" (selects the kernel)
    direction: np.ndarray  # for 1D: simulation direction; for 2D: plane normal
    # time scale & adaptivity
    total_timesteps: int
    steps_per_ctld: int
    time_linear_end_multiplier: float
    lower_limit: float
    upper_limit: float
    safety: float
    # save logic
    early_stage_frames: int
    late_burst_duration_ctld: int
    late_burst_frames: int
    late_tail_frames: int
    # initial state
    seed: int                    # RNG seed for the initial fluctuations (always set)
    load_path: str               # .npz state or run dir to start from ("" = random)
    # output
    output_dir: str              # results root ("" = ./results)
    # log
    log_name: str
    # threads
    threads: int
    fft_workers: int


def build_parser(ncomp: int = 4) -> argparse.ArgumentParser:  # ncomp is always 4; kept for internal use
    p = argparse.ArgumentParser(
        prog="simulate_spinodal",
        description="Run multi-component Cahn–Hilliard / elastic simulation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    thermo = p.add_argument_group("thermodynamics")
    thermo.add_argument("--elements", type=str, default="Fe,Mn,Ni,Co,Cu",
                        help="Comma-separated element list; first element is the dependent "
                             "component (e.g. Fe,Mn,Ni,Co,Cu). Sets ncomp = len-1.")
    thermo.add_argument("--temperature", type=str, default="873K")
    thermo.add_argument("--data_path", type=str, default="",
                        help="Path to CALPHAD data directory. Defaults to "
                             "<repo_root>/data/FeMnNiCoCu_fcc.")
    thermo.add_argument("--resolution", type=float, default=0.01)
    thermo.add_argument("--system_dim", type=int, choices=[1, 2, 3], default=1)
    thermo.add_argument("--atomic_radius_tag", type=str, default="senkov")

    comp = p.add_argument_group("composition")
    comp.add_argument("--initial_composition",
                      type=lambda s: composition_type(s, ncomp=4),
                      default="0.1,0.2,0.2,0.5")
    comp.add_argument("--fluctuation", type=float, default=1e-5)

    sysg = p.add_argument_group("system size")
    sysg.add_argument("--mw", type=int, default=100)
    sysg.add_argument("--ppw", type=int, default=16)

    kappa = p.add_argument_group("energy gradient")
    kappa.add_argument("--kappa_value", type=float, default=5e-16)
    kappa.add_argument("--kappa_i",
                       type=lambda s: np.array(parse_float_list(s, expected_len=4), dtype=float).reshape(1, 4),
                       default="1,1,1,1")

    elast = p.add_argument_group("elasticity")
    add_bool_flag(elast, "include_cubic_anisotropy", default=True)
    elast.add_argument(
        "--free_energy_reference", choices=("elastic_free", "random_solution"),
        default="elastic_free",
        help="What the free energy G already contains; selects the coherency kernel. "
             "elastic_free: G is purely chemical -> anisotropic kernel B(n) - <B> "
             "(zero orientational mean). random_solution: G already includes the "
             "elastic energy of the random solid solution (e.g. assessed CALPHAD data) "
             "-> full kernel B(n) >= 0. Default: elastic_free.",
    )
    elast.add_argument("--direction",
                       type=lambda s: np.array(parse_float_list(s, expected_len=3), dtype=int),
                       default="1,0,0")

    timeg = p.add_argument_group("time scale")
    timeg.add_argument("--total_timesteps", type=int, default=100_000)
    timeg.add_argument("--steps_per_ctld", type=int, default=1_000)
    timeg.add_argument("--time_linear_end_multiplier", type=float, default=2)

    adapt = p.add_argument_group("adaptive step limits")
    adapt.add_argument("--lower_limit", type=float, default=1e-5)
    adapt.add_argument("--upper_limit", type=float, default=1e-3)
    adapt.add_argument("--safety", type=float, default=0.9)

    save = p.add_argument_group("save logic")
    save.add_argument("--early_stage_frames", type=int, default=100)
    save.add_argument("--late_burst_duration_ctld", type=int, default=100)
    save.add_argument("--late_burst_frames", type=int, default=700)
    save.add_argument("--late_tail_frames", type=int, default=300)

    init = p.add_argument_group("initial state")
    init.add_argument("--seed", type=int, default=None,
                      help="Seed for the initial random fluctuations. If omitted, a "
                           "random seed is drawn and recorded in metadata.json so the "
                           "run can be reproduced.")
    init.add_argument("--load_path", default="",
                      help="Start from a saved state instead of random fluctuations: "
                           "a .npz file or a run directory (uses its "
                           "data/step_000000000_initial.npz).")

    out = p.add_argument_group("output")
    out.add_argument("--output_dir", default="",
                     help="Root directory for results (default: ./results in the "
                          "current working directory).")

    log = p.add_argument_group("log name")
    log.add_argument("--log_name", type=str, default=None)

    perf = p.add_argument_group("performance")
    perf.add_argument("--threads", type=int, default=1)
    perf.add_argument("--fft_workers", type=int, default=1,
                      help="Threads for scipy.fft (elastic kernel). -1 = all cores.")

    return p


def parse_args_to_config(argv: List[str] | None = None) -> SimulationConfig:
    args = build_parser(ncomp=4).parse_args(argv)
    elements = [e.strip() for e in args.elements.split(",") if e.strip()]
    if len(elements) != 5:
        raise ValueError(
            f"--elements must list exactly 5 elements (got {len(elements)}: {elements}). "
            "phasefield5d is a 5-component solver; the number of components is fixed."
        )
    return SimulationConfig(
        elements=elements,
        temperature=str(args.temperature),
        data_path=str(args.data_path),
        resolution=float(args.resolution),
        system_dim=int(args.system_dim),
        atomic_radius_tag=str(args.atomic_radius_tag),
        initial_composition=np.asarray(args.initial_composition, dtype=float),
        fluctuation=float(args.fluctuation),
        mw=int(args.mw),
        ppw=int(args.ppw),
        kappa_value=float(args.kappa_value),
        kappa_i=np.asarray(args.kappa_i, dtype=float),
        include_cubic_anisotropy=bool(args.include_cubic_anisotropy),
        free_energy_reference=str(args.free_energy_reference),
        direction=np.asarray(args.direction, dtype=int),
        total_timesteps=int(args.total_timesteps),
        steps_per_ctld=int(args.steps_per_ctld),
        time_linear_end_multiplier=float(args.time_linear_end_multiplier),
        lower_limit=float(args.lower_limit),
        upper_limit=float(args.upper_limit),
        safety=float(args.safety),
        early_stage_frames=int(args.early_stage_frames),
        late_burst_duration_ctld=int(args.late_burst_duration_ctld),
        late_burst_frames=int(args.late_burst_frames),
        late_tail_frames=int(args.late_tail_frames),
        seed=(int(args.seed) if args.seed is not None
              else int(np.random.SeedSequence().generate_state(1)[0])),
        load_path=str(args.load_path),
        output_dir=str(args.output_dir),
        log_name=args.log_name or "",
        threads=int(args.threads),
        fft_workers=int(args.fft_workers),
    )
