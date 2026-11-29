"""Command-line entry point for phasefield5d simulations.

After ``pip install phasefield5d`` (editable or not), run:

    simulate-spinodal [options...]

All options are identical to those accepted by ``examples/simulate.py``.
See ``simulate-spinodal --help`` for the full list.
"""


def main() -> None:
    """Entry point for the ``simulate-spinodal`` console script."""
    from phasefield5d.simulate import main as _sim_main
    _sim_main()
