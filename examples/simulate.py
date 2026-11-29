"""Run a phasefield5d Cahn-Hilliard simulation.

The simulation driver lives in :mod:`phasefield5d.simulate`; this script is a
thin wrapper so existing commands keep working:

    python examples/simulate.py --temperature 873K --system_dim 1 ...

Equivalent:  ``simulate-spinodal ...``  or  ``python -m phasefield5d.simulate ...``

For a different alloy system, edit the material-constant section of
``phasefield5d/simulate.py`` (see the comments there).
"""
from phasefield5d.simulate import main

if __name__ == "__main__":
    main()
