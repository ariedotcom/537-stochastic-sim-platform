"""Tellurium reference for V2 (spec section 6). Run locally by the team.

Exports the V2 model with our Antimony exporter, loads it with te.loada, sets
the Gillespie seed once, runs r.reset(); r.gillespie(0, 50, 101) 500 times,
and writes the gridded means and SDs as a CSV in the same format as our
ensemble CSV. Upload that file in the app's Validation tab (V2) when the app
cannot call Tellurium itself (e.g. on Streamlit Community Cloud).

    pip install tellurium
    python validation/tellurium_reference.py          # writes tellurium_reference.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # find stochsim

from stochsim.checker import check_model                  # noqa: E402
from stochsim.csv_output import ensemble_to_csv          # noqa: E402
from stochsim.ensemble import EnsembleResult             # noqa: E402
from stochsim.export_antimony import to_antimony         # noqa: E402
from stochsim.validation import (V2_DT, V2_MODEL, V2_RUNS, V2_T_END,   # noqa: E402
                                 V2_TELLURIUM_SEED, tellurium_reference)


def main() -> None:
    checked = check_model(V2_MODEL)
    species = checked.species
    print(f"Running {V2_RUNS} Tellurium Gillespie runs to t = {V2_T_END:g} "
          f"(seed {V2_TELLURIUM_SEED}) …")
    grid, mean, sd = tellurium_reference(
        to_antimony(checked), species,
        progress=lambda d, n: print(f"  run {d} of {n}", end="\r", flush=True))
    result = EnsembleResult(species=species, grid=grid, mean=mean, sd=sd,
                            n_runs=V2_RUNS, seed=V2_TELLURIUM_SEED, t_end=V2_T_END,
                            dt=V2_DT, final_states=None, overlays=None)
    out = Path("tellurium_reference.csv")
    out.write_text(ensemble_to_csv(result))
    print(f"\nWrote {out.resolve()}")


if __name__ == "__main__":
    main()
