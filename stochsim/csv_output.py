"""CSV files for download (spec section 1, "Output examples").

Single run (M6): header "time,A,B,...", then one row per recorded state
(the initial state at t = 0, then one row per firing).
Ensemble (M8): header "time,A_mean,A_sd,B_mean,B_sd,...", one row per grid
point.

Numbers are written with repr(float(...)) for times and plain integers for
counts. repr gives the shortest text that reads back to exactly the same
number, and always the same text for the same number, so a repeated seed
gives a byte-identical file (V3).
"""

from __future__ import annotations

from stochsim.ensemble import EnsembleResult
from stochsim.gillespie import Run


def run_to_csv(run: Run) -> str:
    """The single-run CSV as text, with "\\n" line endings."""
    lines = [",".join(["time"] + run.species)]
    for t, counts in zip(run.times.tolist(), run.counts.tolist()):
        lines.append(",".join([repr(float(t))] + [str(int(c)) for c in counts]))
    return "\n".join(lines) + "\n"


def grid_time_text(t: float) -> str:
    """A grid time for the CSV, rounded to 12 significant digits.

    Grid times are j * dt, which a computer may store with a rounding hair
    (3 * 0.1 is 0.30000000000000004). They stand for the round grid times,
    so they are written as such ("0.3"). Still deterministic, so a repeated
    seed gives a byte-identical file.
    """
    return repr(float(f"{t:.12g}"))


def ensemble_to_csv(result: EnsembleResult) -> str:
    """The ensemble CSV as text (spec section 1), with "\n" line endings."""
    header = ["time"]
    for name in result.species:
        header += [f"{name}_mean", f"{name}_sd"]
    lines = [",".join(header)]
    for j, t in enumerate(result.grid.tolist()):
        cells = [grid_time_text(t)]
        for s in range(len(result.species)):
            cells += [repr(float(result.mean[j, s])), repr(float(result.sd[j, s]))]
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"
