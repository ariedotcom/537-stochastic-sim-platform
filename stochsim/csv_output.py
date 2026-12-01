"""CSV files for download (spec section 1, "Output examples").

Single run (M6): header "time,A,B,...", then one row per recorded state
(the initial state at t = 0, then one row per firing).
The ensemble CSV is added in M8/M9.

Numbers are written with repr(float(...)) for times and plain integers for
counts. repr gives the shortest text that reads back to exactly the same
number, and always the same text for the same number, so a repeated seed
gives a byte-identical file (V3).
"""

from __future__ import annotations

from stochsim.gillespie import Run


def run_to_csv(run: Run) -> str:
    """The single-run CSV as text, with "\\n" line endings."""
    lines = [",".join(["time"] + run.species)]
    for t, counts in zip(run.times.tolist(), run.counts.tolist()):
        lines.append(",".join([repr(float(t))] + [str(int(c)) for c in counts]))
    return "\n".join(lines) + "\n"
