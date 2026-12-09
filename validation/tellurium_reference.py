"""Tellurium reference for validation test V2 (Stochastic Simulation Platform).

A standalone script: it needs only Tellurium (which installs NumPy), not the
rest of the platform's code, so it can be downloaded from the app's
Validation tab and run anywhere.

What it does (spec section 6, V2): loads the V2 model into Tellurium with
te.loada, sets the Gillespie seed once, runs r.reset(); r.gillespie(0, 50, 101)
500 times, and writes the means and standard deviations at times 0, 0.5, ...,
50 to tellurium_reference.csv, in the same format as the platform's ensemble
CSV. The app already includes a copy of this file, made this way, and V2 is
judged against it; uploading your own (Validation tab, V2) is optional and
only adds your lines to the plot.

How to run it (in a Terminal, in the folder where this file is):

    pip install tellurium
    python tellurium_reference.py

It takes under a minute and writes tellurium_reference.csv in the same
folder. The same settings give the same file every time on the same computer
and Tellurium version.
"""

import sys
from pathlib import Path

# ---- Settings: must match V2 in the platform (stochsim/validation.py) -----------------
RUNS = 500
T_END = 50.0
DT = 0.5
SEED = 2028                  # the Tellurium ensemble's seed (set once, before all runs)
SPECIES = ["A", "B", "C", "D", "X"]
OUTPUT = "tellurium_reference.csv"

# The V2 model (the spec's example model) as the platform's Antimony export
# writes it. Each rate law is the platform's mass-action propensity, so
# Tellurium simulates exactly the same model.
ANTIMONY = """\
// Exported by the Stochastic Simulation Platform.
// Rate laws are the mass-action propensities of the platform
// (molecule counts in a compartment of size 1).

compartment default_compartment = 1;
substanceOnly species A in default_compartment, B in default_compartment, C in default_compartment, D in default_compartment, $X in default_compartment;

// Reactions
J1: A + B -> C; k1*A*B;
J2: C -> A + B; k2*C;
J3: 2 A -> D; k3*A*(A-1)/2;
J4: -> A; k4;
J5: D ->; k5*D;
J6: $X -> A; k6*X;

// Initial amounts (molecule counts)
A = 100;
B = 50;
C = 0;
D = 0;
X = 10;

// Rate constants
k1 = 0.001;
k2 = 0.1;
k3 = 0.0005;
k4 = 2;
k5 = 0.05;
k6 = 0.2;
"""


def simulate():
    """RUNS Gillespie runs read off at times 0, DT, ..., T_END.

    Returns (times, means, sds); means and sds have one row per time and one
    column per species, in the order of SPECIES. SDs divide by RUNS - 1.
    """
    import numpy as np
    import tellurium as te

    points = int(round(T_END / DT)) + 1
    r = te.loada(ANTIMONY)
    r.setIntegrator("gillespie")
    r.getIntegrator().setValue("seed", SEED)
    selections = ["time"] + SPECIES
    runs = np.empty((RUNS, points, len(SPECIES)))
    for n in range(RUNS):
        r.reset()
        out = np.array(r.gillespie(0, T_END, points, selections=selections))
        runs[n] = out[:, 1:]
        print(f"  run {n + 1} of {RUNS}", end="\r", flush=True)
    print()
    return out[:, 0], runs.mean(axis=0), runs.std(axis=0, ddof=1)


def to_csv(times, means, sds):
    """The platform's ensemble CSV format: header time,A_mean,A_sd,..., then one
    row per time. Times are written rounded to 12 significant digits ("0.5",
    not "0.5000000000001"); means and SDs exactly (repr)."""
    header = ["time"]
    for name in SPECIES:
        header += [f"{name}_mean", f"{name}_sd"]
    lines = [",".join(header)]
    for j, t in enumerate(times.tolist()):
        cells = [repr(float(f"{t:.12g}"))]
        for s in range(len(SPECIES)):
            cells += [repr(float(means[j, s])), repr(float(sds[j, s]))]
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


def main():
    try:
        import tellurium  # noqa: F401
    except ImportError:
        sys.exit("Tellurium is not installed. Install it with:  pip install tellurium")
    print(f"Running {RUNS} Tellurium Gillespie runs of the V2 model to t = {T_END:g} "
          f"(seed {SEED}) ...")
    times, means, sds = simulate()
    out = Path(OUTPUT)
    out.write_text(to_csv(times, means, sds))
    print(f"Wrote {out.resolve()}")
    print("Optional: upload it in the app (Validation tab, V2) to plot it next to "
          "the built-in reference.")


if __name__ == "__main__":
    main()
