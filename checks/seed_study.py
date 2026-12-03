"""Hand check: repeat the statistical tests with many seeds.

The statistical tests in tests/ use one fixed seed each, so they give the
same result every time (spec section 9). Passing with one seed could be
luck. This script repeats them with many seeds and compares the results
with theory. It is not part of pytest because it takes a few minutes.

Run from the repository's top folder:

    python checks/seed_study.py m5          # about 1 minute
    python checks/seed_study.py m8          # about 5 minutes
    python checks/seed_study.py m8 --seeds 10    # quicker, fewer seeds
    python checks/seed_study.py v1          # about 8 minutes
    python checks/seed_study.py v2          # about 4 minutes; needs Tellurium
    python checks/seed_study.py v4          # about 7 minutes
    python checks/seed_study.py v5          # about 7 minutes

With the default number of seeds, the output must match the tables in
docs/acceptance/M5.md, M8.md, M10.md and M11.md exactly (V4 and V5 have no
reference table yet: the team records the first result in M14.md) (same code, same seeds, same
numbers). With a different number of seeds, the numbers change but should
still look right (see the notes printed at the end).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # find stochsim

from stochsim.checker import check_model          # noqa: E402
from stochsim.ensemble import run_ensemble        # noqa: E402
from stochsim.gillespie import simulate           # noqa: E402
from stochsim.model import compile_model          # noqa: E402


def compiled(text):
    return compile_model(check_model(text))


def m5(n_seeds: int) -> None:
    """M5: branching fraction (tests r2) and waiting time (tests r1)."""
    branching = compiled("A -> B; k1\nA -> C; k2\nA = 1\nB = 0\nC = 0\nk1 = 1\nk2 = 3")
    waiting = compiled("A -> ; k\nA = 1\nk = 0.5")
    fractions, means = [], []
    for seed in range(n_seeds):
        children = np.random.SeedSequence(seed).spawn(4000)
        fractions.append(np.mean([
            simulate(branching, 100.0, np.random.default_rng(c)).counts[-1, 1] == 1
            for c in children]))
        children = np.random.SeedSequence(10_000 + seed).spawn(2000)
        means.append(np.mean([
            simulate(waiting, 100.0, np.random.default_rng(c)).times[1]
            for c in children]))
    fractions, means = np.array(fractions), np.array(means)

    print(f"M5 seed study: {n_seeds} seeds")
    print("| Test | Average | Theory | Spread (SD) | Theory | Seeds passing |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(f"| branching fraction | {fractions.mean():.4f} | 0.25 | "
          f"{fractions.std(ddof=1):.4f} | {np.sqrt(0.25 * 0.75 / 4000):.4f} | "
          f"{np.mean(np.abs(fractions - 0.25) <= 0.021):.1%} |")
    print(f"| mean waiting time | {means.mean():.4f} | 2.0 | "
          f"{means.std(ddof=1):.4f} | {2 / np.sqrt(2000):.4f} | "
          f"{np.mean(np.abs(means - 2.0) <= 0.13):.1%} |")
    print("\nLooks right if: each average is close to its theory value, each spread "
          "is close to its theory value, and about 99.7% of seeds pass (the "
          "tolerances are about 3 standard errors).")


def m8(n_seeds: int) -> None:
    """M8: decay ensemble mean and SD against exact (binomial) theory."""
    decay = compiled("A -> ; k\nA = 1000\nk = 0.1")
    n = 500
    mean_fraction, sd_fraction = [], []
    for seed in range(n_seeds):
        result = run_ensemble(decay, n, 50.0, 0.5, seed=1000 + seed)
        exact_mean = 1000 * np.exp(-0.1 * result.grid)
        se = result.sd[:, 0] / np.sqrt(n)
        mean_fraction.append(np.mean(np.abs(result.mean[:, 0] - exact_mean) <= 3 * se))
        p = np.exp(-0.1 * result.grid[1:])
        exact_sd = np.sqrt(1000 * p * (1 - p))
        se_sd = exact_sd / np.sqrt(2 * (n - 1))
        sd_fraction.append(np.mean(np.abs(result.sd[1:, 0] - exact_sd) <= 3 * se_sd))
        print(f"  seed {seed + 1} of {n_seeds} done", end="\r", flush=True)
    mean_fraction, sd_fraction = np.array(mean_fraction), np.array(sd_fraction)

    print(f"M8 seed study: {n_seeds} seeds, N = {n} runs each" + " " * 10)
    print("| Check | Points within 3 SE, average | Lowest | Seeds passing (≥ 95% of points) |")
    print("| --- | --- | --- | --- |")
    print(f"| mean vs 1000·e^(−0.1t) | {mean_fraction.mean():.1%} | "
          f"{mean_fraction.min():.1%} | {np.sum(mean_fraction >= 0.95)} of {n_seeds} |")
    print(f"| SD vs binomial theory | {sd_fraction.mean():.1%} | "
          f"{sd_fraction.min():.1%} | {np.sum(sd_fraction >= 0.95)} of {n_seeds} |")
    print("\nLooks right if: the averages are near 99.7%, and nearly all seeds pass. "
          "An occasional SD miss is expected: neighbouring grid points are "
          "correlated, so one unlucky stretch moves many points together.")


def v1(n_seeds: int) -> None:
    """V1 (M10): mean and variance/mean of final A against Poisson(100)."""
    from stochsim.validation import V1_MEAN_LIMIT, V1_RATIO_LIMIT, run_v1
    means, ratios, passed = [], [], 0
    for seed in range(n_seeds):
        result = run_v1(seed=500 + seed)
        means.append(result.mean)
        ratios.append(result.ratio)
        passed += result.passed
        print(f"  seed {seed + 1} of {n_seeds} done", end="\r", flush=True)
    means, ratios = np.array(means), np.array(ratios)

    print(f"V1 seed study: {n_seeds} seeds, 1,000 runs each" + " " * 10)
    print("| Statistic | Average | Theory | Spread (SD) | Theory | Seeds within limit |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(f"| mean of final A | {means.mean():.3f} | 100 | {means.std(ddof=1):.3f} | "
          f"{np.sqrt(100 / 1000):.3f} | "
          f"{np.sum(np.abs(means - 100) < V1_MEAN_LIMIT)} of {n_seeds} |")
    print(f"| variance / mean | {ratios.mean():.4f} | 1 | {ratios.std(ddof=1):.4f} | "
          f"{np.sqrt(2 / 999):.4f} | "
          f"{np.sum(np.abs(ratios - 1) < V1_RATIO_LIMIT)} of {n_seeds} |")
    print(f"\nV1 passed for {passed} of {n_seeds} seeds.")
    print("\nLooks right if: both averages are close to theory and nearly every seed "
          "passes (each limit is about 3 standard errors). The spreads should be in "
          "the right range, but a spread estimated from only 10 seeds is rough: it is "
          "itself uncertain by about a quarter, so 0.023 against 0.045 can happen by "
          "chance (see docs/acceptance/M10.md).")


def v2(n_seeds: int) -> None:
    """V2 (M11): our simulator against Tellurium on the same model, with the
    calibrated pass marks (team decision, M11). Needs Tellurium."""
    from stochsim import validation as val
    from stochsim.export_antimony import to_antimony
    if not val.tellurium_available():
        print("This study needs Tellurium: pip install tellurium")
        return
    checked = check_model(val.V2_MODEL)
    model = compile_model(checked)
    antimony = to_antimony(checked)
    rows = []
    for seed in range(n_seeds):
        ours = run_ensemble(model, val.V2_RUNS, val.V2_T_END, val.V2_DT, seed=900 + seed)
        _, mean, sd = val.tellurium_reference(antimony, model.species, seed=1900 + seed)
        a = val.agreement(model.species, ours.grid, ours.mean, ours.sd, val.V2_RUNS,
                          mean, sd, val.V2_RUNS)
        rows.append((a.mean_summary[0], a.sd_summary[0],
                     max(a.mean_summary[1], a.sd_summary[1]), a.passed))
        print(f"  seed {seed + 1} of {n_seeds} done", end="\r", flush=True)
    rows = np.array(rows, dtype=float)

    print(f"V2 seed study: {n_seeds} seed pairs, {val.V2_RUNS} runs in each simulator" + " " * 10)
    print("| Compared | Points with z within ±2, average | Lowest | Largest z (either sign) |")
    print("| --- | --- | --- | --- |")
    print(f"| means | {rows[:, 0].mean():.1%} | {rows[:, 0].min():.1%} | |")
    print(f"| SDs | {rows[:, 1].mean():.1%} | {rows[:, 1].min():.1%} | |")
    print(f"| either | | | {rows[:, 2].max():.2f} |")
    print(f"\nV2 passed for {int(rows[:, 3].sum())} of {n_seeds} seed pairs "
          f"(pass marks: ≥ {val.AGREEMENT_WITHIN:.0%} of points within 2, no |z| above "
          f"{val.AGREEMENT_Z_LIMIT:g}).")
    print("\nLooks right if: the averages are near 95% (what two agreeing simulators "
          "give) and nearly every pair passes (about 99% are expected to).")


def v4(n_seeds: int) -> None:
    """V4 (M14): V1 model with and without 49 null events, agreement criterion."""
    from stochsim import validation as val
    with_events, without = val.compiled(val.V4_MODEL), val.compiled(val.V1_MODEL)
    rows = []
    for seed in range(n_seeds):
        a = run_ensemble(with_events, val.V4_RUNS, val.V4_T_END, val.V4_DT, seed=3000 + seed)
        b = run_ensemble(without, val.V4_RUNS, val.V4_T_END, val.V4_DT, seed=4000 + seed)
        ag = val.agreement(without.species, a.grid, a.mean, a.sd, val.V4_RUNS,
                           b.mean, b.sd, val.V4_RUNS)
        rows.append((ag.mean_summary[0], ag.sd_summary[0],
                     max(ag.mean_summary[1], ag.sd_summary[1]), ag.passed))
        print(f"  seed {seed + 1} of {n_seeds} done", end="\r", flush=True)
    rows = np.array(rows, dtype=float)
    print(f"V4 seed study: {n_seeds} seed pairs, {val.V4_RUNS} runs each" + " " * 10)
    print("| Compared | Points with z within ±2, average | Lowest |")
    print("| --- | --- | --- |")
    print(f"| means | {rows[:, 0].mean():.1%} | {rows[:, 0].min():.1%} |")
    print(f"| SDs | {rows[:, 1].mean():.1%} | {rows[:, 1].min():.1%} |")
    print(f"\nLargest |z| seen: {rows[:, 2].max():.2f}.")
    print(f"V4 passed for {int(rows[:, 3].sum())} of {n_seeds} seed pairs (pass marks: "
          f"≥ {val.AGREEMENT_WITHIN:.0%} within 2, no |z| above {val.AGREEMENT_Z_LIMIT:g}).")
    print("\nLooks right if: the averages are near 95% and nearly every pair passes. "
          "The pass marks were calibrated for V2 (500 runs, 5 species); V4 has "
          "1,000 runs and 1 species, so this study is what confirms them for V4.")


def v5(n_seeds: int) -> None:
    """V5 (M14): V1 model with "at time > 20: A = 0" against the exact ODE."""
    from stochsim import validation as val
    model = val.compiled(val.V5_MODEL)
    at_20 = int(round(20 / val.V5_DT))
    rows = []
    for seed in range(n_seeds):
        zeros = [0]

        def check(gridded):
            zeros[0] += int(gridded[at_20, 0] == 0)

        r = run_ensemble(model, val.V5_RUNS, val.V5_T_END, val.V5_DT, seed=5000 + seed,
                         each_run=check)
        result = val.judge_v5(r.grid, r.mean[:, 0], r.sd[:, 0], val.V5_RUNS, zeros[0])
        rows.append((result.within, result.every_run_zero, result.passed))
        print(f"  seed {seed + 1} of {n_seeds} done", end="\r", flush=True)
    rows = np.array(rows, dtype=float)
    print(f"V5 seed study: {n_seeds} seeds, {val.V5_RUNS} runs each" + " " * 10)
    print(f"| Points within 2 SE of the ODE, average | Lowest | Seeds with every run 0 at t = 20 |")
    print("| --- | --- | --- |")
    print(f"| {rows[:, 0].mean():.1%} | {rows[:, 0].min():.1%} | {int(rows[:, 1].sum())} of {n_seeds} |")
    print(f"\nV5 passed for {int(rows[:, 2].sum())} of {n_seeds} seeds "
          f"(pass mark: ≥ {val.V5_WITHIN:.0%} of points within 2 SE, spec section 6).")
    print("\nLooks right if: every seed has every run at 0 at t = 20 (this part must "
          "never fail), and the average is near 95%. Note: if about half the seeds "
          "fail the 95% mark while the average is near 95%, the simulator is fine and "
          "the pass mark is the problem (as found for V2; see M14.md).")


STUDIES = {"m5": (m5, 300), "m8": (m8, 40), "v1": (v1, 10), "v2": (v2, 40),
           "v4": (v4, 20), "v5": (v5, 40)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study", choices=sorted(STUDIES), help="which milestone's study")
    parser.add_argument("--seeds", type=int, default=None,
                        help="number of seeds (default: the number used in the acceptance doc)")
    args = parser.parse_args()
    study, default_seeds = STUDIES[args.study]
    n_seeds = args.seeds or default_seeds
    start = time.perf_counter()
    study(n_seeds)
    print(f"\nTook {time.perf_counter() - start:.0f} s.")


if __name__ == "__main__":
    main()
