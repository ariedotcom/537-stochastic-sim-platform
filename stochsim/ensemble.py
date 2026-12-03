"""M8: ensemble of N runs, with mean and SD at every grid point.

Spec references:
  - section 4, "ensemble mean and sample standard deviation", Welford,
    what is kept (final values, first min(N, 100) runs), and "Seeds"
  - section 9, M8 (acceptance test)

How an ensemble is run
----------------------
  1. The grid t_j = j * dt is made once (stochsim.grid.time_grid).
  2. Run n (n = 0 ... N-1) uses the n-th child of SeedSequence(seed).spawn(N),
     giving independent, reproducible random streams.
  3. Each run is put on the grid as soon as it finishes and added to a
     Welford accumulator, so memory does not grow with N.
  4. Kept as well: every run's final state (for the V1 histogram) and the
     first min(N, 100) gridded runs (for overlays in the plot, M9).

The grid may have at most GRID_POINT_LIMIT points (team decision, M9).

If any run stops at the firing cap (team decision, M6), the ensemble stops
with EnsembleStopped: its state after the stop is unknown, so a mean or SD
that included it would be silently wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stochsim.gillespie import simulate
from stochsim.grid import grid_values, time_grid
from stochsim.model import CompiledModel

OVERLAY_RUNS = 100   # gridded runs kept for overlays (spec section 4)

# Most grid points an ensemble may have (team decision, M9). Without a limit,
# a small dt with a long end time (e.g. dt = 0.0001 to t = 100) would need
# gigabytes just for the kept overlay runs. At the limit the overlays take
# about 40 MB for 5 species. The validation tests use 101 to 401 points.
GRID_POINT_LIMIT = 10_001


class EnsembleStopped(Exception):
    """An ensemble could not be finished (a run reached the firing cap)."""


class Welford:
    """Running mean and sample SD of equally shaped arrays (Welford's method).

    After each update(x):  count += 1
                           delta  = x - mean
                           mean  += delta / count
                           m2    += delta * (x - mean)     (new mean)
    The sample SD is sqrt(m2 / (count - 1)), the same as numpy.std(ddof=1).
    Only mean and m2 are stored, whatever the number of updates.
    """

    def __init__(self, shape):
        self.count = 0
        self.mean = np.zeros(shape, dtype=np.float64)
        self.m2 = np.zeros(shape, dtype=np.float64)

    def update(self, x) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    @property
    def sd(self) -> np.ndarray:
        if self.count < 2:
            raise ValueError("A standard deviation needs at least 2 runs.")
        # m2 cannot be negative in exact arithmetic; clip rounding noise.
        return np.sqrt(np.maximum(self.m2, 0.0) / (self.count - 1))


@dataclass
class EnsembleResult:
    species: list[str]
    grid: np.ndarray            # grid times, shape (points,)
    mean: np.ndarray            # shape (points, species)
    sd: np.ndarray              # shape (points, species)
    n_runs: int
    seed: int
    t_end: float
    dt: float
    final_states: np.ndarray    # shape (n_runs, species): each run's state at t_end
    overlays: np.ndarray        # shape (min(n_runs, 100), points, species)


def run_ensemble(model: CompiledModel, n_runs: int, t_end: float, dt: float,
                 seed: int, progress=None, each_run=None) -> EnsembleResult:
    """Run N simulations and return their gridded mean and SD (spec section 4).

    progress, if given, is called as progress(runs_done, n_runs) after each
    run (the Ensemble tab's progress bar, M9).
    each_run, if given, is called as each_run(gridded) with every run's
    gridded values, shape (grid points, species), without keeping them (used
    by V5 to check every run, M14).
    """
    if n_runs < 2:
        raise ValueError("An ensemble needs at least 2 runs (N ≥ 2), because the "
                         "standard deviation divides by N − 1.")
    grid = time_grid(t_end, dt)
    if len(grid) > GRID_POINT_LIMIT:
        raise ValueError(
            f"Δt is too small for this end time: the time grid would have "
            f"{len(grid):,} points, and the limit is {GRID_POINT_LIMIT:,}. "
            f"Use Δt ≥ {t_end / (GRID_POINT_LIMIT - 1):.6g} (end time / "
            f"{GRID_POINT_LIMIT - 1:,}).")
    n_species = len(model.species)

    stats = Welford((len(grid), n_species))
    final_states = np.zeros((n_runs, n_species), dtype=np.int64)
    overlays = np.zeros((min(n_runs, OVERLAY_RUNS), len(grid), n_species), dtype=np.int64)

    children = np.random.SeedSequence(seed).spawn(n_runs)
    for n, child in enumerate(children):
        run = simulate(model, t_end, np.random.default_rng(child))
        if run.stopped_at_cap:
            raise EnsembleStopped(
                f"Run {n + 1} of {n_runs} stopped at the firing limit, at time "
                f"{run.times[-1]:.6g} of {t_end:g}. The ensemble was stopped, because "
                "means and SDs would be wrong after that time. The model may be "
                "growing without limit: check its rate constants, or use a shorter "
                "end time.")
        gridded = grid_values(run.times, run.counts, grid)
        stats.update(gridded)
        if each_run is not None:
            each_run(gridded)
        final_states[n] = run.counts[-1]
        if n < len(overlays):
            overlays[n] = gridded
        if progress is not None:
            progress(n + 1, n_runs)

    return EnsembleResult(
        species=list(model.species), grid=grid, mean=stats.mean.copy(), sd=stats.sd,
        n_runs=n_runs, seed=seed, t_end=t_end, dt=dt,
        final_states=final_states, overlays=overlays)
