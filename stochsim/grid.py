"""M7: put one run onto a regular time grid.

Spec references:
  - section 4, "Time grid" (the grid, and the value at each grid point)
  - section 9, M7 (acceptance test)

The grid is t_j = j * dt for j = 0, 1, ..., M, with M = floor(t_end / dt),
computed with a tiny tolerance (team decision, M7; see time_grid).
The value at t_j is the state in the LAST recorded row at or before t_j:

    x(t_j) = x(s_i),  i = max{ i : s_i <= t_j }

computed with numpy.searchsorted(times, grid, side="right") - 1, so
  * a firing exactly at t_j counts at t_j;
  * if several rows share a time (event rows, from M13), the last one is used;
  * a run that stopped early because nothing could happen (a0 = 0) holds its
    last state to the end of the grid.

A run stopped at the firing cap (team decision, M6) is refused: its state
after the stop is unknown, so holding its last state would be wrong.
"""

from __future__ import annotations

import math

import numpy as np

from stochsim.gillespie import Run

# Added to t_end / dt before rounding down (team decision, M7).
GRID_TOLERANCE = 1e-9


def time_grid(t_end: float, dt: float) -> np.ndarray:
    """The grid times t_j = j * dt, j = 0 ... floor(t_end / dt) (spec section 4).

    Each t_j is computed as j * dt (not by adding dt repeatedly), so rounding
    errors do not build up along the grid.

    Tolerance (team decision, M7): computers store most decimals inexactly,
    so e.g. 0.7 / 0.1 is 6.999999999999999 and a plain floor would give
    M = 6, silently dropping the grid point at 0.7. Adding GRID_TOLERANCE
    before the floor fixes this. It is far smaller than any real gap, so
    genuine cases such as t_end = 2.5, dt = 1 (M = 2) are unchanged. The last
    grid time can then be a rounding hair above t_end (7 * 0.1 is
    0.7000000000000001); runs record nothing after t_end, so the value there
    is the state at t_end.
    """
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError("The time step Δt must be a number > 0.")
    if not (math.isfinite(t_end) and t_end >= 0):
        raise ValueError("The end time must be a number ≥ 0.")
    m = math.floor(t_end / dt + GRID_TOLERANCE)
    return np.arange(m + 1) * dt


def grid_values(times: np.ndarray, counts: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The recorded state at each grid time: one row per grid point.

    times must start at 0 and never decrease (as every recorded run does);
    counts has one row per recorded time.
    """
    rows = np.searchsorted(times, grid, side="right") - 1
    # times[0] = 0 <= every grid time, so no row number is -1.
    return counts[rows]


def grid_run(run: Run, t_end: float, dt: float) -> np.ndarray:
    """A run on the grid: array of shape (grid points, species).

    Raises ValueError for a run stopped at the firing cap (state unknown
    after the stop).
    """
    if run.stopped_at_cap:
        raise ValueError("This run stopped at the firing limit, so its state after "
                         "the stop is unknown and it cannot be put on the time grid.")
    return grid_values(run.times, run.counts, time_grid(t_end, dt))
