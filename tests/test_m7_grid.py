"""M7 tests: grid sampling (spec section 9, M7; section 4).

The first three tests are the M7 acceptance test from the spec, on
hand-made runs. The rest cover the grid itself, real runs, and refusals.
Run with:  pytest tests/test_m7_grid.py -v
"""

import numpy as np
import pytest

from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import Run, single_run
from stochsim.grid import grid_run, grid_values, time_grid
from stochsim.model import compile_model


def hand_run(times, a_values):
    """A hand-made run of one species A."""
    return Run(species=["A"], times=np.array(times, dtype=float),
               counts=np.array(a_values, dtype=np.int64).reshape(-1, 1))


# ---- M7 acceptance -------------------------------------------------------------

def test_hand_made_run_gives_5_4_3():
    run = hand_run([0, 0.5, 1.7], [5, 4, 3])
    assert grid_run(run, t_end=2, dt=1)[:, 0].tolist() == [5, 4, 3]


def test_firing_exactly_at_grid_time_counts_there():
    run = hand_run([0, 1.0], [5, 4])
    assert grid_run(run, t_end=2, dt=1)[:, 0].tolist() == [5, 4, 4]


def test_two_rows_at_the_same_time_use_the_later_row():
    run = hand_run([0, 1.0, 1.0], [5, 4, 0])
    assert grid_run(run, t_end=2, dt=1)[:, 0].tolist() == [5, 0, 0]


# ---- The grid (spec section 4) -------------------------------------------------------

def test_grid_times():
    assert time_grid(2, 1).tolist() == [0, 1, 2]
    assert time_grid(2.5, 1).tolist() == [0, 1, 2]          # M = floor(2.5) = 2
    assert time_grid(0.5, 1).tolist() == [0]                # dt longer than the run
    assert time_grid(0, 1).tolist() == [0]


def test_grid_for_the_validation_settings():
    grid = time_grid(50, 0.5)                               # V1, V2: 101 points
    assert len(grid) == 101 and grid[0] == 0.0 and grid[-1] == 50.0


def test_grid_times_are_j_times_dt_without_drift():
    grid = time_grid(100, 0.1)
    assert len(grid) == 1001
    assert grid.tolist() == [j * 0.1 for j in range(1001)]


@pytest.mark.parametrize("t_end, dt", [(10, 0), (10, -1), (10, float("nan")),
                                       (10, float("inf")), (-1, 1), (float("inf"), 1)])
def test_bad_grid_settings_refused(t_end, dt):
    with pytest.raises(ValueError):
        time_grid(t_end, dt)


# ---- Real runs -----------------------------------------------------------------------

def compiled(text):
    return compile_model(check_model(text))


def test_example_run_matches_the_definition_point_by_point():
    # Independent check: for each grid time, look for the last row at or
    # before it with a plain loop, exactly as written in spec section 4.
    run = single_run(compiled(EXAMPLE_MODEL), 100.0, 42)
    grid = time_grid(100.0, 0.5)
    expected = []
    for t in grid:
        i = max(i for i, s in enumerate(run.times) if s <= t)
        expected.append(run.counts[i].tolist())
    assert grid_run(run, 100.0, 0.5).tolist() == expected


def test_output_shape_and_boundary_species():
    run = single_run(compiled(EXAMPLE_MODEL), 100.0, 42)
    gridded = grid_run(run, 100.0, 1.0)
    assert gridded.shape == (101, 5)
    assert gridded[0].tolist() == [100, 50, 0, 0, 10]       # t = 0: initial state
    assert set(gridded[:, 4]) == {10}                       # X stays 10


def test_run_that_stops_early_holds_its_last_state():
    run = single_run(compiled("A -> ; k\nA = 3\nk = 1"), 100.0, 1)   # over by t = 0.7
    gridded = grid_run(run, 100.0, 10.0)[:, 0]
    assert gridded.tolist() == [3] + [0] * 10


def test_run_stopped_at_firing_cap_is_refused():
    run = single_run(compiled("J1: A -> 2 A; k\nA = 1\nk = 1"), 100.0, 1, max_firings=30)
    assert run.stopped_at_cap
    with pytest.raises(ValueError, match="firing limit"):
        grid_run(run, 100.0, 1.0)


def test_grid_values_works_on_plain_arrays():
    times = np.array([0.0, 0.3, 0.3, 2.0])
    counts = np.array([[1, 9], [2, 8], [3, 7], [4, 6]])
    assert grid_values(times, counts, np.array([0.0, 0.3, 1.0, 5.0])).tolist() == [
        [1, 9], [3, 7], [3, 7], [4, 6]]



# ---- Rounding tolerance (team decision, M7) ------------------------------------------

@pytest.mark.parametrize("t_end, dt, points", [
    (0.7, 0.1, 8),     # 0.7 / 0.1 = 6.999999999999999 on a computer
    (2.3, 0.1, 24),    # 22.999999999999996
    (0.3, 0.1, 4),     # 2.9999999999999996
    (0.6, 0.2, 4),     # 2.9999999999999996
])
def test_last_grid_point_is_not_lost_to_rounding(t_end, dt, points):
    grid = time_grid(t_end, dt)
    assert len(grid) == points
    assert grid[-1] == pytest.approx(t_end, abs=1e-12)


def test_tolerance_does_not_change_real_partial_steps():
    assert time_grid(2.5, 1).tolist() == [0, 1, 2]
    assert len(time_grid(0.6999, 0.1)) == 7          # really below 0.7: ends at 0.6


def test_last_grid_point_a_hair_above_t_end_holds_the_final_state():
    run = single_run(compiled("A -> ; k\nA = 1000\nk = 1"), 0.7, 5)
    gridded = grid_run(run, 0.7, 0.1)[:, 0]
    assert len(gridded) == 8
    assert gridded[-1] == run.counts[-1, 0]           # the state at t_end
