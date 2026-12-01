"""M8 tests: ensemble statistics and seeds (spec section 9, M8; section 4).

The first three tests are the M8 acceptance test from the spec. The decay
ensemble (N = 500) takes several seconds, so it is run once and shared.
Run with:  pytest tests/test_m8_ensemble.py -v
"""

import numpy as np
import pytest

from stochsim import gillespie
from stochsim.checker import check_model
from stochsim.csv_output import ensemble_to_csv, grid_time_text
from stochsim.ensemble import (OVERLAY_RUNS, EnsembleStopped, Welford,
                               run_ensemble)
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import simulate
from stochsim.grid import grid_values, time_grid
from stochsim.model import compile_model

DECAY = "A -> ; k\nA = 1000\nk = 0.1"   # the M8 model: A -> ; 0.1 with A = 1000


def compiled(text):
    return compile_model(check_model(text))


@pytest.fixture(scope="module")
def decay_ensemble():
    return run_ensemble(compiled(DECAY), n_runs=500, t_end=50.0, dt=0.5, seed=20261208)


# ---- M8 acceptance --------------------------------------------------------------

def test_welford_matches_numpy_on_random_500_by_101_array():
    data = np.random.default_rng(1).normal(100.0, 15.0, size=(500, 101))
    stats = Welford(101)
    for row in data:                       # each row plays the part of one run
        stats.update(row)
    assert np.max(np.abs(stats.mean - np.mean(data, axis=0))) <= 1e-9
    assert np.max(np.abs(stats.sd - np.std(data, axis=0, ddof=1))) <= 1e-9


def test_decay_mean_within_3_se_of_exact_at_95_percent_of_points(decay_ensemble):
    result = decay_ensemble
    exact = 1000 * np.exp(-0.1 * result.grid)
    mean, sd = result.mean[:, 0], result.sd[:, 0]
    se = sd / np.sqrt(result.n_runs)
    within = np.abs(mean - exact) <= 3 * se
    assert within.mean() >= 0.95


def test_same_seed_gives_identical_ensemble_csv():
    model = compiled(EXAMPLE_MODEL)
    first = ensemble_to_csv(run_ensemble(model, 20, 20.0, 0.5, seed=42)).encode()
    again = ensemble_to_csv(run_ensemble(model, 20, 20.0, 0.5, seed=42)).encode()
    other = ensemble_to_csv(run_ensemble(model, 20, 20.0, 0.5, seed=43)).encode()
    assert first == again
    assert first != other


# ---- Scientific check: the SD as well as the mean --------------------------------------

def test_decay_sd_matches_binomial_theory(decay_ensemble):
    # Each molecule survives to t with probability p = exp(-0.1 t), so the count
    # is Binomial(1000, p) with SD sqrt(1000 p (1 - p)). The standard error of a
    # sample SD from N runs is about SD / sqrt(2 (N - 1)).
    result = decay_ensemble
    p = np.exp(-0.1 * result.grid[1:])                   # t > 0 (SD is 0 at t = 0)
    exact_sd = np.sqrt(1000 * p * (1 - p))
    se_of_sd = exact_sd / np.sqrt(2 * (result.n_runs - 1))
    within = np.abs(result.sd[1:, 0] - exact_sd) <= 3 * se_of_sd
    assert within.mean() >= 0.95


def test_decay_mean_at_time_zero_is_exact(decay_ensemble):
    assert decay_ensemble.mean[0, 0] == 1000 and decay_ensemble.sd[0, 0] == 0


# ---- Seeds (spec section 4) --------------------------------------------------------

def test_run_n_uses_child_n_of_the_seed_sequence():
    model = compiled(EXAMPLE_MODEL)
    result = run_ensemble(model, 5, 20.0, 1.0, seed=7)
    children = np.random.SeedSequence(7).spawn(5)
    grid = time_grid(20.0, 1.0)
    for n in (0, 3):
        run = simulate(model, 20.0, np.random.default_rng(children[n]))
        assert np.array_equal(result.overlays[n], grid_values(run.times, run.counts, grid))


def test_runs_are_different_from_each_other():
    result = run_ensemble(compiled(EXAMPLE_MODEL), 5, 20.0, 1.0, seed=7)
    assert len({o.tobytes() for o in result.overlays}) == 5


# ---- What is kept -------------------------------------------------------------------

def test_result_shapes_and_kept_data(decay_ensemble):
    result = decay_ensemble
    assert result.species == ["A"] and len(result.grid) == 101
    assert result.mean.shape == result.sd.shape == (101, 1)
    assert result.final_states.shape == (500, 1)
    assert result.overlays.shape == (OVERLAY_RUNS, 101, 1)
    # Final states are each run's value at t_end, i.e. the last grid point.
    assert np.array_equal(result.final_states[:OVERLAY_RUNS, 0], result.overlays[:, -1, 0])
    assert result.final_states.mean() == pytest.approx(result.mean[-1, 0])


def test_fewer_than_100_runs_keeps_them_all_as_overlays():
    result = run_ensemble(compiled(DECAY), 7, 5.0, 1.0, seed=1)
    assert result.overlays.shape[0] == 7


def test_mean_and_sd_equal_numpy_on_the_overlays_when_all_are_kept():
    result = run_ensemble(compiled(EXAMPLE_MODEL), 30, 20.0, 0.5, seed=3)
    runs = result.overlays.astype(float)                      # all 30 runs kept
    assert np.allclose(result.mean, runs.mean(axis=0), rtol=0, atol=1e-9)
    assert np.allclose(result.sd, runs.std(axis=0, ddof=1), rtol=0, atol=1e-9)


def test_boundary_species_has_zero_sd():
    result = run_ensemble(compiled(EXAMPLE_MODEL), 10, 20.0, 1.0, seed=3)
    x = result.species.index("X")
    assert set(result.mean[:, x]) == {10.0} and set(result.sd[:, x]) == {0.0}


def test_progress_is_reported_after_every_run():
    calls = []
    run_ensemble(compiled(DECAY), 4, 1.0, 0.5, seed=1,
                 progress=lambda done, total: calls.append((done, total)))
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]


# ---- Refusals ---------------------------------------------------------------------

def test_fewer_than_two_runs_refused():
    with pytest.raises(ValueError, match="at least 2"):
        run_ensemble(compiled(DECAY), 1, 10.0, 1.0, seed=1)


def test_welford_sd_needs_two_updates():
    stats = Welford(3)
    stats.update([1, 2, 3])
    with pytest.raises(ValueError):
        stats.sd


def test_ensemble_stops_if_a_run_reaches_the_firing_cap(monkeypatch):
    monkeypatch.setattr(gillespie, "MAX_FIRINGS", 30)
    with pytest.raises(EnsembleStopped, match="Run 1 of 5 stopped at the firing limit"):
        run_ensemble(compiled("J1: A -> 2 A; k\nA = 1\nk = 1"), 5, 100.0, 1.0, seed=1)


# ---- Ensemble CSV (spec section 1) ----------------------------------------------------

def test_ensemble_csv_header_and_rows():
    result = run_ensemble(compiled(EXAMPLE_MODEL), 10, 2.0, 0.5, seed=1)
    lines = ensemble_to_csv(result).splitlines()
    assert lines[0] == "time,A_mean,A_sd,B_mean,B_sd,C_mean,C_sd,D_mean,D_sd,X_mean,X_sd"
    assert len(lines) == 1 + 5                                    # t = 0, 0.5, ..., 2
    assert lines[1] == "0.0,100.0,0.0,50.0,0.0,0.0,0.0,0.0,0.0,10.0,0.0"
    assert [line.split(",")[0] for line in lines[1:]] == ["0.0", "0.5", "1.0", "1.5", "2.0"]


def test_ensemble_csv_values_read_back_exactly():
    result = run_ensemble(compiled(EXAMPLE_MODEL), 10, 2.0, 0.5, seed=1)
    rows = [list(map(float, line.split(",")[1:])) for line in ensemble_to_csv(result).splitlines()[1:]]
    values = np.array(rows)
    assert np.array_equal(values[:, 0::2], result.mean)
    assert np.array_equal(values[:, 1::2], result.sd)


def test_grid_times_written_without_rounding_hairs():
    assert grid_time_text(3 * 0.1) == "0.3"               # stored as 0.30000000000000004
    assert grid_time_text(7 * 0.1) == "0.7"
    assert grid_time_text(50.0) == "50.0" and grid_time_text(0.0) == "0.0"
