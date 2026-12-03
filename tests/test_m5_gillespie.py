"""M5 tests: single Gillespie run (spec section 9, M5; section 3).

The first group is the M5 acceptance test from the spec (all with
t_end = 100). Statistical tests use a fixed seed written into the test, so
they give the same result every time (spec section 9). Runs n = 0, 1, ...
use the children of SeedSequence(seed), as ensembles will (spec section 4).

The second group feeds the engine chosen random numbers, so each step of
spec section 3 can be checked against a hand calculation.
Run with:  pytest tests/test_m5_gillespie.py -v
"""

import math

import numpy as np
import pytest

from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import simulate, single_run
from stochsim.model import compile_model

T_END = 100.0


def compiled(text):
    checked = check_model(text)
    assert checked.ok, [p.message for p in checked.errors]
    return compile_model(checked)


def many_runs(model, n, seed, t_end=T_END):
    children = np.random.SeedSequence(seed).spawn(n)
    return [simulate(model, t_end, np.random.default_rng(child)) for child in children]


# ---- M5 acceptance ---------------------------------------------------------------

@pytest.mark.parametrize("seed", [1, 2, 3, 42])
def test_example_model_times_counts_and_boundary(seed):
    model = compiled(EXAMPLE_MODEL)
    run = single_run(model, T_END, seed)
    assert len(run.times) > 100                      # the run did something
    assert run.times[0] == 0.0
    assert np.all(np.diff(run.times) > 0)            # strictly increasing
    assert run.times[-1] <= T_END
    assert run.counts.min() >= 0                     # never negative
    x = run.counts[:, run.species.index("X")]
    assert np.all(x == 10)                           # boundary X is constant


def test_branching_fraction_ending_in_b():
    # r2 test: A -> B (k = 1) and A -> C (k = 3); P(B) = 1/4.
    model = compiled("A -> B; k1\nA -> C; k2\nA = 1\nB = 0\nC = 0\nk1 = 1\nk2 = 3")
    runs = many_runs(model, 4000, seed=20261201)
    b = model.species.index("B")
    assert all(run.counts[-1].sum() == 1 for run in runs)   # every run fired once
    fraction_b = np.mean([run.counts[-1, b] == 1 for run in runs])
    assert abs(fraction_b - 0.25) <= 0.021


def test_waiting_time_mean():
    # r1 test: A -> (k = 0.5); the firing time is exponential with mean 2.
    model = compiled("A -> ; k\nA = 1\nk = 0.5")
    runs = many_runs(model, 2000, seed=20261202)
    assert all(len(run.times) == 2 for run in runs)          # every run fired
    mean_time = np.mean([run.times[1] for run in runs])
    assert abs(mean_time - 2.0) <= 0.13


# ---- More checks on real runs ------------------------------------------------------

def test_each_step_is_one_column_of_the_stoichiometry_matrix():
    model = compiled(EXAMPLE_MODEL)
    run = single_run(model, T_END, 7)
    columns = {tuple(col) for col in model.stoichiometry.T}
    steps = {tuple(step) for step in np.diff(run.counts, axis=0)}
    assert steps <= columns


def test_initial_state_is_first_row():
    model = compiled(EXAMPLE_MODEL)
    run = single_run(model, T_END, 1)
    assert run.species == ["A", "B", "C", "D", "X"]
    assert run.counts[0].tolist() == [100, 50, 0, 0, 10]


def test_run_stops_when_nothing_can_happen():
    # A = 3 and A -> : exactly 3 firings, then a0 = 0 (this is the M6 model).
    model = compiled("A -> ; k\nA = 3\nk = 1")
    run = single_run(model, T_END, 5)
    assert run.counts[:, 0].tolist() == [3, 2, 1, 0]
    assert len(run.times) == 4


def test_nothing_happens_if_all_propensities_start_at_zero():
    model = compiled("A -> B; k\nA = 0\nB = 4\nk = 1")
    run = single_run(model, T_END, 5)
    assert run.times.tolist() == [0.0] and run.counts.tolist() == [[0, 4]]


def test_t_end_zero_records_only_initial_state():
    model = compiled(EXAMPLE_MODEL)
    assert len(single_run(model, 0.0, 1).times) == 1


def test_same_seed_same_run_and_different_seed_different_run():
    model = compiled(EXAMPLE_MODEL)
    one, again, other = (single_run(model, T_END, s) for s in (42, 42, 43))
    assert np.array_equal(one.times, again.times) and np.array_equal(one.counts, again.counts)
    assert not np.array_equal(one.times[:20], other.times[:20])


def test_fixed_time_event_is_applied_from_m13():
    # Until M13 events were ignored (spec section 9, M3). Now the run is the
    # same as without the event up to t = 20, then has an event row with A = 0.
    v1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"
    plain = single_run(compiled(v1), 60.0, 9)
    with_event = single_run(compiled(v1 + "at time > 20: A = 0\n"), 60.0, 9)
    before = plain.times < 20
    n = int(before.sum())
    assert np.array_equal(with_event.times[:n], plain.times[:n])
    assert np.array_equal(with_event.counts[:n], plain.counts[:n])
    assert with_event.times[n] == 20.0 and with_event.counts[n, 0] == 0


def test_bad_t_end_refused():
    model = compiled(EXAMPLE_MODEL)
    for bad in (-1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            single_run(model, bad, 1)


# ---- Hand-checked steps with chosen random numbers -----------------------------------

class ChosenNumbers:
    """Stands in for a random number generator; returns the given numbers in order."""

    def __init__(self, *numbers):
        self.numbers = list(numbers)

    def random(self):
        return self.numbers.pop(0)


BRANCHING = "A -> B; k1\nA -> C; k2\nA = 1\nB = 0\nC = 0\nk1 = 1\nk2 = 3"


def test_r1_gives_tau_and_r2_picks_reaction_2():
    # a = (1, 3), a0 = 4. tau = -ln(1 - 0.5) / 4. r2 * a0 = 1.2: the running
    # totals are 1, 4, and the first one above 1.2 is reaction 2 (A -> C).
    run = simulate(compiled(BRANCHING), T_END, ChosenNumbers(0.5, 0.3))
    assert run.times[1] == pytest.approx(math.log(2) / 4)
    assert run.counts[1].tolist() == [0, 0, 1]


def test_r2_picks_reaction_1():
    # r2 * a0 = 0.8 < 1, so reaction 1 (A -> B).
    run = simulate(compiled(BRANCHING), T_END, ChosenNumbers(0.5, 0.2))
    assert run.counts[1].tolist() == [0, 1, 0]


def test_r2_on_the_boundary_goes_to_the_next_reaction():
    # r2 * a0 = 1.0 exactly: total 1 is not > 1, so reaction 2.
    run = simulate(compiled(BRANCHING), T_END, ChosenNumbers(0.5, 0.25))
    assert run.counts[1].tolist() == [0, 0, 1]


def test_zero_propensity_reaction_is_never_chosen():
    # Reaction 1 needs B, which is 0. Even with r2 = 0, reaction 2 fires.
    text = "B -> C; k1\nA -> C; k2\nA = 1\nB = 0\nC = 0\nk1 = 5\nk2 = 1"
    run = simulate(compiled(text), T_END, ChosenNumbers(0.5, 0.0))
    after = dict(zip(run.species, run.counts[1].tolist()))   # species order: B, C, A
    assert after == {"A": 0, "B": 0, "C": 1}


def test_r1_zero_gives_tau_zero_without_log_error():
    # 1 - r1 = 1, so tau = 0 (no log(0) problem).
    run = simulate(compiled(BRANCHING), T_END, ChosenNumbers(0.0, 0.1))
    assert run.times[1] == 0.0


def test_firing_after_t_end_is_not_recorded():
    # a0 = 4 and tau = -ln(1 - r1)/4 = 2.5 > t_end = 2: the run stops.
    r1 = 1 - math.exp(-10)
    run = simulate(compiled(BRANCHING), 2.0, ChosenNumbers(r1, 0.5))
    assert run.times.tolist() == [0.0]


def test_draws_two_numbers_per_firing_in_order():
    # A = 2 decays: two firings use exactly four numbers (r1, r2, r1, r2),
    # then a0 = 0 and no more numbers are drawn.
    rng = ChosenNumbers(0.5, 0.5, 0.25, 0.5, 0.9)
    run = simulate(compiled("A -> ; k\nA = 2\nk = 1"), T_END, rng)
    assert run.times[1] == pytest.approx(math.log(2) / 2)                 # a0 = 2
    assert run.times[2] == pytest.approx(math.log(2) / 2 - math.log(0.75))  # a0 = 1
    assert rng.numbers == [0.9]
