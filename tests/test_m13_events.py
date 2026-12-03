"""M13 tests: fixed-time events (spec section 9, M13; section 3.1).

The first group is the M13 acceptance test; "every run" is checked over 200
independent runs (children of one SeedSequence, as in an ensemble). The
second group feeds the engine chosen random numbers, as in M5, so each rule
of section 3.1 can be checked by hand.
Run with:  pytest tests/test_m13_events.py -v
"""

import math

import numpy as np
import pytest

from stochsim.checker import check_model
from stochsim.csv_output import run_to_csv
from stochsim.gillespie import simulate, single_run
from stochsim.model import compile_model

V1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"


def compiled(text):
    checked = check_model(text)
    assert checked.ok, [p.message for p in checked.errors]
    return compile_model(checked)


def many_runs(text, n=200, t_end=60.0, seed=13):
    model = compiled(text)
    return model, [simulate(model, t_end, np.random.default_rng(c))
                   for c in np.random.SeedSequence(seed).spawn(n)]


class ChosenNumbers:
    """Stands in for a random number generator; returns the given numbers in order."""
    def __init__(self, *numbers):
        self.numbers = list(numbers)

    def random(self):
        return self.numbers.pop(0)


# ---- M13 acceptance ---------------------------------------------------------------------

def test_event_parses_and_wrong_comparison_is_rejected_with_line_number():
    assert check_model(V1 + "at time > 20: A = 0").ok
    model = check_model(V1 + "at time < 20: A = 0")
    assert [p.message for p in model.errors] == ["Syntax error on line 6"]


def test_every_run_has_an_event_row_at_t20_with_a_zero():
    model, runs = many_runs(V1 + "at time > 20: A = 0")
    a = model.species.index("A")
    for run in runs:
        rows = np.flatnonzero(run.times == 20.0)
        assert len(rows) == 1 and run.counts[rows[0], a] == 0
        assert run.counts[rows[0] - 1, a] > 0          # A was not already 0
        assert "\n20.0,0\n" in run_to_csv(run)         # and the CSV shows it


def test_simultaneous_events_evaluate_right_hand_sides_first():
    text = V1 + "J3: B -> ; k3\nB = 0\nk3 = 0\nat time > 5: A = 0\nat time > 5: B = A"
    model, runs = many_runs(text, t_end=20.0)
    a, b = model.species.index("A"), model.species.index("B")
    for run in runs:
        [row] = np.flatnonzero(run.times == 5.0)        # one row: one event group
        assert run.counts[row, a] == 0
        assert run.counts[row, b] == run.counts[row - 1, a] > 0


# ---- Real runs --------------------------------------------------------------------------

def test_rate_constant_set_to_zero_stops_births():
    model, runs = many_runs(V1 + "at time > 10: k1 = 0", n=50, t_end=40.0)
    for run in runs:
        after = run.counts[run.times >= 10.0, 0]
        assert np.all(np.diff(after) <= 0)               # only deaths after t = 10


def test_event_after_t_end_never_fires_and_event_at_t_end_does():
    model = compiled(V1 + "at time > 30: A = 0")
    assert 30.0 not in single_run(model, 29.0, 1).times
    run = single_run(model, 30.0, 1)
    assert run.times[-1] == 30.0 and run.counts[-1, 0] == 0


def test_events_with_different_times_fire_in_time_order():
    text = V1 + "at time > 8: A = 7\nat time > 3: A = 5"
    run = single_run(compiled(text), 10.0, 4)
    rows = {t: int(c) for t, c in zip(run.times, run.counts[:, 0]) if t in (3.0, 8.0)}
    assert rows == {3.0: 5, 8.0: 7}


def test_same_seed_reproduces_a_run_with_events():
    model = compiled(V1 + "at time > 20: A = 0, k1 = 5")
    one, two = single_run(model, 60.0, 42), single_run(model, 60.0, 42)
    assert run_to_csv(one) == run_to_csv(two)


def test_state_triggered_events_still_ignored_until_m15():
    plain = single_run(compiled(V1), 30.0, 3)
    with_state_event = single_run(compiled(V1 + "at A > 50: k1 = 0"), 30.0, 3)
    assert np.array_equal(plain.counts, with_state_event.counts)


# ---- Hand-checked steps with chosen random numbers -----------------------------------------

def test_event_before_next_firing_discards_tau_and_j():
    # A = 0, births at rate 10: a0 = 10. r1 gives tau = -ln(1 - r1)/10 = 2
    # (firing at t = 2), but the event at T = 1 comes first: it is applied at
    # t = 1 and that tau and j are discarded. Step 1 then draws new numbers.
    late = 1 - math.exp(-20)                     # gives a long tau
    rng = ChosenNumbers(late, 0.0, 0.5, 0.0, late, 0.0)
    run = simulate(compiled(V1 + "at time > 1: A = 7"), 1.5, rng)
    assert run.times[:2].tolist() == [0.0, 1.0] and run.counts[1, 0] == 7
    # New draw: a0 = 10 + 0.1 * 7 = 10.7, tau = ln 2 / 10.7 = 0.065; r2 = 0
    # picks the birth (A = 8). Next draw: tau = 20 / 10.8 ≈ 1.85, past t = 1.5.
    assert run.times[2] == pytest.approx(1.0 + math.log(2) / 10.7)
    assert run.counts[:, 0].tolist() == [0, 7, 8]
    assert rng.numbers == []                     # all six numbers used, in order


def test_pending_event_when_nothing_can_happen_draws_no_random_numbers():
    # A = 0 and only deaths: a0 = 0. The event at T = 5 is pending, so the
    # run goes straight to it (tau = infinity, no numbers drawn), sets A = 2,
    # and only then draws numbers for the two deaths.
    rng = ChosenNumbers(0.5, 0.5, 0.5, 0.5)
    run = simulate(compiled("J1: A -> ; k\nA = 0\nk = 1\nat time > 5: A = 2"), 100.0, rng)
    assert run.times[1] == 5.0 and run.counts[:, 0].tolist() == [0, 2, 1, 0]
    assert rng.numbers == []


def test_no_pending_event_and_nothing_can_happen_stops():
    run = simulate(compiled("J1: A -> ; k\nA = 0\nk = 1\nat time > 50: A = 2"), 20.0,
                   ChosenNumbers())
    assert run.times.tolist() == [0.0]


def test_negative_event_time_fires_at_zero():
    # Team decision (M13): "at time > -5" is already true at t = 0.
    run = single_run(compiled(V1 + "at time > -5: A = 9"), 1.0, 2)
    assert run.times[:2].tolist() == [0.0, 0.0] and run.counts[1, 0] == 9


def test_event_values_from_species_and_rate_constants():
    # k1 = A takes A = 4; k2 = k1 takes the OLD k1 = 0 (right-hand sides are
    # evaluated before any assignment). So after the event a0 = 4 and, with
    # r1 = 0.5, the next firing comes ln 2 / 4 later. Had k2 taken the new
    # k1 (= 4), a0 would be 4 + 4 * 4 = 20 and the firing much sooner.
    text = ("J1: -> A; k1\nJ2: A -> ; k2\nA = 4\nk1 = 0\nk2 = 0\n"
            "at time > 1: k1 = A, k2 = k1")
    late = 1 - math.exp(-20)                     # tau = 20 / 4 = 5: past t_end
    rng = ChosenNumbers(0.5, 0.0, late, 0.0)          # a0 = 0 until the event: no draws
    run = simulate(compiled(text), 3.0, rng)
    assert run.times[1] == 1.0
    assert run.times[2] == pytest.approx(1.0 + math.log(2) / 4)
    assert run.counts[2, 0] == 5                      # r2 = 0: a birth
    assert rng.numbers == []


def test_event_before_next_firing_but_after_t_end_does_not_fire():
    # a0 = 10 and r1 gives tau = 2, so the next firing would be at t = 2.
    # The event at T = 1.5 comes before it (T < t + tau) but after t_end = 1,
    # so it must not fire (spec section 3.1: T <= t_end), and the run stops.
    late = 1 - math.exp(-20)
    run = simulate(compiled(V1 + "at time > 1.5: A = 7"), 1.0, ChosenNumbers(late, 0.0))
    assert run.times.tolist() == [0.0]
