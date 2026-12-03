"""M15 tests: state-triggered events (spec section 9, M15; section 3.1).

The first two tests are the M15 acceptance test. The others check each rule
of section 3.1 for state-triggered events.
Run with:  pytest tests/test_m15_state_events.py -v
"""

import math

import libsbml
import numpy as np

from stochsim.checker import check_model
from stochsim.export_sbml import check_sbml, to_sbml
from stochsim.gillespie import simulate, single_run
from stochsim.model import compile_model

M15 = "J1: -> A; k1\nA = 0\nk1 = 10\nat A > 150: k1 = 0"
V1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"


def compiled(text):
    checked = check_model(text)
    assert checked.ok, [p.message for p in checked.errors]
    return compile_model(checked)


class ChosenNumbers:
    def __init__(self, *numbers):
        self.numbers = list(numbers)

    def random(self):
        return self.numbers.pop(0)


# ---- M15 acceptance -------------------------------------------------------------------

def test_every_run_ends_with_exactly_151():
    model = compiled(M15)
    for child in np.random.SeedSequence(15).spawn(200):
        run = simulate(model, 100.0, np.random.default_rng(child))
        assert run.counts[-1, 0] == 151
        # The 151st birth and the event row share a time; nothing happens after.
        assert run.times[-1] == run.times[-2] and run.counts[-2, 0] == 151
        assert len(run.times) == 1 + 151 + 1          # initial + 151 births + event row


def test_sbml_export_of_the_m15_model_validates():
    sbml = to_sbml(check_model(M15))
    assert check_sbml(sbml).errors == []
    model = libsbml.readSBMLFromString(sbml).getModel()
    assert libsbml.formulaToL3String(model.getEvent(0).getTrigger().getMath()) == "A > 150"
    assert model.getParameter("k1").getConstant() is False      # set by the event


# ---- Rules of spec section 3.1 ----------------------------------------------------------

def test_condition_true_at_t0_fires_at_t0():
    run = single_run(compiled("J1: A -> ; k\nA = 200\nk = 1\nat A > 150: A = 0"), 10.0, 1)
    assert run.times[:2].tolist() == [0.0, 0.0] and run.counts[:2, 0].tolist() == [200, 0]


def test_a_group_that_makes_another_condition_true_gives_a_second_row():
    text = ("J1: -> A; k1\nJ2: B -> ; kb\nJ3: C -> ; kc\nA = 0\nB = 0\nC = 0\n"
            "k1 = 10\nkb = 0\nkc = 0\nat A > 2: B = 10\nat B > 5: C = 1")
    run = single_run(compiled(text), 5.0, 2)
    third = int(np.argmax(run.counts[:, 0] == 3))         # the firing that makes A = 3
    rows = run.counts[third:third + 3]
    assert run.times[third] == run.times[third + 1] == run.times[third + 2]
    assert rows.tolist() == [[3, 0, 0], [3, 10, 0], [3, 10, 1]]   # firing, group 1, group 2


def test_events_true_together_form_one_group_and_use_old_values():
    text = ("J1: -> A; k1\nJ2: B -> ; kb\nA = 0\nB = 0\nk1 = 10\nkb = 0\n"
            "at A > 2: B = A\nat A > 2: A = 0")
    run = single_run(compiled(text), 1.0, 3)
    third = int(np.argmax(run.counts[:, 0] == 3))
    assert run.times[third + 1] == run.times[third]            # one event row
    assert run.counts[third + 1].tolist() == [0, 3]            # B took the OLD A = 3
    assert third + 2 == len(run.times) or run.times[third + 2] > run.times[third]


def test_each_event_fires_once_even_if_its_condition_flips():
    # A hovers around 100, so "A > 100" turns true and false many times. The
    # event sets C = 7, and C decays; if the event fired again, C would jump up again.
    text = V1 + "J3: C -> ; kc\nC = 0\nkc = 1\nat A > 100: C = 7"
    run = single_run(compiled(text), 200.0, 4)
    a = run.counts[:, run.species.index("A")]
    c = run.counts[:, run.species.index("C")]
    flips = int(np.sum((a[1:] > 100) & (a[:-1] <= 100)))
    assert flips > 5                                           # the condition did flip
    assert int(np.sum(np.diff(c) > 0)) == 1                    # but C jumped up once


def test_state_events_are_checked_after_a_fixed_time_group():
    run = single_run(compiled(V1 + "at time > 5: A = 200\nat A > 150: k1 = 0"), 20.0, 5)
    rows = np.flatnonzero(run.times == 5.0)
    assert len(rows) == 2                                      # fixed group, then state group
    assert run.counts[rows, 0].tolist() == [200, 200]
    after = run.counts[rows[1]:, 0]
    assert np.all(np.diff(after) <= 0)                         # k1 = 0: no more births


def test_checks_draw_no_random_numbers():
    # Two births use r1, r2 twice; the event then sets k1 = 0 with no draw,
    # a0 = 0, and the run stops: exactly 4 numbers used.
    rng = ChosenNumbers(0.5, 0.5, 0.5, 0.5)
    run = simulate(compiled("J1: -> A; k1\nA = 0\nk1 = 1\nat A > 1: k1 = 0"), 100.0, rng)
    assert run.counts[:, 0].tolist() == [0, 1, 2, 2]
    assert run.times[2] == run.times[3] == math.log(2) * 2
    assert rng.numbers == []


def test_same_seed_reproduces_a_run_with_state_events():
    model = compiled(V1 + "at A > 80: k2 = 0.2")
    assert np.array_equal(single_run(model, 60.0, 9).counts, single_run(model, 60.0, 9).counts)
