"""Firing cap (team decision, M6): a run stops after MAX_FIRINGS firings.

The tests use a small cap so they run quickly; the real cap is 1,000,000.
Run with:  pytest tests/test_firing_cap.py -v
"""

import numpy as np
from streamlit.testing.v1 import AppTest

from stochsim import gillespie
from stochsim.checker import check_model
from stochsim.csv_output import run_to_csv
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import MAX_FIRINGS, single_run
from stochsim.model import compile_model
from stochsim.plots import step_plot

GROWTH = "J1: A -> 2 A; k\nA = 1\nk = 1"   # grows without limit


def compiled(text):
    return compile_model(check_model(text))


def test_cap_is_one_million_and_far_above_what_the_spec_needs():
    assert MAX_FIRINGS == 1_000_000
    v1 = compiled("J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1")
    assert len(single_run(v1, 200.0, 1).times) - 1 < MAX_FIRINGS / 100


def test_run_stops_at_cap_and_keeps_what_was_simulated():
    run = single_run(compiled(GROWTH), 100.0, 1, max_firings=50)
    assert run.stopped_at_cap
    assert len(run.times) == 51                    # initial state + 50 firings
    assert run.times[-1] < 100.0
    assert run.counts[:, 0].tolist() == list(range(1, 52))   # A = 1, 2, ..., 51


def test_capped_run_is_the_start_of_the_uncapped_run():
    model = compiled(EXAMPLE_MODEL)
    full = single_run(model, 100.0, 42)
    capped = single_run(model, 100.0, 42, max_firings=100)
    assert capped.stopped_at_cap and not full.stopped_at_cap
    assert np.array_equal(capped.times, full.times[:101])
    assert np.array_equal(capped.counts, full.counts[:101])


def test_run_that_ends_on_its_own_at_exactly_the_cap_is_not_flagged():
    # A = 3 decays in exactly 3 firings; after that nothing can happen.
    run = single_run(compiled("A -> ; k\nA = 3\nk = 1"), 100.0, 1, max_firings=3)
    assert not run.stopped_at_cap and len(run.times) == 4


def test_run_that_reaches_t_end_is_not_flagged():
    run = single_run(compiled(EXAMPLE_MODEL), 1.0, 42, max_firings=10_000)
    assert not run.stopped_at_cap


def test_capped_plot_is_not_extended_and_marks_the_stop():
    run = single_run(compiled(GROWTH), 100.0, 1, max_firings=20)
    figure = step_plot(run, ["A"], 100.0)
    assert list(figure.data[0].x) == run.times.tolist()      # no point at t_end
    assert len(figure.layout.shapes) == 1                    # dashed stop line
    assert figure.layout.shapes[0].x0 == run.times[-1]


def test_capped_csv_has_the_recorded_rows_only():
    run = single_run(compiled(GROWTH), 100.0, 1, max_firings=20)
    assert len(run_to_csv(run).splitlines()) == 1 + 21


def test_single_run_tab_warns_when_run_stops_early(monkeypatch):
    monkeypatch.setattr(gillespie, "MAX_FIRINGS", 20)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.text_area[0].set_value(GROWTH).run()
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    assert not app.exception
    assert app.session_state["single_result"]["run"].stopped_at_cap
    assert any("The run stopped early" in w.value and "20 firings per run" in w.value
               for w in app.warning)
    # No green "Run finished" box (other tabs may show unrelated green boxes).
    assert not any("Run finished" in s.value for s in app.success)
