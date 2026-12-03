"""M6 tests: step plot and CSV (spec section 9, M6; sections 1, 4, 5).

The first two tests are the M6 acceptance test from the spec, with A = 3 and
"A -> ; 1". The rest cover the CSV format, seeds, and the Single run tab.
Run with:  pytest tests/test_m6_single_run.py -v
"""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stochsim.checker import check_model
from stochsim.csv_output import run_to_csv
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import single_run
from stochsim.model import compile_model
from stochsim.plots import step_plot
from stochsim.seeds import GENERATED_SEED_LIMIT, new_seed, read_seed

DECAY = "A -> ; k\nA = 3\nk = 1"   # the M6 model: A = 3 and A -> ; 1
T_END = 100.0


def run_of(text, seed, t_end=T_END):
    return single_run(compile_model(check_model(text)), t_end, seed)


# ---- M6 acceptance --------------------------------------------------------------

def test_plot_shows_three_flat_then_drop_steps():
    run = run_of(DECAY, seed=1)
    figure = step_plot(run, ["A"], T_END)
    [trace] = figure.data
    assert trace.line.shape == "hv"              # flat, then a vertical drop
    assert list(trace.y) == [3, 2, 1, 0, 0]      # three drops, then flat at 0
    t1, t2, t3 = run.times[1:]
    assert list(trace.x) == pytest.approx([0.0, t1, t2, t3, T_END])
    drops = np.diff(trace.y)
    assert list(drops) == [-1, -1, -1, 0]


def test_csv_has_header_time_a_and_four_rows():
    csv = run_to_csv(run_of(DECAY, seed=1))
    lines = csv.splitlines()
    assert lines[0] == "time,A"
    rows = lines[1:]
    assert len(rows) == 4
    assert [row.split(",")[1] for row in rows] == ["3", "2", "1", "0"]
    assert rows[0] == "0.0,3"


# ---- CSV format (spec section 1) ----------------------------------------------------

def test_example_csv_header_and_row_format():
    run = run_of(EXAMPLE_MODEL, seed=42)
    lines = run_to_csv(run).splitlines()
    assert lines[0] == "time,A,B,C,D,X"
    assert lines[1] == "0.0,100,50,0,0,10"
    assert len(lines) == len(run.times) + 1
    for line in lines[1:]:
        cells = line.split(",")
        assert len(cells) == 6
        float(cells[0])                                   # time is a number
        assert all(cell.isdigit() for cell in cells[1:])  # counts are whole


def test_csv_times_read_back_exactly():
    run = run_of(EXAMPLE_MODEL, seed=42)
    times = [float(line.split(",")[0]) for line in run_to_csv(run).splitlines()[1:]]
    assert times == run.times.tolist()                    # no rounding at all


def test_csv_ends_with_one_newline():
    csv = run_to_csv(run_of(DECAY, seed=1))
    assert csv.endswith("\n") and not csv.endswith("\n\n")


def test_same_seed_byte_identical_csv_different_seed_different_csv():
    # The single-run half of V3 (spec section 6).
    first = run_to_csv(run_of(EXAMPLE_MODEL, seed=42)).encode()
    again = run_to_csv(run_of(EXAMPLE_MODEL, seed=42)).encode()
    other = run_to_csv(run_of(EXAMPLE_MODEL, seed=43)).encode()
    assert first == again
    assert first != other


# ---- Plot -----------------------------------------------------------------------

def test_plot_shows_only_chosen_species():
    run = run_of(EXAMPLE_MODEL, seed=42)
    figure = step_plot(run, ["A", "X"], T_END)
    assert [trace.name for trace in figure.data] == ["A", "X"]
    assert all(trace.line.shape == "hv" for trace in figure.data)
    assert set(figure.data[1].y) == {10}                 # boundary X stays at 10


def test_plot_extension_only_when_run_ends_before_t_end():
    run = run_of(DECAY, seed=1)
    figure = step_plot(run, ["A"], run.times[-1])        # t_end at the last firing
    assert len(figure.data[0].x) == 4                    # nothing added


# ---- Seeds ------------------------------------------------------------------------

def test_read_seed():
    assert read_seed("") is None and read_seed("   ") is None
    assert read_seed("42") == 42 and read_seed(" 7 ") == 7
    assert read_seed("123456789012345678901234567890") == 123456789012345678901234567890
    for bad in ["-1", "4.2", "abc", "1e3", "+5"]:
        with pytest.raises(ValueError):
            read_seed(bad)


def test_new_seed_is_in_range_and_varies():
    seeds = {new_seed() for _ in range(20)}
    assert all(0 <= s < GENERATED_SEED_LIMIT for s in seeds)
    assert len(seeds) > 1


# ---- Single run tab ----------------------------------------------------------------

def app_with(model_text=None):
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    if model_text is not None:
        app.text_area[0].set_value(model_text).run()
    return app


def test_tab_runs_example_with_seed_and_offers_csv():
    app = app_with()
    app.text_input(key="single_seed").set_value("42").run()
    app.button(key="single_run").click().run()
    assert not app.exception
    result = app.session_state["single_result"]
    assert result["seed"] == 42
    assert result["csv"] == run_to_csv(run_of(EXAMPLE_MODEL, seed=42))
    assert any("Seed used: **42**" in s.value for s in app.success)
    assert app.multiselect[0].value == ["A", "B", "C", "D", "X"]


def test_tab_generates_and_shows_a_seed_when_blank():
    app = app_with()
    app.button(key="single_run").click().run()
    seed = app.session_state["single_result"]["seed"]
    assert 0 <= seed < GENERATED_SEED_LIMIT
    assert any(f"Seed used: **{seed}**" in s.value for s in app.success)


def test_tab_m6_model_csv():
    app = app_with(DECAY)
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    csv = app.session_state["single_result"]["csv"]
    assert csv.splitlines()[0] == "time,A" and len(csv.splitlines()) == 5


def test_tab_refuses_model_with_errors_and_lists_them():
    app = app_with("J1: A -> B; k")
    app.button(key="single_run").click().run()
    assert not app.exception
    assert app.session_state["single_result"] is None
    assert "The model has 3 errors" in app.error[0].value


def test_tab_refuses_bad_seed():
    app = app_with()
    app.text_input(key="single_seed").set_value("4.2").run()
    app.button(key="single_run").click().run()
    assert app.session_state["single_result"] is None
    assert "whole number" in app.error[0].value


def test_tab_warns_only_about_state_triggered_events():
    # From M13 fixed-time events are applied; state-triggered ones from M15.
    v1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"
    app = app_with(v1 + "at time > 20: A = 0")
    app.button(key="single_run").click().run()
    assert not any("not applied yet" in w.value for w in app.warning)
    app = app_with(v1 + "at A > 50: k1 = 0")
    app.button(key="single_run").click().run()
    assert any("1 state-triggered event" in w.value and "M15" in w.value for w in app.warning)


def test_tab_empty_model_says_nothing_to_simulate():
    app = app_with("# nothing here")
    app.button(key="single_run").click().run()
    assert not app.exception
    assert any("no reactions" in w.value for w in app.warning)


def test_tab_notes_when_model_changed_after_run():
    app = app_with()
    app.button(key="single_run").click().run()
    app.text_area[0].set_value(DECAY).run()
    assert any("has changed since this run" in i.value for i in app.info)
