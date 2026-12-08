"""M9 tests: Ensemble tab (spec section 9, M9; sections 1 and 5).

The spec's M9 test has three parts: the band plot and overlay toggle work,
the CSV header matches section 1, and N = 10,000 on the V1 model finishes
with a progress bar (record the time). The first two are tested here; the
timed run is a hand check (docs/acceptance/M9.md).
Run with:  pytest tests/test_m9_ensemble_tab.py -v
"""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stochsim import gillespie
from stochsim.checker import check_model
from stochsim.csv_output import ensemble_to_csv
from stochsim.ensemble import GRID_POINT_LIMIT, run_ensemble
from stochsim.examples import EXAMPLE_MODEL
from stochsim.model import compile_model
from stochsim.plots import OVERLAY_POINT_BUDGET, ensemble_plot, overlays_thinned

V1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1"


def ensemble(text=EXAMPLE_MODEL, n=20, t_end=20.0, dt=0.5, seed=1):
    return run_ensemble(compile_model(check_model(text)), n, t_end, dt, seed)


# ---- Band plot and overlays (M9 acceptance, part 1) ----------------------------------

def test_band_plot_has_mean_line_and_shaded_sd_band():
    result = ensemble()
    figure = ensemble_plot(result, ["A"])
    upper, lower, mean = figure.data
    a = result.species.index("A")
    assert np.allclose(mean.y, result.mean[:, a])
    assert np.allclose(upper.y, result.mean[:, a] + result.sd[:, a])
    assert np.allclose(lower.y, result.mean[:, a] - result.sd[:, a])
    assert lower.fill == "tonexty"                  # shades down from the upper edge
    assert mean.name == "A" and upper.showlegend is False


def test_overlays_appear_only_when_asked_and_are_the_kept_runs():
    result = ensemble()
    assert len(ensemble_plot(result, ["A"], overlay_runs=0).data) == 3
    figure = ensemble_plot(result, ["A"], overlay_runs=5)
    assert len(figure.data) == 5 + 3
    a = result.species.index("A")
    for k in range(5):
        assert list(figure.data[k].y) == result.overlays[k, :, a].tolist()
        assert figure.data[k].line.shape == "hv"


def test_overlays_cannot_exceed_kept_runs():
    result = ensemble(n=7)
    assert len(ensemble_plot(result, ["A"], overlay_runs=100).data) == 7 + 3


def test_each_species_gets_its_own_colour_and_legend_entry():
    figure = ensemble_plot(ensemble(), ["A", "B", "X"])
    means = [t for t in figure.data if t.showlegend is not False]
    assert [t.name for t in means] == ["A", "B", "X"]
    assert len({t.line.color for t in means}) == 3


# ---- CSV header (M9 acceptance, part 2) -----------------------------------------------

def test_csv_header_matches_spec_section_1():
    header = ensemble_to_csv(ensemble()).splitlines()[0]
    assert header == "time,A_mean,A_sd,B_mean,B_sd,C_mean,C_sd,D_mean,D_sd,X_mean,X_sd"


# ---- Grid limit (team decision, M9) ---------------------------------------------------

def test_grid_limit():
    assert GRID_POINT_LIMIT == 10_001
    assert len(ensemble(n=2, t_end=100.0, dt=0.01).grid) == 10_001      # exactly at the limit
    with pytest.raises(ValueError, match="too small"):
        ensemble(n=2, t_end=100.0, dt=0.001)


# ---- The Ensemble tab -------------------------------------------------------------------

def tab_app(model_text=None):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    if model_text is not None:
        app.text_area[0].set_value(model_text).run()
    return app


def run_in_tab(app, n=20, dt=0.5, t_end=20.0, seed="42"):
    app.number_input(key="ens_n").set_value(n).run()
    app.number_input(key="ens_dt").set_value(dt).run()
    app.number_input(key="ens_t_end").set_value(t_end).run()
    app.text_input(key="ens_seed").set_value(seed).run()
    app.button(key="ens_run").click().run()
    return app


def test_tab_runs_and_offers_the_same_csv_as_the_engine():
    app = run_in_tab(tab_app())
    assert not app.exception
    saved = app.session_state["ens_result"]
    assert saved["result"].n_runs == 20 and saved["result"].seed == 42
    expected = ensemble_to_csv(run_ensemble(
        compile_model(check_model(EXAMPLE_MODEL)), 20, 20.0, 0.5, 42))
    assert saved["csv"] == expected
    assert any("Finished 20 runs" in s.value and "Seed used: **42**" in s.value
               for s in app.success)


def test_tab_overlay_toggle_shows_slider():
    app = run_in_tab(tab_app())
    number = app.session_state["ens_result"]["number"]
    assert len(app.slider) == 0                     # toggle starts off
    app.toggle(key=f"ens_overlay_{number}").set_value(True).run()
    assert not app.exception
    slider = app.slider(key=f"ens_overlay_n_{number}")
    assert slider.value == 10 and slider.max == 20


def test_tab_generates_seed_when_blank():
    app = run_in_tab(tab_app(), seed="")
    seed = app.session_state["ens_result"]["result"].seed
    assert any(f"Seed used: **{seed}**" in s.value for s in app.success)


def test_tab_refuses_too_small_dt():
    app = run_in_tab(tab_app(), dt=0.001, t_end=100.0)
    assert app.session_state["ens_result"] is None
    assert "too small" in app.error[0].value


def test_tab_refuses_model_with_errors():
    app = run_in_tab(tab_app("J1: A -> B; k"))
    assert app.session_state["ens_result"] is None
    assert "The model has 3 errors" in app.error[0].value


def test_tab_stops_ensemble_at_firing_cap(monkeypatch):
    monkeypatch.setattr(gillespie, "MAX_FIRINGS", 30)
    app = run_in_tab(tab_app("J1: A -> 2 A; k\nA = 1\nk = 1"), t_end=100.0)
    assert not app.exception
    assert app.session_state["ens_result"] is None
    assert "stopped at the firing limit" in app.error[0].value


def test_tab_shows_no_events_warning_from_m15():
    app = run_in_tab(tab_app(V1 + "\nat A > 50: k1 = 0"), t_end=10.0)
    assert not app.exception
    assert not any("not applied" in w.value for w in app.warning)


def test_overlays_over_budget_are_thinned_but_means_and_bands_are_not():
    result = ensemble(n=100, t_end=100.0, dt=0.01)               # 10,001 points
    species = result.species                                     # all 5
    assert overlays_thinned(result, 5, 100)
    figure = ensemble_plot(result, species, overlay_runs=100)
    overlay_points = sum(len(t.x) for t in figure.data if t.hoverinfo == "skip"
                         and t.fill is None and t.line.width == 0.8)
    assert overlay_points <= OVERLAY_POINT_BUDGET
    a = 0                                                        # species A, run k
    for k in (0, 50, 99):
        trace = figure.data[k]
        run = result.overlays[k, :, a]
        assert min(trace.y) == run.min() and max(trace.y) == run.max()   # peaks kept
    means = [t for t in figure.data if t.showlegend is not False]
    assert all(len(t.x) == 10_001 for t in means)



def test_ensemble_plot_has_vertical_gridlines_five_per_label():
    # Team request: labels at nice steps (about 5 across the axis), and each
    # step between labels split into 5 by thinner gridlines.
    xaxis = ensemble_plot(ensemble(t_end=20.0), ["A"]).layout.xaxis
    assert xaxis.showgrid is True and xaxis.tick0 == 0 and xaxis.dtick == 5
    assert xaxis.minor.showgrid is True and xaxis.minor.dtick == 1 and xaxis.minor.tick0 == 0


def test_long_end_time_keeps_five_gridlines_per_label():
    # End time 10,000: labels every 2,000, gridlines every 400 (not every 5).
    xaxis = ensemble_plot(ensemble(n=2, t_end=10_000.0, dt=10.0), ["A"]).layout.xaxis
    assert xaxis.dtick == 2000 and xaxis.minor.dtick == 400


def test_nice_steps():
    from stochsim.plots import nice_step
    assert [nice_step(t) for t in (100, 1000, 30, 50, 20, 7, 0.5, 250)] == \
        [20, 200, 10, 10, 5, 2, 0.1, 50]


def test_single_run_plot_has_the_same_gridlines():
    from stochsim.checker import check_model
    from stochsim.gillespie import single_run
    from stochsim.model import compile_model
    from stochsim.plots import step_plot
    run = single_run(compile_model(check_model("A -> ; k\nA = 3\nk = 1")), 1000.0, 1)
    xaxis = step_plot(run, ["A"], 1000.0).layout.xaxis
    assert xaxis.showgrid is True and xaxis.dtick == 200
    assert xaxis.minor.showgrid is True and xaxis.minor.dtick == 40
