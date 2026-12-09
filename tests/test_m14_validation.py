"""M14 tests: V4 and V5 from the Validation tab (spec section 9, M14; section 6).

The first two tests are the M14 acceptance test: V4 and V5 both PASS. They
take about half a minute together (V4: 2 × 1,000 runs; V5: 1,000 runs) and
are run once and shared. The other tests check that V4 and V5 can FAIL.
Run with:  pytest tests/test_m14_validation.py -v
"""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stochsim import validation as v
from stochsim.ensemble import run_ensemble
from stochsim.plots import v2_plot, v4_plot


@pytest.fixture(scope="module")
def v4():
    return v.run_v4()


@pytest.fixture(scope="module")
def v5():
    return v.run_v5()


# ---- M14 acceptance -------------------------------------------------------------------

def test_v4_passes(v4):
    assert v4.agreement.mean_ok and v4.agreement.sd_ok and v4.passed


def test_v5_passes(v5):
    assert v5.every_run_zero and v5.within >= 0.95 and v5.passed


# ---- V4 details -------------------------------------------------------------------------

def test_v4_model_has_49_null_events_and_they_fire(v4):
    events = v.check_model(v.V4_MODEL).events
    assert len(events) == 49
    assert [e.threshold for e in events] == list(range(1, 50))
    assert all(e.assignments[0].target == "k1" and e.assignments[0].symbol == "k1"
               for e in events)
    assert v4.event_rows == 49


def test_v4_uses_the_agreement_criterion_and_independent_seeds(v4):
    assert v.V4_SEED_WITH_EVENTS != v.V4_SEED_WITHOUT
    assert v4.agreement.z_mean.shape == (100, 1)          # t = 0.5 ... 50, species A


def test_v4_criterion_detects_an_event_that_disturbs_the_run():
    # If an "event" changed k1 by 20% at t = 10, the two ensembles differ and
    # the agreement criterion must fail. (300 runs each keeps this quick.)
    disturbed = v.compiled(v.V1_MODEL + "at time > 10: k1 = 12\n")
    plain = v.compiled(v.V1_MODEL)
    a = run_ensemble(disturbed, 300, 50.0, 0.5, seed=1)
    b = run_ensemble(plain, 300, 50.0, 0.5, seed=2)
    result = v.agreement(plain.species, a.grid, a.mean, a.sd, 300, b.mean, b.sd, 300)
    assert not result.mean_ok and not result.passed


# ---- V5 details -------------------------------------------------------------------------

def test_v5_ode():
    assert v.v5_ode(np.array([0.0, 10.0, 19.5, 20.0, 30.0])) == pytest.approx(
        [0.0, 100 * (1 - np.exp(-1)), 100 * (1 - np.exp(-1.95)), 0.0, 100 * (1 - np.exp(-1))])


def test_v5_every_run_is_zero_at_20_and_points_skipped_are_t0_and_t20(v5):
    assert v5.runs_zero_at_20 == v5.n_runs == 1000
    assert v5.mean[40] == 0 and v5.sd[40] == 0             # grid index 40 is t = 20
    skipped = v5.grid[np.isnan(v5.z)]
    assert skipped.tolist() == [0.0, 20.0]


def test_v5_fails_for_a_simulator_that_ignores_the_event():
    # The V1 model without the event: the mean keeps rising past t = 20,
    # far from the ODE (which drops to 0 at t = 20).
    model = v.compiled(v.V1_MODEL)
    r = run_ensemble(model, 300, 60.0, 0.5, seed=3)
    result = v.judge_v5(r.grid, r.mean[:, 0], r.sd[:, 0], 300, runs_zero_at_20=0)
    assert result.within < 0.95 and not result.passed


def test_v5_fails_if_a_single_run_misses_a_zero_at_20(v5):
    result = v.judge_v5(v5.grid, v5.mean, v5.sd, v5.n_runs, runs_zero_at_20=999)
    assert result.within >= 0.95 and not result.every_run_zero and not result.passed


def test_v5_zero_denominator_with_different_values_is_a_failure():
    grid = np.array([0.0, 1.0])
    result = v.judge_v5(grid, np.array([0.0, 5.0]), np.array([0.0, 0.0]), 10, 10)
    assert np.isinf(result.z[1])                           # SE 0, mean differs from ODE
    assert result.within == 0.0 and not result.passed


# ---- The Validation tab -----------------------------------------------------------------

def test_tab_v4_and_v5_buttons_work(monkeypatch):
    # Few runs keep this quick; only the display is tested here.
    monkeypatch.setattr(v, "V4_RUNS", 30)
    monkeypatch.setattr(v, "V5_RUNS", 30)
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not app.button(key="val_v4").disabled and not app.button(key="val_v5").disabled
    app.button(key="val_v4").click().run()
    app.button(key="val_v5").click().run()
    assert not app.exception
    banners = [b.value for b in app.success] + [b.value for b in app.error]
    assert any("means within $|z| < 2$" in b for b in banners)        # V4 (LaTeX)
    assert any("have $A = 0$ at $t = 20$" in b for b in banners)      # V5 (LaTeX)
    assert any(v.V5_MODEL.strip() == c.value for c in app.code)       # V5's model shown



def test_v4_legend_lists_means_then_sd_bands(v4):
    # Team request: V4's legend says "mean" and also lists the ± 1 SD bands.
    shown = sorted((t for t in v4_plot(v4).data if t.showlegend is not False),
                   key=lambda t: t.legendrank)
    assert [t.name for t in shown] == [
        "A (with 49 events): mean", "A (without events): mean",
        "A (with 49 events): ± 1 SD", "A (without events): ± 1 SD"]


def test_v2_legend_is_short():
    # Only V4 was asked for a full legend; V2 (same plot function) keeps its
    # short one ("ours" became "simulator", team request after M16).
    from types import SimpleNamespace
    import numpy as np
    g = np.array([0.0, 1.0]); m = np.ones((2, 1)); s = np.zeros((2, 1))
    fake = SimpleNamespace(grid=g, species=["A"], ours_mean=m, ours_sd=s, ref_mean=m, ref_sd=s)
    shown = [t.name for t in v2_plot(fake).data if t.showlegend is not False]
    assert shown == ["A (simulator)", "A (Tellurium)"]
