"""M10 tests: validation tests V1 and V3 (spec section 9, M10; section 6).

The first two tests are the M10 acceptance test: V1 and V3 both PASS.
V1 takes about 45 seconds; it is run once and shared.
Run with:  pytest tests/test_m10_validation.py -v
"""

import math

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stochsim import validation as v
from stochsim.csv_output import run_to_csv
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import single_run
from stochsim.plots import v1_histogram, v3_ensemble_plot, v3_plot


@pytest.fixture(scope="module")
def v1():
    return v.run_v1()


@pytest.fixture(scope="module")
def v3():
    return v.run_v3()


# ---- M10 acceptance -----------------------------------------------------------------

def test_v1_passes(v1):
    assert v1.mean_ok and v1.ratio_ok and v1.passed
    assert len(v1.final_a) == 1000 and v1.seed == v.V1_SEED


def test_v3_passes(v3):
    assert v3.single_same and v3.single_different
    assert v3.ensemble_same and v3.ensemble_different and v3.passed


# ---- V1 details ------------------------------------------------------------------------

def test_v1_limits_are_those_of_spec_section_6():
    assert v.V1_RATIO_LIMIT == pytest.approx(3 * math.sqrt(2 / 999))
    assert round(v.V1_RATIO_LIMIT, 2) == 0.13
    assert v.V1_MEAN_LIMIT == 0.95
    assert v.V1_RUNS == 1000 and v.V1_T_END == 200.0


def test_v1_statistics_are_computed_correctly(v1):
    assert v1.mean == pytest.approx(np.mean(v1.final_a))
    assert v1.variance == pytest.approx(np.var(v1.final_a, ddof=1))
    assert v1.ratio == pytest.approx(v1.variance / v1.mean)
    assert np.all(v1.final_a == np.round(v1.final_a)) and v1.final_a.min() >= 0


def test_v1_judges_true_poisson_data_as_pass():
    data = np.random.default_rng(5).poisson(100, size=1000)
    assert v.judge_v1(data, seed=0).passed


def test_v1_fails_when_spread_is_too_wide():
    # Mean 100 but variance about 200 (twice Poisson): variance/mean ≈ 2.
    data = np.random.default_rng(5).normal(100, math.sqrt(200), size=1000).round()
    result = v.judge_v1(data, seed=0)
    assert result.mean_ok and not result.ratio_ok and not result.passed


def test_v1_fails_when_mean_is_shifted():
    # Poisson with mean 102: variance/mean ≈ 1, but the mean is off by about 6 SE.
    data = np.random.default_rng(5).poisson(102, size=1000)
    result = v.judge_v1(data, seed=0)
    assert result.ratio_ok and not result.mean_ok and not result.passed


def test_poisson_pmf():
    k = np.arange(0, 301)
    p = v.poisson_pmf(k, 100.0)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert p[100] == pytest.approx(math.exp(-100) * 100**100 / math.factorial(100))
    assert (k * p).sum() == pytest.approx(100.0)


def test_v1_histogram_counts_every_run_and_overlays_poisson(v1):
    bars, curve = v1_histogram(v1).data
    assert sum(bars.y) == 1000
    assert curve.name.startswith("Poisson(100)")
    assert sum(curve.y) == pytest.approx(1000, rel=0.001)   # covers almost all of Poisson(100)


# ---- V3 details ------------------------------------------------------------------------

def test_v3_seeds_and_fingerprints(v3):
    assert [c.seed for c in v3.single] == [42, 42, 43]
    assert v3.single[0].sha256 == v3.single[1].sha256 != v3.single[2].sha256
    assert v3.ensemble[0].sha256 == v3.ensemble[1].sha256 != v3.ensemble[2].sha256


def test_v3_single_run_is_the_one_a_user_gets(v3):
    # The seed-42 single run is exactly what the Single run tab produces.
    from stochsim.validation import compiled
    user_csv = run_to_csv(single_run(compiled(EXAMPLE_MODEL), v.V3_T_END, 42))
    assert v3.single[0].size == len(user_csv.encode())


def test_v3_figure_two_seed_42_lines_coincide(v3):
    first, second, other = v3_plot(v3).data
    assert list(first.x) == list(second.x) and list(first.y) == list(second.y)
    assert list(first.y) != list(other.y)


# ---- The Validation tab ---------------------------------------------------------------

def test_tab_v3_button_shows_pass():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.button(key="val_v3").click().run()
    assert not app.exception
    assert any(s.value.startswith("**PASS**") for s in app.success)


def test_tab_v1_button_shows_result(monkeypatch):
    # 50 runs instead of 1,000 keeps this quick; only the display is tested here.
    monkeypatch.setattr(v, "V1_RUNS", 50)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.button(key="val_v1").click().run()
    assert not app.exception
    result, seconds = app.session_state["val_v1_result"]
    assert len(result.final_a) == 50
    banners = [e.value for e in app.success] + [e.value for e in app.error]
    assert any(r"\text{variance}/\text{mean}" in b for b in banners)   # LaTeX


def test_tab_shows_each_tests_own_model_and_says_model_tab_is_not_used():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert any("do not use the model in the Simulate tab" in i.value for i in app.info)
    shown = [c.value for c in app.code]
    assert v.V1_MODEL.strip() in shown
    assert EXAMPLE_MODEL.strip() in shown



def test_v3_ensemble_figure_two_seed_42_means_coincide(v3):
    # Team request: V3 shows the ensembles as well as the single runs, each
    # ensemble with its ± 1 SD band.
    traces = {t.name: t for t in v3_ensemble_plot(v3).data if t.name}
    first, second, other = (traces[f"{n}: mean"] for n in
                            ("Seed 42 (first run)", "Seed 42 (second run)", "Seed 43"))
    assert list(first.y) == list(second.y) and list(first.x) == list(second.x)
    assert list(first.y) != list(other.y)
    assert len(first.x) == int(v.V3_ENSEMBLE_T_END / v.V3_ENSEMBLE_DT) + 1
    a = v3.ensembles[0].species.index("A")
    assert list(first.y) == v3.ensembles[0].mean[:, a].tolist()


def test_v3_ensemble_figure_has_a_band_for_each_ensemble(v3):
    figure = v3_ensemble_plot(v3)
    bands = [t for t in figure.data if t.name and t.name.endswith("± 1 SD")]
    assert [t.name for t in bands] == ["Seed 42 (first run): ± 1 SD",
                                       "Seed 42 (second run): ± 1 SD", "Seed 43: ± 1 SD"]
    assert all(t.fill == "tonexty" for t in bands)
    assert bands[1].fillpattern.shape == "x"                  # cross-hatched
    assert bands[2].fillcolor == "rgba(0,160,120,0.15)"        # green, like its line
    # The two seed-42 bands are identical (same edges).
    lower = [t.y for t in bands]
    assert list(lower[0]) == list(lower[1]) != list(lower[2])


def test_tab_v3_shows_both_figures():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.button(key="val_v3").click().run()
    assert not app.exception
    shown = [m.value for m in app.markdown]
    assert "**Single runs**" in shown and any(s.startswith("**Ensembles**") for s in shown)



def test_v3_ensemble_legend_lists_means_then_bands(v3):
    named = sorted((t for t in v3_ensemble_plot(v3).data if t.name), key=lambda t: t.legendrank)
    assert [t.name.split(": ")[1] for t in named] == ["mean"] * 3 + ["± 1 SD"] * 3


# ---- Layout (team request, after M16): model and figures side by side ----------------

def test_v3_model_left_figures_right_banner_above_tables_below():
    from pathlib import Path
    from ui.validation_tab import MODEL_AND_FIGURES
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    app.button(key="val_v3").click().run()
    assert not app.exception
    share = MODEL_AND_FIGURES[0] / sum(MODEL_AND_FIGURES)
    pairs = [c for c in app.columns
             if abs(c.weight - share) < 1e-6 or abs(c.weight - (1 - share)) < 1e-6]
    # one [model | figures] row per test, V1 to V5: the last ten such columns
    # (the Simulate tab, drawn first, has rows of the same proportions)
    pairs = pairs[-10:]
    assert all(any("Model used by" in m.value for m in left.markdown)
               for left in pairs[0::2])
    v3_left, v3_right = pairs[4], pairs[5]
    assert any("J1: A + B -> C; k1" in c.value for c in v3_left.code)
    assert len(v3_right.get("plotly_chart")) == 2              # single runs, ensembles
    assert not v3_left.get("plotly_chart") and not v3_right.code
    # the PASS banner and the tables are outside the two columns
    assert not v3_left.success and not v3_right.success
    assert any(s.value.startswith("**PASS**") and "seed 42" in s.value for s in app.success)
    assert not v3_left.dataframe and not v3_right.dataframe
    # before a run, the figure column says where the figures will appear
    assert any(c.value == "Press **Run V1**: its figures appear here, next to the model."
               for c in pairs[1].caption)
    # the model headings have no description in brackets (team request)
    assert [m.value for left in pairs[0::2] for m in left.markdown
            if "Model used by" in m.value] == [
        f"**Model used by V{n}**:" for n in range(1, 6)]


def test_v2_run_button_first_and_reference_extras_below_the_figures():
    # Team request: Run V2 comes first; the reference download and the script
    # are below the model and figures.
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / "ui" / "validation_tab.py").read_text()
    v2 = source[source.index("# ---- V2"):source.index("# ---- V3")]
    assert v2.index('key="val_v2"') < v2.index('_layout("V2"') < v2.index("_reference_downloads(locked)")
    assert "are below for checking" in v2
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    app.button(key="val_v2").click().run()
    assert not app.exception
    # Page order: V2's PASS banner (above its model and figures) comes before
    # the reference download.
    flat = []

    def walk(node):
        flat.append(node)
        for child in getattr(node, "children", {}).values():
            walk(child)
    walk(app.main)
    banner_at = next(i for i, n in enumerate(flat) if type(n).__name__ == "Success"
                     and "built-in Tellurium reference" in n.value)
    download_at = next(i for i, n in enumerate(flat)
                       if getattr(n, "key", None) == "val_v2_reference")
    assert banner_at < download_at


def test_v5_ode_solution_is_a_displayed_piecewise_equation():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    [ode] = [l.value for l in app.latex if "cases" in l.value]
    assert r"100\left(1 - e^{-0.1t}\right) & t < 20" in ode
    assert r"100\left(1 - e^{-0.1(t - 20)}\right) & t \ge 20" in ode
    # Inequalities and equations in the descriptions are LaTeX too.
    text = " ".join(m.value for m in app.markdown)
    assert "$|z| < 2$" in text and r"$\Delta t = 0.5$" in text and "$A = 0$ at $t = 20$" in text
    assert "|z| < 2 " not in text.replace("$|z| < 2$", "")


def test_v1_pass_condition_has_an_explanation_and_matches_its_limits():
    # Team request: a ? beside V1's pass condition explains it, and the
    # condition shows how its limits are made. Those numbers must give the
    # limits V1 actually uses.
    import math
    from ui.validation_tab import V1_PASS_HELP
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    [line] = [m for m in app.markdown if m.value.startswith("**Pass:**")
              and r"3\sqrt{2/999} \approx 0.134" in m.value]
    assert line.help == V1_PASS_HELP
    assert r"3 \cdot 10/\sqrt{1000} \approx 0.95" in line.value
    assert "Eq." not in line.value and "Eq." not in V1_PASS_HELP
    assert r"$\sqrt{2/999}$" in V1_PASS_HELP and r"$10/\sqrt{1000}$" in V1_PASS_HELP
    assert math.isclose(v.V1_RATIO_LIMIT, 3 * math.sqrt(2 / 999))
    assert round(3 * 10 / math.sqrt(1000), 2) == v.V1_MEAN_LIMIT
    assert any("mean $k_1/k_2 = 100$" in m.value for m in app.markdown)
