"""M11 tests: Antimony export and V2 (spec section 9, M11; sections 6, 6.1).

Tests that need Tellurium are skipped on a computer without it (it is a
validation-only library, not in requirements.txt). With Tellurium installed
(pip install tellurium) they all run.
Run with:  pytest tests/test_m11_export_v2.py -v
"""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stochsim import validation as v
from stochsim.checker import check_model
from stochsim.csv_output import ensemble_to_csv
from stochsim.ensemble import run_ensemble
from stochsim.examples import EXAMPLE_MODEL
from stochsim.export_antimony import to_antimony
from stochsim.model import compile_model

needs_tellurium = pytest.mark.skipif(not v.tellurium_available(),
                                     reason="Tellurium is not installed")


def export(text):
    return to_antimony(check_model(text))


# ---- M11 acceptance --------------------------------------------------------------------

def test_export_contains_j3_line():
    assert "J3: 2 A -> D; k3*A*(A-1)/2" in export(EXAMPLE_MODEL)


@needs_tellurium
def test_export_loads_with_te_loada():
    import tellurium as te
    r = te.loada(export(EXAMPLE_MODEL))
    assert list(r.getFloatingSpeciesIds()) == ["A", "B", "C", "D"]
    assert list(r.getBoundarySpeciesIds()) == ["X"]


@needs_tellurium
def test_tellurium_gridded_gillespie_returns_step_values():
    # One molecule, A -> ; 0.1. With step values each run reads 1 until its
    # single firing and 0 after it, and the fraction still at 1 at time t is
    # exp(-0.1 t); the firing interval counts follow the exponential law.
    import tellurium as te
    from scipy import stats
    r = te.loada("A -> ; k*A; A = 1; k = 0.1")
    r.setIntegrator("gillespie")
    r.getIntegrator().setValue("seed", 7)
    runs = []
    for _ in range(2000):
        r.reset()
        runs.append(np.array(r.gillespie(0, 50, 101))[:, 1])
    runs = np.array(runs)
    t = np.linspace(0, 50, 101)
    assert set(np.unique(runs)) <= {0.0, 1.0}                 # no interpolation
    assert np.all(np.diff(runs, axis=1) <= 0)                 # one drop, never back
    interval = np.where(runs[:, -1] == 1, 100, np.argmax(runs == 0, axis=1) - 1)
    p = np.append(np.exp(-0.1 * t[:-1]) - np.exp(-0.1 * t[1:]), np.exp(-5.0))
    assert stats.chisquare(np.bincount(interval, minlength=101), 2000 * p).pvalue > 0.001


def test_v2_passes_against_the_built_in_reference():
    # Team request: the Tellurium reference is built into the app, so V2
    # runs without Tellurium installed.
    result = v.run_v2()
    assert result.source == "built-in Tellurium reference" and result.passed


@needs_tellurium
def test_built_in_reference_is_what_tellurium_gives():
    # Remake the reference with Tellurium on the spot: with the version that
    # made the built-in file, the values are the same.
    import tellurium as te
    if te.__version__ not in v.BUILTIN_REFERENCE_MADE_WITH:
        pytest.skip(f"Tellurium {te.__version__} here; the built-in reference was "
                    f"made with {v.BUILTIN_REFERENCE_MADE_WITH}")
    checked = check_model(v.V2_MODEL)
    grid, mean, sd = v.tellurium_reference(to_antimony(checked), checked.species)
    b_grid, b_mean, b_sd = v.builtin_reference()
    assert np.allclose(grid, b_grid) and np.allclose(mean, b_mean, rtol=1e-12)
    assert np.allclose(sd, b_sd, rtol=1e-12)


@needs_tellurium
def test_v2_also_passes_against_tellurium_run_here():
    checked = check_model(v.V2_MODEL)
    reference = v.tellurium_reference(to_antimony(checked), checked.species)
    assert v.run_v2(reference).passed


# ---- Event triggers at t = 0 (recorded in spec section 6.1) ------------------------------

@needs_tellurium
def test_exported_trigger_initial_value_is_true():
    # Antimony's default: the trigger counts as already true at t = 0, so an
    # event whose condition holds at t = 0 does not fire then (unlike ours).
    import libsbml
    import tellurium as te
    r = te.loada(export("J1: A -> ; k\nA = 100\nk = 0.01\nat A > 50: A = 0"))
    trigger = libsbml.readSBMLFromString(r.getSBML()).getModel().getEvent(0).getTrigger()
    assert trigger.getInitialValue() is True


# ---- Export details ----------------------------------------------------------------------

def test_export_of_example_model():
    text = export(EXAMPLE_MODEL)
    for line in ["J1: A + B -> C; k1*A*B;", "J4: -> A; k4;", "J5: D ->; k5*D;",
                 "J6: $X -> A; k6*X;", "A = 100;", "X = 10;", "k4 = 2;", "k3 = 0.0005;",
                 "compartment default_compartment = 1;"]:
        assert line in text, line
    assert "substanceOnly species A in default_compartment" in text
    assert "$X in default_compartment" in text


def test_export_of_events_with_names_that_avoid_the_model():
    text = export("E1: -> A; k1\nA = 0\nk1 = 10\nat time > 20: A = 0, k1 = 2.5\nat A > 150: k1 = k1")
    assert "E2: at time > 20: A = 0, k1 = 2.5;" in text      # E1 is the reaction's name
    assert "E3: at A > 150: k1 = k1;" in text


def test_export_refuses_model_with_errors():
    with pytest.raises(ValueError):
        export("J1: A -> B; k")


# ---- Agreement criterion (spec section 6) ----------------------------------------------

def test_agreement_z_values_and_zero_denominator_rule():
    grid = np.array([0.0, 1.0, 2.0])
    m1 = np.array([[5.0, 3.0], [10.0, 3.0], [12.0, 3.0]])
    m2 = np.array([[5.0, 3.0], [8.0, 3.0], [12.0, 4.0]])
    s1 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
    s2 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
    a = v.agreement(["A", "X"], grid, m1, s1, 100, m2, s2, 100)
    assert a.z_mean[0, 0] == pytest.approx(2.0 / np.sqrt(2.0))   # (10 - 8) / sqrt(1 + 1)
    assert np.isnan(a.z_mean[0, 1])            # 0 / 0 with equal values: skipped
    assert np.isinf(a.z_mean[1, 1])            # 0 denominator, values differ: failure
    assert not a.mean_ok                       # the infinite z fails it


def test_agreement_pass_marks():
    # Team decision, M11: at least 80% of points with |z| < 2, none above 4.5.
    # 100 points after t = 0; the SE of a difference is 2, so a shift of 4.1
    # gives |z| = 2.05 (outside 2), 8.8 gives 4.4 and 9.2 gives 4.6.
    assert v.AGREEMENT_WITHIN == 0.80 and v.AGREEMENT_Z_LIMIT == 4.5
    grid = np.arange(0, 101.0)
    m1 = np.zeros((101, 1)); s = np.full((101, 1), 10.0)
    def mean_ok(outside, shift=4.1):
        m2 = m1.copy(); m2[1:1 + outside, 0] = shift
        return v.agreement(["A"], grid, m1, s, 50, m2, s, 50).mean_ok
    assert mean_ok(20) is True             # 80% within 2: passes
    assert mean_ok(21) is False            # 79% within 2: fails
    assert mean_ok(1, shift=8.8) is True   # largest |z| 4.4: passes
    assert mean_ok(1, shift=9.2) is False  # largest |z| 4.6: fails


def test_v2_accepts_an_uploaded_reference_and_detects_a_wrong_one():
    model = compile_model(check_model(v.V2_MODEL))
    other = run_ensemble(model, v.V2_RUNS, v.V2_T_END, v.V2_DT, seed=99)
    csv = ensemble_to_csv(other)
    reference = v.read_reference_csv(csv, model.species)
    result = v.run_v2(reference)
    assert result.source == "given reference"
    assert result.agreement.mean_summary[0] > 0.85          # close agreement
    wrong = (reference[0], reference[1] * 1.2, reference[2])   # means 20% too high
    assert not v.run_v2(wrong).agreement.mean_ok


def test_reference_csv_must_match_species_and_grid():
    species = compile_model(check_model(v.V2_MODEL)).species
    with pytest.raises(ValueError, match="header"):
        v.read_reference_csv("time,A_mean,A_sd\n0.0,1,0\n", species)
    good_header = "time," + ",".join(f"{s}_mean,{s}_sd" for s in species)
    with pytest.raises(ValueError, match="rows"):
        v.read_reference_csv(good_header + "\n" + "0.0" + ",1,0" * 5 + "\n", species)


# ---- Tabs ------------------------------------------------------------------------------

def test_export_tab_shows_antimony_and_offers_download():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert any("J3: 2 A -> D; k3*A*(A-1)/2" in c.value for c in app.code)


def test_validation_tab_v2_runs_without_tellurium(monkeypatch):
    monkeypatch.setattr(v, "tellurium_available", lambda: False)
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not app.button(key="val_v2").disabled             # no upload needed
    assert any("built into the app" in c.value for c in app.caption)
    app.button(key="val_v2").click().run()
    assert not app.exception
    assert any(s.value.startswith("**PASS**") and "built-in Tellurium reference" in s.value
               for s in app.success)


def test_validation_tab_offers_the_built_in_reference_csv():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    button = app.download_button(key="val_v2_reference")
    assert "built-in reference" in button.label
    assert v.BUILTIN_REFERENCE.read_text().startswith("time,A_mean,A_sd,")


def test_upload_is_optional_and_not_part_of_the_test():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    [upload] = [u for u in app.get("file_uploader") if u.proto.label.startswith("Optional")]
    assert "not used in V2's pass/fail calculation" in upload.proto.help
    assert any("Optional, and not part of the test." in c.value for c in app.caption)


def test_user_reference_is_a_third_set_of_lines_labelled_tellurium_user():
    # An uploaded reference (here, a deliberately wrong one) is only plotted:
    # the result, judged on the built-in reference, is unchanged.
    from stochsim.plots import v2_plot
    result = v.run_v2()
    grid, mean, sd = v.builtin_reference()
    figure = v2_plot(result, (grid, mean * 1.2, sd))
    names = [t.name for t in figure.data if t.showlegend is not False]
    assert names[:3] == ["A (simulator)", "A (Tellurium)", "A (Tellurium, user)"]
    user_a = [t for t in figure.data if t.name == "A (Tellurium, user)"][0]
    assert np.allclose(user_a.y, mean[:, 0] * 1.2) and user_a.line.dash == "dashdot"
    assert result.passed
    assert not any("ours" in (t.name or "") for t in v2_plot(result).data)



def test_export_tab_with_model_errors_gives_short_note_only():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_area[0].set_value("J1: A -> B; k").run()
    assert not app.exception
    assert any("cannot be exported" in w.value for w in app.warning)
    assert len(app.error) == 0           # the full error list stays in the Model tab



# ---- Standalone reference script (team request) -----------------------------------------

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "validation" / "tellurium_reference.py"


def load_script():
    """The script as a module, without running it."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tellurium_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_imports_nothing_from_the_platform():
    text = SCRIPT.read_text()
    assert "stochsim" not in text.replace("stochsim/validation.py", "")
    assert "sys.path" not in text


def test_script_model_and_settings_match_v2():
    # The embedded Antimony text is exactly what the exporter writes for V2,
    # and the settings are V2's, so the script cannot drift from the app.
    script = load_script()
    checked = check_model(v.V2_MODEL)
    assert script.ANTIMONY == to_antimony(checked)
    assert script.SPECIES == checked.species
    assert (script.RUNS, script.T_END, script.DT, script.SEED) == (
        v.V2_RUNS, v.V2_T_END, v.V2_DT, v.V2_TELLURIUM_SEED)


def test_script_csv_format_matches_the_ensemble_csv():
    script = load_script()
    model = compile_model(check_model(v.V2_MODEL))
    result = run_ensemble(model, 20, v.V2_T_END, v.V2_DT, seed=5)
    assert script.to_csv(result.grid, result.mean, result.sd) == ensemble_to_csv(result)


@needs_tellurium
def test_script_runs_alone_and_its_csv_is_accepted(tmp_path):
    # Run a copy in an empty folder, isolated from this repository (-I).
    copy = tmp_path / "tellurium_reference.py"
    copy.write_text(SCRIPT.read_text())
    subprocess.run([sys.executable, "-I", copy.name], cwd=tmp_path, check=True,
                   capture_output=True, timeout=300)
    text = (tmp_path / "tellurium_reference.csv").read_text()
    reference = v.read_reference_csv(text, compile_model(check_model(v.V2_MODEL)).species)
    assert v.run_v2(reference).passed


def test_validation_tab_offers_the_script(monkeypatch):
    monkeypatch.setattr(v, "tellurium_available", lambda: False)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    # copyable view (st.code drops the final newline)
    assert any(c.value == SCRIPT.read_text().rstrip("\n") for c in app.code)
    assert any(e.label == "Show the script that made the reference" for e in app.expander)
    # The download sits in the expander, by the code box's copy button.
    [script_box] = [e for e in app.expander
                    if e.label == "Show the script that made the reference"]
    assert [b.key for b in script_box.get("download_button")] == ["val_v2_script"]
