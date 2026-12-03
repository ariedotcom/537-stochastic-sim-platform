"""M12 tests: SBML export (spec section 9, M12; section 6.1).

The first group is the M12 acceptance test. Tests that need Tellurium are
skipped on a computer without it.
Run with:  pytest tests/test_m12_sbml.py -v
"""

import libsbml
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from stochsim import validation as v
from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL
from stochsim.export_antimony import to_antimony
from stochsim.export_sbml import check_sbml, to_sbml
from stochsim.model import compile_model, propensities

needs_tellurium = pytest.mark.skipif(not v.tellurium_available(),
                                     reason="Tellurium is not installed")

EVENTS = ("J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"
          "at time > 20: A = 0, k1 = 5\nat A > 150: k2 = k1")
MODELS = {"example": EXAMPLE_MODEL, "V1": v.V1_MODEL, "events": EVENTS,
          "boundary only": "J1: $S -> P; k\nS = 5\nP = 0\nk = 1"}


def sbml_model(text):
    return libsbml.readSBMLFromString(to_sbml(check_model(text))).getModel()


# ---- M12 acceptance -------------------------------------------------------------------

def test_level_3_version_2_with_one_compartment_of_size_1():
    model = sbml_model(EXAMPLE_MODEL)
    document = model.getSBMLDocument()
    assert (document.getLevel(), document.getVersion()) == (3, 2)
    assert model.getNumCompartments() == 1
    assert model.getCompartment(0).getSize() == 1.0


@pytest.mark.parametrize("name", list(MODELS))
def test_check_consistency_reports_zero_errors(name):
    assert check_sbml(to_sbml(check_model(MODELS[name]))).errors == []


@needs_tellurium
def test_loads_in_tellurium_and_gillespie_runs():
    import tellurium as te
    r = te.loadSBMLModel(to_sbml(check_model(EXAMPLE_MODEL)))
    out = np.array(r.gillespie(0, 50, 101))
    assert out.shape == (101, 5)                        # time, A, B, C, D
    assert np.all(out[:, 1:] == np.round(out[:, 1:]))   # molecule counts


def test_species_are_amounts_with_our_initial_counts():
    model = sbml_model(EXAMPLE_MODEL)
    checked = check_model(EXAMPLE_MODEL)
    for species in model.getListOfSpecies():
        assert species.getHasOnlySubstanceUnits() is True
        assert species.getInitialAmount() == checked.initial_amounts[species.getId()]
    assert 'hasOnlySubstanceUnits="true"' in to_sbml(checked)


def test_boundary_species_have_boundary_condition_true():
    model = sbml_model(EXAMPLE_MODEL)
    flags = {s.getId(): s.getBoundaryCondition() for s in model.getListOfSpecies()}
    assert flags == {"A": False, "B": False, "C": False, "D": False, "X": True}


def test_rate_constants_set_by_events_are_not_constant():
    model = sbml_model(EVENTS + "\nJ3: A -> ; k3\nk3 = 1")
    constant = {p.getId(): p.getConstant() for p in model.getListOfParameters()}
    assert constant == {"k1": False, "k2": False, "k3": True}


# ---- More details ---------------------------------------------------------------------

def test_rate_laws_are_our_propensities():
    model = sbml_model(EXAMPLE_MODEL)
    laws = [libsbml.formulaToL3String(r.getKineticLaw().getMath()) for r in model.getListOfReactions()]
    assert laws == ["k1 * A * B", "k2 * C", "k3 * A * (A - 1) / 2", "k4", "k5 * D", "k6 * X"]


def test_reactions_stoichiometry_and_names():
    model = sbml_model(EXAMPLE_MODEL)
    j3 = model.getReaction("J3")
    assert j3.getReversible() is False
    assert [(r.getSpecies(), r.getStoichiometry()) for r in j3.getListOfReactants()] == [("A", 2.0)]
    assert model.getReaction("J6").getReactant(0).getSpecies() == "X"   # unnamed: J6


def test_events_trigger_and_assignments():
    model = sbml_model(EVENTS)
    e1, e2 = model.getEvent(0), model.getEvent(1)
    assert libsbml.formulaToL3String(e1.getTrigger().getMath()) == "time > 20"
    assert [(a.getVariable(), libsbml.formulaToL3String(a.getMath()))
            for a in e1.getListOfEventAssignments()] == [("A", "0"), ("k1", "5")]
    assert libsbml.formulaToL3String(e2.getTrigger().getMath()) == "A > 150"
    # Same trigger settings as the Antimony export (spec section 6.1).
    assert e1.getTrigger().getInitialValue() is True and e1.getTrigger().getPersistent() is True


def test_all_warnings_are_about_units():
    report = check_sbml(to_sbml(check_model(EXAMPLE_MODEL)))
    assert report.warnings and report.warnings_all_about_units


def test_export_refuses_model_with_errors():
    with pytest.raises(ValueError):
        to_sbml(check_model("J1: A -> B; k"))


@needs_tellurium
def test_sbml_and_antimony_exports_are_the_same_model():
    import tellurium as te
    checked = check_model(EXAMPLE_MODEL)
    from_sbml = te.loadSBMLModel(to_sbml(checked))
    from_antimony = te.loada(to_antimony(checked))
    compiled = compile_model(checked)
    rates = from_sbml.getReactionRates()
    assert np.allclose(rates, from_antimony.getReactionRates())
    assert np.allclose(rates, propensities(compiled, compiled.x0))   # = M4's propensities
    a = np.array(from_sbml.simulate(0, 50, 101))[:, 1:]
    b = np.array(from_antimony.simulate(0, 50, 101))[:, 1:]
    assert np.allclose(a, b, rtol=1e-6)


# ---- Export tab -----------------------------------------------------------------------

def test_export_tab_shows_sbml_report_with_zero_errors():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    report = [s.value for s in app.success if "checkConsistency()" in s.value]
    assert report and "**0 errors**" in report[0] and "Level 3 Version 2" in report[0]
    assert any("All of them are about units" in e.label for e in app.expander)
