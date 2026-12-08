"""M16 tests: edge cases behave sensibly (spec section 9, M16).

"An empty model, a missing value, a species that is never produced, and
N = 10,000 all behave sensibly." The first three are checked here through
every tab: no crash, and a message saying what is wrong. N = 10,000 takes
about two minutes, so it is a hand check (docs/acceptance/M16.md).
Run with:  pytest tests/test_m16_edge_cases.py -v
"""

import pytest
from streamlit.testing.v1 import AppTest

V1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"


class Seen:
    """Messages collected after each button press (a message from a button
    shows until the next interaction, so each is read straight away)."""

    def __init__(self):
        self.error, self.warning, self.info, self.markdown = [], [], [], []

    def collect(self, app):
        for kind in ("error", "warning", "info", "markdown"):
            getattr(self, kind).extend(e.value for e in getattr(app, kind))


def through_every_tab(text):
    """Enter the model, press Check model, Run (single) and Run (ensemble);
    returns the app and every message seen along the way."""
    seen = Seen()
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_area[0].set_value(text).run()
    app.button(key="check_model").click().run()
    seen.collect(app)
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    seen.collect(app)
    app.number_input(key="ens_n").set_value(50).run()
    app.text_input(key="ens_seed").set_value("1").run()
    app.button(key="ens_run").click().run()
    seen.collect(app)
    assert not app.exception
    return app, seen


@pytest.mark.parametrize("text", ["", "# only a comment\n", "   \n\n"])
def test_empty_model(text):
    app, seen = through_every_tab(text)
    assert "No reactions found in the model text." in seen.warning
    assert seen.warning.count(
        "The model has no reactions, so there is nothing to simulate.") == 2
    assert "The model has no reactions, so there is nothing to export." in seen.info
    assert app.session_state["single_result"] is None
    assert app.session_state["ens_result"] is None


def test_missing_value():
    app, seen = through_every_tab(V1.replace("k2 = 0.1\n", ""))
    errors = seen.error
    assert "**1 error found.** Fix it and press Check model again." in errors
    assert sum("The model has 1 error." in e for e in errors) == 2   # both run tabs
    assert "- Missing value for k2" in seen.markdown
    assert app.session_state["single_result"] is None
    assert app.session_state["ens_result"] is None


def test_species_never_produced_runs_down_to_zero():
    # A is only used up: the run ends with A = 0, B = 5, and stays there.
    app, seen = through_every_tab("J1: A -> B; k\nA = 5\nB = 0\nk = 1")
    run = app.session_state["single_result"]["run"]
    assert run.counts[-1].tolist() == [0, 5]
    ens = app.session_state["ens_result"]["result"]
    assert ens.mean[-1].tolist() == [0.0, 5.0] and ens.sd[-1].tolist() == [0.0, 0.0]
    assert not any("No reaction can fire" in i for i in seen.info)


def test_nothing_can_ever_happen_is_explained():
    # A = 0, so A -> B can never fire: 0 firings, and the app says why.
    app, seen = through_every_tab("J1: A -> B; k\nA = 0\nB = 0\nk = 1")
    assert len(app.session_state["single_result"]["run"].times) == 1
    assert any("No reaction can fire" in i for i in seen.info)
    assert app.session_state["single_result"]["stuck"]      # shown with the single run
    assert app.session_state["ens_result"]["stuck"]         # and with the ensemble


def test_zero_rate_constant_also_explained_but_not_when_an_event_can_help():
    app, seen = through_every_tab("J1: -> A; k\nA = 0\nk = 0")
    assert any("No reaction can fire" in i for i in seen.info)
    app, seen = through_every_tab("J1: -> A; k\nA = 0\nk = 0\nat time > 5: k = 1")
    assert not any("No reaction can fire" in i for i in seen.info)


def test_how_to_use_guide_is_on_the_page():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    # A pop-up button beside the title (layout change after M16).
    assert any(b.proto.popover.label == "How to use this app" for b in app.get("popover"))



def test_large_n_warns_but_is_not_capped():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.number_input(key="ens_n").set_value(100_000).run()
    assert not any("large number of runs" in w.value for w in app.warning)   # at the limit: no warning
    app.number_input(key="ens_n").set_value(100_001).run()
    assert not app.exception
    assert any("large number of runs" in w.value for w in app.warning)
    assert app.number_input(key="ens_n").value == 100_001                    # accepted, not capped
    assert not app.button(key="ens_run").disabled
