"""Smoke test: the Streamlit app starts and the Model tab draws without errors.

Uses Streamlit's built-in test runner (no browser needed). Interacting with
the form tables is checked by hand: see docs/acceptance/M1.md.

default_timeout=30: the first start of the app can take more than Streamlit's
default 3 seconds while libraries load, which made a test fail once.
"""

from streamlit.testing.v1 import AppTest

from stochsim.examples import EXAMPLE_MODEL



def test_app_starts_with_example_model_in_text_box():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    assert app.text_area[0].value == EXAMPLE_MODEL


def test_editing_text_box_leaves_form_unchanged():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.text_area[0].set_value("A = 1").run()
    assert not app.exception
    assert app.session_state["reactions_df"].empty
    assert app.session_state["species_df"].empty


def test_saved_tables_keep_plain_index():
    """Regression test for the M1 hand-test bug: after rows are added
    automatically, the redrawn tables must have the plain index 0, 1, 2, ...
    Otherwise Streamlit shows the index as a required column and silently
    drops new rows."""
    import pandas as pd

    app = AppTest.from_file("../app.py", default_timeout=30)
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J1", "A + B", "C", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    # A species table whose index is not plain, as the editor can return.
    app.session_state["species_df"] = pd.DataFrame(
        [["A", "", False]], columns=["name", "amount", "boundary"],
        index=pd.Index([0], dtype="object"))
    app.run()
    assert not app.exception
    assert list(app.session_state["species_df"]["name"]) == ["A", "B", "C"]
    for key in ["species_df", "constants_df"]:
        assert isinstance(app.session_state[key].index, pd.RangeIndex), key


def test_reactions_and_events_tables_are_never_redrawn():
    """Auto-adding species must not redraw the reactions table (that would
    throw away whatever the user is typing in it)."""
    import pandas as pd

    app = AppTest.from_file("../app.py", default_timeout=30)
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J1", "A + B", "C", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert not app.exception
    assert app.session_state["tables_version"] == 1  # species/constants redrawn once
    assert "reactions_editor" in app.session_state   # fixed key, no version number


def test_unreadable_reaction_shows_error_in_app():
    import pandas as pd

    app = AppTest.from_file("../app.py", default_timeout=30)
    app.session_state["reactions_df"] = pd.DataFrame(
        [["", "A ++ B", "C", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert not app.exception
    assert len(app.error) == 1
    assert "Reaction row 1, reactants" in app.error[0].value



def test_missing_constant_message_waits_until_generate():
    import pandas as pd

    app = AppTest.from_file("../app.py", default_timeout=30)
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J5", "D", "", ""]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert not app.exception
    assert len(app.error) == 0                      # still "typing": no message
    app.button[0].click().run()                     # press Generate
    assert [e.value for e in app.error] == ["Reaction row 1: the rate constant is missing."]



def test_check_model_shows_reactions_of_example():
    """M2: the Check model button lists the example model's six reactions."""
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key="check_model").click().run()
    assert not app.exception
    shown = app.dataframe[-1].value
    assert list(shown["Name"]) == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert shown["Reactants"][2] == "{A: 2}"
    assert any("Boundary species:** X" in m.value for m in app.markdown)
