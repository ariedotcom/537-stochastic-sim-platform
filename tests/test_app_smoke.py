"""Smoke test: the Streamlit app starts and the model panel (Simulate tab)
draws without errors. The form tests switch the panel to GUI mode.

Uses Streamlit's built-in test runner (no browser needed). Interacting with
the form tables is checked by hand: see docs/acceptance/M1.md.

default_timeout=30: the first start of the app can take more than Streamlit's
default 3 seconds while libraries load, which made a test fail once.
"""

from streamlit.testing.v1 import AppTest

from stochsim.examples import EXAMPLE_MODEL


def model_ok_boxes(app):
    """The green "Model OK." expander from Check model (since the layout
    change after M16 the result is an expander with the tables inside)."""
    return sum("Model OK." in e.label for e in app.expander)


def gui_app():
    """The app with the model panel in GUI mode (the form tables)."""
    app = AppTest.from_file("../app.py", default_timeout=30)
    app.session_state["entry_mode"] = "GUI"
    return app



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

    app = gui_app()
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

    app = gui_app()
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J1", "A + B", "C", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert not app.exception
    assert app.session_state["tables_version"] == 1  # species/constants redrawn once
    assert "reactions_editor" in app.session_state   # fixed key, no version number


def test_unreadable_reaction_shows_error_in_app():
    import pandas as pd

    app = gui_app()
    app.session_state["reactions_df"] = pd.DataFrame(
        [["", "A ++ B", "C", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert not app.exception
    assert len(app.error) == 1
    assert "Reaction row 1, reactants" in app.error[0].value



def test_missing_constant_message_waits_until_generate():
    import pandas as pd

    app = gui_app()
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J5", "D", "", ""]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert not app.exception
    assert len(app.error) == 0                      # still "typing": no message
    app.button(key="generate_model").click().run()  # press Generate
    assert not app.exception
    # Generate switches to Text entry and lists the form's problems there.
    assert app.segmented_control(key="entry_mode").value == "Text entry"
    assert app.text_area[0].value == "J5: D -> ; "
    assert "could not be read" in app.error[0].value
    assert any(m.value == "- Reaction row 1: the rate constant is missing."
               for m in app.markdown)
    app.segmented_control(key="entry_mode").set_value("GUI").run()
    assert [e.value for e in app.error] == ["Reaction row 1: the rate constant is missing."]



def test_check_model_shows_example_model():
    """M2/M3: Check model on the example shows its reactions and species, no errors."""
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key="check_model").click().run()
    assert not app.exception
    assert len(app.error) == 0 and model_ok_boxes(app) == 1
    tables = {tuple(t.value.columns)[0]: t.value for t in app.dataframe}
    assert list(tables["Species"]["Initial amount"]) == [100, 50, 0, 0, 10]
    assert list(tables["Line"]["Name"]) == ["J1", "J2", "J3", "J4", "J5", "J6"]


def test_check_model_lists_all_errors():
    """M3 Input B: four errors, each shown."""
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.text_area[0].set_value(
        "J1: A + B -> C; k1\nJ1: C -> A; A\nA = 10\nA = 5\nB = 0\nk1 = 1").run()
    app.button(key="check_model").click().run()
    assert not app.exception
    assert "4 errors found" in app.error[0].value
    shown = [m.value for m in app.markdown if m.value.startswith("- ")]
    assert shown == ["- Duplicate reaction name J1 (line 2)",
                     "- A is used as both a species and a rate constant (line 2)",
                     "- A is given a value twice (line 4)",
                     "- Missing value for C"]


def test_check_result_disappears_when_text_is_edited():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key="check_model").click().run()
    assert model_ok_boxes(app) == 1
    app.text_area[0].set_value("J1: -> A; k1").run()
    assert model_ok_boxes(app) == 0 and len(app.error) == 0



def test_check_model_shows_propensities_and_stoichiometry():
    """M4: the reactions table shows propensities; the matrix is shown."""
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.button(key="check_model").click().run()
    assert not app.exception
    tables = {tuple(t.value.columns)[0]: t.value for t in app.dataframe}
    reactions = tables["Line"]
    assert list(reactions["Propensity"]) == [
        "k1*A*B", "k2*C", "k3*A*(A-1)/2", "k4", "k5*D", "k6*X"]
    assert list(reactions["Propensity at t = 0"]) == ["5", "0", "2.475", "2", "0", "2"]
    matrix = tables["J1"]
    assert list(matrix.index) == ["A", "B", "C", "D", "X"]
    assert matrix.loc["X"].tolist() == [0, 0, 0, 0, 0, 0]



def test_model_tab_explains_example_and_optional_comments():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    note = [c.value for c in app.caption if "example model" in c.value]
    assert note and "comments" in note[0] and "optional" in note[0]
