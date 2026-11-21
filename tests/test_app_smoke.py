"""Smoke test: the Streamlit app starts and the Model tab draws without errors.

Uses Streamlit's built-in test runner (no browser needed). Interacting with
the form tables is checked by hand: see docs/acceptance/M1.md.
"""

from streamlit.testing.v1 import AppTest

from stochsim.examples import EXAMPLE_MODEL


def test_app_starts_with_example_model_in_text_box():
    app = AppTest.from_file("../app.py").run()
    assert not app.exception
    assert app.text_area[0].value == EXAMPLE_MODEL


def test_editing_text_box_leaves_form_unchanged():
    app = AppTest.from_file("../app.py").run()
    app.text_area[0].set_value("A = 1").run()
    assert not app.exception
    assert app.session_state["reactions_df"].empty
    assert app.session_state["species_df"].empty
