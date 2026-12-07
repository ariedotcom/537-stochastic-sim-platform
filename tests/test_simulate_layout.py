"""Simulate tab (layout change after M16, team request): the Model, Single
run and Ensemble tabs combined into four quadrants, with a GUI / Text entry
toggle in the model panel.

Streamlit forgets the value of a widget that is not drawn, and only one
mode of the model panel is drawn at a time; these tests check that the
model text and the form tables survive switching modes.
Run with:  pytest tests/test_simulate_layout.py -v
"""

import pandas as pd
from streamlit.testing.v1 import AppTest

from stochsim.examples import EXAMPLE_MODEL

DECAY = "J1: A -> ; k\nA = 20\nk = 0.5\n"


def new_app():
    return AppTest.from_file("../app.py", default_timeout=60).run()


def mode(app, value):
    app.segmented_control(key="entry_mode").set_value(value).run()
    assert not app.exception


def test_tabs_and_quadrants():
    """Left quadrants 1/3 of the width, right quadrants 2/3."""
    app = new_app()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Simulate", "Validation", "Export"]
    weights = [round(c.weight, 2) for c in app.columns if round(c.weight, 2) in (0.33, 0.67)]
    assert weights == [0.33, 0.67, 0.33, 0.67]
    headings = [m.value for m in app.markdown if m.value.startswith("#### ")]
    for heading in ["#### Model", "#### Single run", "#### Ensemble",
                    "#### Single run plot", "#### Ensemble plot"]:
        assert heading in headings
    assert app.segmented_control(key="entry_mode").value == "Text entry"
    assert app.segmented_control(key="entry_mode").options == ["GUI", "Text entry"]


def test_text_entry_mode_has_upload_text_box_and_check():
    app = new_app()
    assert len(app.text_area) == 1 and len(app.data_editor) == 0
    assert app.text_area[0].value == EXAMPLE_MODEL
    assert app.button(key="check_model")
    assert any(u.label == "Load a model file (.txt)" for u in app.get("file_uploader"))


def test_gui_mode_has_the_four_tables_and_generate():
    app = new_app()
    mode(app, "GUI")
    assert len(app.data_editor) == 4 and len(app.text_area) == 0
    assert app.button(key="generate_model")


def test_edited_text_survives_a_visit_to_gui_mode():
    app = new_app()
    app.text_area[0].set_value(DECAY).run()
    mode(app, "GUI")
    assert app.session_state["model_source"] == DECAY
    mode(app, "Text entry")
    assert app.text_area[0].value == DECAY


def test_runs_use_the_text_while_in_gui_mode():
    app = new_app()
    app.text_area[0].set_value(DECAY).run()
    mode(app, "GUI")
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    assert not app.exception
    run = app.session_state["single_result"]["run"]
    assert run.species == ["A"] and run.counts[0].tolist() == [20]


def test_form_tables_survive_a_visit_to_text_entry_mode():
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.session_state["entry_mode"] = "GUI"
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J1", "A", "", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    assert list(app.session_state["species_df"]["name"]) == ["A"]
    mode(app, "Text entry")
    mode(app, "GUI")
    assert list(app.data_editor[0].value["reactants"]) == ["A"]
    assert list(app.data_editor[1].value["name"]) == ["A"]
    assert list(app.data_editor[2].value["name"]) == ["k1"]


def test_generate_writes_text_and_switches_to_text_entry():
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.session_state["entry_mode"] = "GUI"
    app.session_state["reactions_df"] = pd.DataFrame(
        [["J1", "A", "", "k1"]], columns=["name", "reactants", "products", "rate_constant"])
    app.run()
    app.button(key="generate_model").click().run()
    assert not app.exception
    assert app.segmented_control(key="entry_mode").value == "Text entry"
    assert app.text_area[0].value.startswith("J1: A -> ; k1")
    assert app.text_area[0].value == app.session_state["model_source"]


def test_clicking_the_selected_mode_keeps_it():
    app = new_app()
    app.segmented_control(key="entry_mode").set_value(None).run()
    assert not app.exception
    assert app.segmented_control(key="entry_mode").value == "Text entry"
    assert len(app.text_area) == 1


def test_model_ok_is_an_expander_with_the_tables_inside():
    app = new_app()
    app.button(key="check_model").click().run()
    ok = [e for e in app.expander if "Model OK." in e.label]
    assert len(ok) == 1 and "(expand for details)" in ok[0].label
    inside = {tuple(t.value.columns)[0] for t in ok[0].dataframe}
    assert {"Species", "Rate constant", "Line", "J1"} <= inside   # J1: the matrix


def test_model_warnings_stay_outside_the_expander():
    app = new_app()
    app.text_area[0].set_value(DECAY + "B = 3\n").run()     # B is unused
    app.button(key="check_model").click().run()
    ok = [e for e in app.expander if "Model OK." in e.label][0]
    assert any("B" in w.value for w in app.warning)
    assert len(ok.warning) == 0


def test_result_banners_are_in_the_control_panel_and_plots_on_the_right():
    app = new_app()
    app.text_input(key="single_seed").set_value("42").run()
    app.button(key="single_run").click().run()
    app.number_input(key="ens_n").set_value(20).run()
    app.button(key="ens_run").click().run()
    assert not app.exception
    # The four quadrants, in page order: model, single plot, controls,
    # ensemble plot (the other columns are rows of inputs inside them).
    quadrants = [c for c in app.columns if round(c.weight, 2) in (0.33, 0.67)]
    model, single_plot, controls, ensemble_plot = quadrants
    assert round(model.weight, 2) == 0.33 and round(single_plot.weight, 2) == 0.67
    assert [b.key for b in controls.button] == ["single_run", "ens_run"]
    assert any("Seed used: **42**" in s.value for s in controls.success)
    assert any("Finished 20 runs" in s.value for s in controls.success)
    assert len(controls.multiselect) == 2 and len(controls.toggle) == 1
    assert [b.key for b in single_plot.get("download_button")] == ["single_csv"]
    assert [b.key for b in ensemble_plot.get("download_button")] == ["ens_csv"]
    assert not single_plot.success and not ensemble_plot.success


def test_plots_follow_the_species_chosen_in_the_control_panel():
    app = new_app()
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    number = app.session_state["single_result"]["number"]
    app.multiselect(key=f"single_species_{number}").set_value(["A"]).run()
    assert not app.exception
    figure = app.get("plotly_chart")[0]
    import json
    names = {t.get("name") for t in json.loads(figure.proto.spec)["data"]}
    assert names == {"A"}
