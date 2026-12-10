"""Simulate tab (layout change after M16, team request): the Model, Single
run and Ensemble tabs combined into three panels (model on the left third;
single run and ensemble, each with its controls left of its plot, on the
right), with a GUI / Text entry toggle in the model panel. The panels fill
the window height (CSS, checked in the browser: docs/acceptance/M16.md F).

Streamlit forgets the value of a widget that is not drawn, and only one
mode of the model panel is drawn at a time; these tests check that the
model text and the form tables survive switching modes.
Run with:  pytest tests/test_simulate_layout.py -v
"""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from stochsim.examples import EXAMPLE_MODEL

DECAY = "J1: A -> ; k\nA = 20\nk = 0.5\n"


def popover_labels(app):
    return [b.proto.popover.label for b in app.get("popover")]


def outer_columns(app):
    """The Simulate tab's two columns: model panel, run panels."""
    from ui.simulate_tab import MODEL_AND_RUNS
    total = sum(MODEL_AND_RUNS)
    found = [c for c in app.columns
             if any(abs(c.weight - w / total) < 1e-6 for w in MODEL_AND_RUNS)]
    # The Simulate tab is drawn first; other tabs may have rows of the same
    # proportions (e.g. V2's download row).
    assert round(found[0].weight, 2) == 0.25 and round(found[1].weight, 2) == 0.75
    return found[:2]


def new_app():
    return AppTest.from_file("../app.py", default_timeout=60).run()


def mode(app, value):
    app.segmented_control(key="entry_mode").set_value(value).run()
    assert not app.exception


def test_tabs_and_panels():
    """Left column 1/4 of the width (the model), right column 3/4."""
    app = new_app()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Simulate", "Validation", "Export"]
    left, right = outer_columns(app)
    assert left.weight == 0.25 and right.weight == 0.75
    assert "#### Model" in [m.value for m in left.markdown]
    headings = [m.value for m in right.markdown]
    assert "##### Single run" in headings and "##### Ensemble" in headings
    assert [b.key for b in right.button] == ["single_run", "ens_run"]
    assert app.segmented_control(key="entry_mode").value == "Text entry"
    assert app.segmented_control(key="entry_mode").options == ["GUI", "Text entry"]


def test_example_note_is_under_help_more_details():
    app = new_app()
    help_box = [e for e in app.expander if e.label == "Help / more details"]
    assert len(help_box) == 1
    assert any("example model" in c.value for c in help_box[0].caption)


def test_text_entry_mode_has_upload_text_box_and_check():
    app = new_app()
    assert len(app.text_area) == 1 and len(app.data_editor) == 0
    assert app.text_area[0].value == EXAMPLE_MODEL
    assert app.button(key="check_model")
    # The upload slot is in the "Load file" pop-up, beside Check model.
    assert "Load file" in popover_labels(app)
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


def test_each_run_panel_has_its_controls_banner_plot_and_csv():
    app = new_app()
    app.text_input(key="single_seed").set_value("42").run()
    app.button(key="single_run").click().run()
    app.number_input(key="ens_n").set_value(20).run()
    app.button(key="ens_run").click().run()
    assert not app.exception
    left, right = outer_columns(app)
    assert not left.success and not left.get("plotly_chart")
    assert any("Seed used: **42**" in s.value for s in right.success)
    assert any("Finished 20 runs" in s.value for s in right.success)
    assert len(right.multiselect) == 2 and len(right.toggle) == 1
    assert [b.key for b in right.get("download_button")] == ["single_csv", "ens_csv"]
    assert len(right.get("plotly_chart")) == 2
    # Page order inside the right column: single run first, then ensemble.
    keys = [w.key for w in right.button] + [w.key for w in right.get("download_button")]
    assert keys == ["single_run", "ens_run", "single_csv", "ens_csv"]


def test_panels_fill_the_window_with_stretching_plots():
    """The heights are CSS (ui/simulate_tab.py); check it is in place."""
    from ui import simulate_tab
    style = simulate_tab._STYLE
    for key in ("sim_model_panel", "sim_single_panel", "sim_ensemble_panel"):
        assert f".st-key-{key}" in style
    assert "100vh" in style and "flex: 0 0 auto" in style
    source = Path(simulate_tab.__file__).parent
    for name in ("single_run_tab.py", "ensemble_tab.py"):
        assert 'height="stretch"' in (source / name).read_text()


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


def test_run_panels_have_controls_left_and_plot_right():
    from ui.simulate_tab import CONTROLS_AND_PLOT
    app = new_app()
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    app.number_input(key="ens_n").set_value(20).run()
    app.button(key="ens_run").click().run()
    assert not app.exception
    share = CONTROLS_AND_PLOT[0] / sum(CONTROLS_AND_PLOT)
    inner = [c for c in app.columns if abs(c.weight - share) < 1e-6
             or abs(c.weight - (1 - share)) < 1e-6]
    # [controls | plot] in each run panel: the first four such columns (the
    # Validation tab, drawn later, has [model | figures] rows of the same shape)
    single_controls, single_plot, ens_controls, ens_plot = inner[:4]
    assert [b.key for b in single_controls.button] == ["single_run"]
    assert [b.key for b in ens_controls.button] == ["ens_run"]
    assert [b.key for b in single_controls.get("download_button")] == ["single_csv"]
    assert [b.key for b in ens_controls.get("download_button")] == ["ens_csv"]
    assert any("Seed used: **1**" in s.value for s in single_controls.success)
    assert len(single_controls.multiselect) == 1 and len(ens_controls.toggle) == 1
    assert len(single_plot.get("plotly_chart")) == 1 and len(ens_plot.get("plotly_chart")) == 1
    assert not single_plot.button and not ens_plot.button


def test_plot_display_choices_are_in_plot_options_popups():
    app = new_app()
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()
    app.number_input(key="ens_n").set_value(20).run()
    app.button(key="ens_run").click().run()
    assert not app.exception
    boxes = [b for b in app.get("popover") if b.proto.popover.label == "Plot options"]
    assert len(boxes) == 2
    single, ensemble = boxes
    assert len(single.multiselect) == 1
    assert len(ensemble.multiselect) == 1 and len(ensemble.toggle) == 1
    # Download CSV stays outside the pop-ups, always in view.
    assert not single.get("download_button") and not ensemble.get("download_button")


def test_model_text_box_stretches_and_header_is_one_row():
    from ui import simulate_tab
    style = simulate_tab._STYLE
    assert ".st-key-model_text_slot" in style
    assert '[data-testid="stHeader"] { display: none' in style
    source = (Path(simulate_tab.__file__).parent / "model_tab.py").read_text()
    assert 'height="stretch"' in source
    app = new_app()
    assert "How to use this app" in popover_labels(app)
    assert not any(e.label == "How to use this app" for e in app.expander)


# ---- Copy plot, GitHub link, resizable model panel (team requests) ----------------

def test_page_script_is_added_once_and_allowed_to_run():
    from ui import page_scripts
    app = new_app()
    scripts = [h for h in app.get("html") if h.proto.unsafe_allow_javascript]
    assert len(scripts) == 1
    body = scripts[0].proto.body
    # pageBackground: the copied picture uses the page's background, so the
    # plot's light text stays readable in dark mode (found in the browser test).
    for part in ("stochsim-copy", "navigator.clipboard.write", "ClipboardItem",
                 "stochsim-divider", "sim_model_panel", "pageBackground()"):
        assert part in body
    assert str(page_scripts.MIN_MODEL_SHARE) in body and str(page_scripts.MAX_MODEL_SHARE) in body


def test_page_script_has_no_markup_inside_it():
    # Streamlit's HTML cleaner (DOMPurify) silently drops a <script> whose text
    # contains markup such as "<svg" or "</path>": the buttons then never appear
    # (found in the browser test).
    import re
    from ui import page_scripts
    inside = page_scripts._SCRIPT.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert not re.search(r"<[/\w]", inside)


def test_github_link_next_to_how_to_use():
    app = new_app()
    [link] = [b for b in app.get("link_button") if b.proto.label == "GitHub"]
    assert link.proto.url == "https://github.com/ariedotcom/537-stochastic-sim-platform"
