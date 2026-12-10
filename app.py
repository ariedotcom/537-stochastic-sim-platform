"""Stochastic Simulation Platform: Streamlit entry point.

Run locally with:   streamlit run app.py
Spec section 5: one page. The spec's Model, Single run and Ensemble tabs
are combined in one Simulate tab (layout change after M16, team request),
then the Validation and Export tabs.
"""

import streamlit as st

from ui import busy, export_tab, page_scripts, simulate_tab, validation_tab

st.set_page_config(page_title="Stochastic Simulation Platform", layout="wide")
busy.begin_page()   # long jobs lock the page (ui/busy.py, M16)
page_scripts.render()   # "Copy plot" buttons, and the Simulate tab's divider

GITHUB_URL = "https://github.com/ariedotcom/537-stochastic-sim-platform"

# One compact row (title, guide button), so the Simulate tab's panels get as
# much of the window as possible.
title_column, github_column, help_column = st.columns([4, 0.7, 1],
                                                     vertical_alignment="center")
title_column.title("Stochastic Simulation Platform")
github_column.link_button("GitHub", GITHUB_URL, icon=":material/code:", width="stretch",
                          help="The project's code on GitHub (opens in a new tab).")
with help_column.popover("How to use this app", icon=":material/help:", width="stretch"):
    st.markdown(
        "The **Simulate** tab has three panels: the model (left), the single "
        "run (top right) and the ensemble (bottom right), each with its controls "
        "on the left and its plot on the right. They fill the window.\n\n"
        "1. **Model (left): enter a model.** Choose **Text entry** to type into "
        "the model text box, or press **Load file** (a .txt file); the box starts with an "
        "example you can try straight away. Press **Check model** to see what was "
        "understood, or which lines need fixing. Or choose **GUI**, fill in the "
        "tables (reactions, species amounts, rate constants, events) and press "
        "**Generate model text**.\n"
        "2. **Single run (top right):** press **Run** to simulate once. **Plot "
        "options** chooses the species to plot; **Download CSV** saves the run.\n"
        "3. **Ensemble (bottom right):** set the number of runs N and press **Run** "
        "to simulate many times. The plot shows each species' average with a "
        "shaded band (± 1 standard deviation). **Plot options** chooses species "
        "and shows individual runs; **Download CSV** saves it.\n"
        "4. **Validation** and **Export** tabs: built-in checks of the simulator, "
        "and downloads of the model for other tools (Antimony, SBML).\n\n"
        "For help, hover over a button or a box's **?** icon. A **seed** is "
        "optional: the "
        "same seed always gives exactly the same result.")

busy.banner()

tab_simulate, tab_validation, tab_export = st.tabs(["Simulate", "Validation", "Export"])

with tab_simulate:
    simulate_tab.render()

with tab_validation:
    validation_tab.render()
    # Room under the last button: the page has no bottom padding, so the
    # Simulate tab can fill the window (ui/simulate_tab.py).
    st.space("xlarge")

with tab_export:
    export_tab.render()
    # Room under the last button: the page has no bottom padding, so the
    # Simulate tab can fill the window (ui/simulate_tab.py).
    st.space("xlarge")

# Run a job that a Run button asked for, now that every tab is drawn
# (locked). See ui/busy.py.
busy.run_pending()
