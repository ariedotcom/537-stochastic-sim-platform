"""Stochastic Simulation Platform: Streamlit entry point.

Run locally with:   streamlit run app.py
Spec section 5: one page. The spec's Model, Single run and Ensemble tabs
are combined in one Simulate tab (layout change after M16, team request),
then the Validation and Export tabs.
"""

import streamlit as st

from ui import busy, export_tab, simulate_tab, validation_tab

st.set_page_config(page_title="Stochastic Simulation Platform", layout="wide")
st.title("Stochastic Simulation Platform")
busy.begin_page()   # long jobs lock the page (ui/busy.py, M16)
busy.banner()

with st.expander("How to use this app", expanded=False):
    st.markdown(
        "The **Simulate** tab has four parts: the model (top left), the control "
        "panel (bottom left), the single-run plot (top right) and the ensemble "
        "plot (bottom right).\n\n"
        "1. **Model (top left): enter a model.** Choose **Text entry** to type into "
        "the model text box or load a model file (.txt); the box starts with an "
        "example you can try straight away. Press **Check model** to see what was "
        "understood, or which lines need fixing. Or choose **GUI**, fill in the "
        "tables (reactions, species amounts, rate constants, events) and press "
        "**Generate model text**.\n"
        "2. **Control panel, Single run:** press **Run** to simulate once. The plot "
        "appears top right; choose species to plot, and press **Download CSV** "
        "under the plot to save the run.\n"
        "3. **Control panel, Ensemble:** set the number of runs N and press **Run** "
        "to simulate many times. The plot (bottom right) shows each species' "
        "average with a shaded band (± 1 standard deviation). Press **Download "
        "CSV** under the plot to save it.\n"
        "4. **Validation** and **Export** tabs: built-in checks of the simulator, "
        "and downloads of the model for other tools (Antimony, SBML).\n\n"
        "For help, hover over a button or a box's **?** icon. A **seed** is "
        "optional: the "
        "same seed always gives exactly the same result.")

tab_simulate, tab_validation, tab_export = st.tabs(["Simulate", "Validation", "Export"])

with tab_simulate:
    simulate_tab.render()

with tab_validation:
    validation_tab.render()

with tab_export:
    export_tab.render()

# Run a job that a Run button asked for, now that every tab is drawn
# (locked). See ui/busy.py.
busy.run_pending()
