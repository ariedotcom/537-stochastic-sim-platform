"""Stochastic Simulation Platform: Streamlit entry point.

Run locally with:   streamlit run app.py
Spec section 5: one page, five tabs. Tabs fill in milestone by milestone.
"""

import streamlit as st

from ui import busy, ensemble_tab, export_tab, model_tab, single_run_tab, validation_tab

st.set_page_config(page_title="Stochastic Simulation Platform", layout="wide")
st.title("Stochastic Simulation Platform")
busy.begin_page()   # long jobs lock the page (ui/busy.py, M16)
busy.banner()

with st.expander("How to use this app", expanded=False):
    st.markdown(
        "1. **Model tab: enter a model.** Either fill in the form (reactions, "
        "species amounts, rate constants, events) and press **Generate model "
        "text**, type into the Model text box, or load a model file (.txt or .ant). "
        "The box starts with an example "
        "you can try straight away. Press **Check model** to see what was "
        "understood, or which lines need fixing.\n"
        "2. **Single run tab:** press **Run** to simulate once. Choose species to "
        "plot, and press **Download CSV** to save the run.\n"
        "3. **Ensemble tab:** set the number of runs N and press **Run** to "
        "simulate many times. The plot shows each species' average with a shaded "
        "band (± 1 standard deviation). Press **Download CSV** to save it.\n"
        "4. **Validation** and **Export** tabs: built-in checks of the simulator, "
        "and downloads of the model for other tools (Antimony, SBML).\n\n"
        "For help, hover over a button or a box's **?** icon. A **seed** is "
        "optional: the "
        "same seed always gives exactly the same result.")

tab_model, tab_single, tab_ensemble, tab_validation, tab_export = st.tabs(
    ["Model", "Single run", "Ensemble", "Validation", "Export"])

with tab_model:
    model_tab.render()

with tab_single:
    single_run_tab.render()

with tab_ensemble:
    ensemble_tab.render()

with tab_validation:
    validation_tab.render()

with tab_export:
    export_tab.render()

# Run a job that a Run button asked for, now that every tab is drawn
# (locked). See ui/busy.py.
busy.run_pending()
