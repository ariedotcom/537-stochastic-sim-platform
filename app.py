"""Stochastic Simulation Platform: Streamlit entry point.

Run locally with:   streamlit run app.py
Spec section 5: one page, five tabs. Tabs fill in milestone by milestone.
"""

import streamlit as st

from ui import ensemble_tab, model_tab, single_run_tab, validation_tab

st.set_page_config(page_title="Stochastic Simulation Platform", layout="wide")
st.title("Stochastic Simulation Platform")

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
    st.info("Antimony and SBML export arrive in milestones M11–M12.")
