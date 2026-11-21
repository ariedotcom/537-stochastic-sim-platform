"""Stochastic Simulation Platform: Streamlit entry point.

Run locally with:   streamlit run app.py
Spec section 5: one page, five tabs. Tabs fill in milestone by milestone.
"""

import streamlit as st

from ui import model_tab

st.set_page_config(page_title="Stochastic Simulation Platform", layout="wide")
st.title("Stochastic Simulation Platform")

tab_model, tab_single, tab_ensemble, tab_validation, tab_export = st.tabs(
    ["Model", "Single run", "Ensemble", "Validation", "Export"])

with tab_model:
    model_tab.render()

with tab_single:
    st.info("Single run arrives in milestones M5–M6.")

with tab_ensemble:
    st.info("Ensemble runs arrive in milestones M7–M9.")

with tab_validation:
    st.info("Validation tests arrive in milestones M10, M11 and M14.")

with tab_export:
    st.info("Antimony and SBML export arrive in milestones M11–M12.")
