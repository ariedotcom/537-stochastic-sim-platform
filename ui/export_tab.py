"""Export tab (spec section 5, item 5). M11: Antimony (.ant). M12: SBML
(.xml) with the libsbml validation report.

Exports the model in the Model tab's text box, checked first.
"""

from __future__ import annotations

import streamlit as st

from stochsim.checker import check_model
from ui import busy
from stochsim.examples import EXAMPLE_MODEL
from stochsim.export_antimony import to_antimony
from stochsim.export_sbml import check_sbml, to_sbml


def render() -> None:
    st.subheader("Export")
    st.caption("Exports the model in the Model tab's text box, for loading into "
               "other tools such as Tellurium.")

    st.markdown("### Antimony (.ant)")
    checked = check_model(st.session_state.get("model_text", EXAMPLE_MODEL))
    if not checked.ok:
        # A short note only: the full list of errors is in the Model tab.
        count = len(checked.errors)
        st.warning(f"The model has {count} error{'s' if count > 1 else ''}, so it "
                   "cannot be exported. Press Check model in the Model tab to see "
                   "and fix them.")
    elif not checked.reactions:
        st.info("The model has no reactions, so there is nothing to export.")
    else:
        antimony = to_antimony(checked)
        if checked.events:
            st.warning("This model has events. An exported model does not behave "
                       "exactly like this platform for some events: events can fire "
                       "more than once in other tools, and an event whose condition "
                       "is already true at time 0 does not fire at time 0 there. "
                       "See spec section 6.1.")
        st.code(antimony, language=None)
        st.download_button("Download Antimony (.ant)", data=antimony, disabled=busy.is_busy(),
                           file_name="model.ant", mime="text/plain", key="export_ant",
                           help="Load it in Tellurium with te.loada(open('model.ant').read()).")

    st.markdown("### SBML (.xml)")
    if checked.ok and checked.reactions:
        sbml = to_sbml(checked)
        report = check_sbml(sbml)
        _show_sbml_report(report)
        st.download_button("Download SBML (.xml)", data=sbml, file_name="model.xml",
                           disabled=busy.is_busy(),
                           mime="application/xml", key="export_sbml",
                           help="SBML Level 3 Version 2. Load it in Tellurium with "
                                "te.loadSBMLModel('model.xml').")
        with st.expander("Show the SBML text"):
            st.code(sbml, language="xml")
    else:
        st.caption("Available once the model has no errors.")


def _show_sbml_report(report) -> None:
    """The libsbml validation report (spec section 5, item 5)."""
    n_err, n_warn = len(report.errors), len(report.warnings)
    summary = (f"SBML Level {report.level} Version {report.version}. libsbml "
               f"checkConsistency(): **{n_err} error{'s' if n_err != 1 else ''}**, "
               f"{n_warn} warning{'s' if n_warn != 1 else ''}.")
    if report.ok:
        st.success(summary + " The file is valid SBML.")
    else:
        st.error(summary + " Please report this: a checked model should always "
                           "export without errors.")
        for problem in report.errors:
            st.markdown(f"- {problem}")
    if n_warn:
        note = (" All of them are about units, which this platform does not use "
                "(molecule counts and the model's own time units; spec section 1), "
                "so they can be ignored." if report.warnings_all_about_units else "")
        with st.expander(f"Warnings ({n_warn}).{note}"):
            for warning in report.warnings:
                st.markdown(f"- {warning}")
