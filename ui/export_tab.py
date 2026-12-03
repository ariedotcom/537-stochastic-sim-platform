"""Export tab (spec section 5, item 5). M11: Antimony (.ant). SBML is added
in M12.

Exports the model in the Model tab's text box, checked first.
"""

from __future__ import annotations

import streamlit as st

from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL
from stochsim.export_antimony import to_antimony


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
        st.download_button("Download Antimony (.ant)", data=antimony,
                           file_name="model.ant", mime="text/plain", key="export_ant",
                           help="Load it in Tellurium with te.loada(open('model.ant').read()).")

    st.markdown("### SBML (.xml)")
    st.caption("Arrives in milestone M12.")
