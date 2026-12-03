"""Single run tab (spec section 5, item 2). Added in M6.

End time, seed and a Run button; a species multiselect drives a Plotly step
plot; the run can be downloaded as CSV.

The model is the text in the Model tab's text box. It is checked again here
when Run is pressed, so a run always uses the text as it is now.

The finished run is kept in st.session_state, so choosing species in the
multiselect (which reruns the page) does not lose it.
"""

from __future__ import annotations

import streamlit as st

from stochsim.csv_output import run_to_csv
from stochsim.examples import EXAMPLE_MODEL
from stochsim import gillespie
from stochsim.gillespie import single_run
from stochsim.model import compile_model
from stochsim.plots import PLOT_ROW_LIMIT, is_thinned, step_plot
from ui.run_helpers import (runnable_model, seed_or_none, show_model_notes,
                             state_event_count)

DEFAULT_T_END = 100.0


def render() -> None:
    state = st.session_state
    st.subheader("Single run")
    st.caption("Simulates the model in the Model tab's text box once, "
               "with the Gillespie direct method.")

    left, right = st.columns(2)
    t_end = left.number_input(
        "End time", key="single_t_end", min_value=0.0, value=DEFAULT_T_END,
        help="The run goes from time 0 to this time, in the model's time units.")
    seed_text = right.text_input(
        "Seed (optional)", key="single_seed", value="",
        help="A whole number, e.g. 42. The same seed gives exactly the same run. "
             "Leave blank and a seed is chosen for you and shown, so the run "
             "can be repeated.")

    if st.button("Run", key="single_run", type="primary"):
        _run(state.get("model_text", EXAMPLE_MODEL), t_end, seed_text)

    result = state.get("single_result")
    if result is not None:
        _show(result)


def _run(model_text: str, t_end: float, seed_text: str) -> None:
    """Check the model, run it, and keep the result (or show what is wrong)."""
    state = st.session_state
    state.single_result = None

    seed_ok, seed = seed_or_none(seed_text)
    if not seed_ok:
        return
    checked = runnable_model(model_text)
    if checked is None:
        return

    run = single_run(compile_model(checked), t_end, seed)
    # Each run gets a new number, used in the multiselect's key: a new model
    # may have different species, and an old selection must not carry over.
    state.single_run_number = state.get("single_run_number", 0) + 1
    state.single_result = {
        "number": state.single_run_number,
        "run": run,
        "seed": seed,
        "t_end": t_end,
        "model_text": model_text,
        "state_events": state_event_count(checked),
        "warnings": [p.message for p in checked.warnings],
        "csv": run_to_csv(run),
    }


def _show(result: dict) -> None:
    state = st.session_state
    run = result["run"]

    if result["model_text"] != state.get("model_text"):
        st.info("The model text has changed since this run. Press Run to "
                "simulate the current model.")
    show_model_notes(result["state_events"], result["warnings"])

    firings = len(run.times) - 1
    seed_note = (f"Seed used: **{result['seed']}** (enter it in the Seed box to "
                 "repeat this exact run).")
    if run.stopped_at_cap:
        # Team decision, M6: runs stop at a firing limit.
        st.warning(
            f"**The run stopped early**, after {firings:,} reaction firings, at time "
            f"{run.times[-1]:.6g} of {result['t_end']:g} (the limit is "
            f"{gillespie.MAX_FIRINGS:,} firings per run). The model may be growing "
            "without limit: check its rate constants, or use a shorter end time. "
            "The plot and CSV show the run up to where it stopped. " + seed_note)
    else:
        st.success(f"Run finished: {firings:,} reaction firing{'s' if firings != 1 else ''} "
                   f"up to time {result['t_end']:g}. " + seed_note)

    chosen = st.multiselect(
        "Species to plot", options=run.species, default=run.species,
        key=f"single_species_{result['number']}",
        help="Choose which species appear in the plot.")
    if chosen:
        st.plotly_chart(step_plot(run, chosen, result["t_end"]),
                        key="single_plot", width="stretch")
        if is_thinned(run):
            st.caption(
                f"This run has {len(run.times):,} rows, more than "
                f"{PLOT_ROW_LIMIT:,}, so the plot is drawn from a thinned set of "
                "points that keeps every peak and dip. It looks the same at full "
                "size; zooming in far shows the thinned line. The CSV has every row.")
    else:
        st.info("Choose at least one species to plot.")

    st.download_button(
        "Download CSV", data=result["csv"],
        file_name=f"single_run_seed{result['seed']}.csv", mime="text/csv",
        key="single_csv",
        help="Columns: time, then one column per species. One row for the "
             "initial state and one row per reaction firing.")
