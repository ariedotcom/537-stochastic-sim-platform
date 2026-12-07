"""Single run (spec section 5, item 2). Added in M6.

Since the layout change after M16 it is drawn in two parts of the Simulate
tab: render_controls() in the control panel (end time, seed, Run, the
result banner, species to plot) and render_figure() in the top-right
quadrant (the Plotly step plot and Download CSV).

The model is the text in the model panel's text box. It is checked again
here when Run is pressed, so a run always uses the text as it is now.

The finished run is kept in st.session_state, so choosing species in the
multiselect (which reruns the page) does not lose it.
"""

from __future__ import annotations

import streamlit as st

from stochsim.csv_output import run_to_csv
from stochsim import gillespie
from stochsim.gillespie import single_run
from stochsim.model import compile_model
from stochsim.plots import PLOT_ROW_LIMIT, is_thinned, step_plot
from ui import busy, model_tab
from ui.run_helpers import (nothing_can_happen, runnable_model, seed_or_none,
                             show_model_notes)

DEFAULT_T_END = 100.0


def render_controls() -> None:
    """The Single run section of the control panel."""
    state = st.session_state
    st.markdown("#### Single run")
    st.caption("Simulates the model once, with the Gillespie direct method.")

    locked = busy.is_busy()
    left, right = st.columns(2)
    t_end = left.number_input(
        "End time", key="single_t_end", min_value=0.0, value=DEFAULT_T_END,
        disabled=locked,
        help="The run goes from time 0 to this time, in the model's time units.")
    seed_text = right.text_input(
        "Seed (optional)", key="single_seed", value="", disabled=locked,
        help="A whole number, e.g. 42. The same seed gives exactly the same run. "
             "Leave blank and a seed is chosen for you and shown, so the run "
             "can be repeated.")

    if st.button("Run", key="single_run", type="primary", disabled=locked):
        _start(model_tab.model_text(), t_end, seed_text)
    busy.slot("single", _run)              # long runs show their progress here (M16)
    busy.stopped_note("single", "The run was stopped before it finished, so there "
                                "is no result. Press Run to start again.")

    result = state.get("single_result")
    if result is not None:
        _show_controls(result)


def render_figure() -> None:
    """The top-right quadrant: the plot of the last single run."""
    st.markdown("#### Single run plot")
    result = st.session_state.get("single_result")
    if result is None:
        st.caption("Press **Run** in the Single run section of the control panel "
                   "(bottom left) to see a run here.")
        return
    _show_figure(result)


def _start(model_text: str, t_end: float, seed_text: str) -> None:
    """Run button: check the inputs now (problems are shown straight away),
    then lock the page and run (ui/busy.py)."""
    state = st.session_state
    state.single_result = None
    seed_ok, seed = seed_or_none(seed_text)
    if not seed_ok:
        return
    if runnable_model(model_text) is None:
        return
    busy.request("single", "the single run", model_text=model_text, t_end=t_end,
                 seed=seed)


def _run(model_text: str, t_end: float, seed: int) -> None:
    """The run itself, with the page locked; keeps the result for the next draw."""
    state = st.session_state
    checked = runnable_model(model_text)
    with st.spinner("Running…"):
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
        "warnings": [p.message for p in checked.warnings],
        "stuck": nothing_can_happen(checked),
        "csv": run_to_csv(run),
    }


def _show_controls(result: dict) -> None:
    state = st.session_state
    run = result["run"]

    if result["model_text"] != model_tab.model_text():
        st.info("The model text has changed since this run. Press Run to "
                "simulate the current model.")
    show_model_notes(result["warnings"], result["stuck"])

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

    st.multiselect(
        "Species to plot", options=run.species, default=run.species,
        key=_species_key(result), disabled=busy.is_busy(),
        help="Choose which species appear in the plot.")


def _species_key(result: dict) -> str:
    # Each run has its own key: a new model may have different species, and
    # an old selection must not carry over.
    return f"single_species_{result['number']}"


def _show_figure(result: dict) -> None:
    run = result["run"]
    chosen = st.session_state.get(_species_key(result), run.species)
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
        st.info("Choose at least one species to plot (Species to plot, in the "
                "control panel).")

    st.download_button(
        "Download CSV", data=result["csv"],
        file_name=f"single_run_seed{result['seed']}.csv", mime="text/csv",
        key="single_csv", disabled=busy.is_busy(),
        help="Columns: time, then one column per species. One row for the "
             "initial state and one row per reaction firing.")
