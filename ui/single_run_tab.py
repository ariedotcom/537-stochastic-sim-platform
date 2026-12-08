"""Single run (spec section 5, item 2). Added in M6.

Since the layout change after M16 it is a panel of the Simulate tab
(top right): the controls on the left (end time, seed, Run, Download CSV,
species to plot, the result banner) and the plot filling the right.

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
from ui.simulate_tab import CONTROLS_AND_PLOT, PANEL_LAYOUT
from ui.run_helpers import (nothing_can_happen, runnable_model, seed_or_none,
                             show_model_notes)

DEFAULT_T_END = 100.0


def render_panel() -> None:
    """The Single run panel: controls on the left, the plot filling the right."""
    state = st.session_state
    locked = busy.is_busy()
    result = state.get("single_result")

    left, right = st.columns(CONTROLS_AND_PLOT, gap="medium")
    with left.container(key="single_controls"):   # scrolls if taller than the panel
        st.markdown("##### Single run",
                    help="Simulates the model in the model panel once, with the "
                         "Gillespie direct method.")
        # Row 1: end time, seed, Run. Row 2: Download CSV, Plot options.
        # Compact, so the result banner below fits on a small laptop screen.
        c_end, c_seed, c_run = st.columns([1, 1, 0.8], vertical_alignment="bottom")
        t_end = c_end.number_input(
            "End time", key="single_t_end", min_value=0.0, value=DEFAULT_T_END,
            disabled=locked, format="%g",
            help="The run goes from time 0 to this time, in the model's time units.")
        seed_text = c_seed.text_input(
            "Seed", key="single_seed", value="", placeholder="optional",
            disabled=locked,
            help="Optional. A whole number, e.g. 42. The same seed gives exactly the "
                 "same run. Leave blank and a seed is chosen for you and shown, so "
                 "the run can be repeated.")
        run_pressed = c_run.button("Run", key="single_run", type="primary",
                                   disabled=locked, width="stretch")
        # Row 2 is always drawn (greyed out until there is a result), and the
        # banner has a fixed place: otherwise, while a job runs, the browser
        # kept showing the previous page's buttons there, still clickable
        # (found in the browser test after M16).
        c_csv, c_options = st.columns(2)
        c_csv.download_button(
            "Download CSV", data=result["csv"] if result else b"",
            file_name=f"single_run_seed{result['seed'] if result else ''}.csv",
            mime="text/csv", key="single_csv", disabled=locked or result is None,
            width="stretch",
            help="Columns: time, then one column per species. One row for the "
                 "initial state and one row per reaction firing.")
        # Plot display choices in a pop-up, so the controls fit the panel.
        with c_options.popover("Plot options", icon=":material/tune:", width="stretch",
                               disabled=locked or result is None,
                               help="Choose which species to plot."):
            if result is not None:
                st.multiselect(
                    "Species to plot", options=result["run"].species,
                    default=result["run"].species, key=_species_key(result),
                    disabled=locked, help="Choose which species appear in the plot.")
        if run_pressed:
            _start(model_tab.model_text(), t_end, seed_text)
        busy.slot("single", _run)          # long runs show their progress here (M16)
        busy.stopped_note("single", "The run was stopped before it finished, so "
                                    "there is no result. Press Run to start again.")
        banner = st.empty()
        if result is not None:
            with banner.container():
                _show_banner(result)

    with right:
        if result is None:
            st.caption("Press **Run** to simulate the model once; the plot appears here.")
        else:
            _show_plot(result)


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


def _show_banner(result: dict) -> None:
    run = result["run"]
    if result["model_text"] != model_tab.model_text():
        st.info("The model text has changed since this run. Press Run to "
                "simulate the current model.")
    show_model_notes(result["warnings"], result["stuck"])

    firings = len(run.times) - 1
    seed_note = f"Seed used: **{result['seed']}**."   # the Seed box's ? explains reuse
    if run.stopped_at_cap:
        # Team decision, M6: runs stop at a firing limit.
        st.warning(
            f"**The run stopped early**, after {firings:,} reaction firings, at time "
            f"{run.times[-1]:.6g} of {result['t_end']:g} (the limit is "
            f"{gillespie.MAX_FIRINGS:,} firings per run). The model may be growing "
            "without limit: check its rate constants, or use a shorter end time. "
            "The plot and CSV show the run up to where it stopped. " + seed_note)
    else:
        st.success(f"Run finished: {firings:,} firing{'s' if firings != 1 else ''} "
                   f"up to time {result['t_end']:g}. " + seed_note)


def _species_key(result: dict) -> str:
    # Each run has its own key: a new model may have different species, and
    # an old selection must not carry over.
    return f"single_species_{result['number']}"


def _show_plot(result: dict) -> None:
    run = result["run"]
    chosen = st.session_state.get(_species_key(result), run.species)
    if not chosen:
        st.info("Choose at least one species to plot.")
        return
    # height="stretch": the plot fills the rest of the panel (ui/simulate_tab.py).
    figure = step_plot(run, chosen, result["t_end"])
    figure.update_layout(**PANEL_LAYOUT)
    st.plotly_chart(figure,
                    key="single_plot", width="stretch", height="stretch")
    if is_thinned(run):
        st.caption(
            f"This run has {len(run.times):,} rows, more than "
            f"{PLOT_ROW_LIMIT:,}, so the plot is drawn from a thinned set of "
            "points that keeps every peak and dip. It looks the same at full "
            "size; zooming in far shows the thinned line. The CSV has every row.")
