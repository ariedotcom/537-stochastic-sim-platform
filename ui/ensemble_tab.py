"""Ensemble (spec section 5, item 3). Added in M9.

N, Δt, end time, seed, and a Run button with a progress bar. The result is
a plot of each species' mean with a shaded ±1 SD band, an overlay toggle
with a slider for the number of individual runs shown, and a CSV download.

Since the layout change after M16 it is a panel of the Simulate tab
(bottom right): the controls on the left (inputs, Run, Download CSV,
progress bar, species, individual runs, the result banner) and the plot
filling the right.

The model is the text in the model panel's text box, checked again when Run
is pressed. The finished ensemble is kept in st.session_state, so changing the
plot controls does not rerun it.
"""

from __future__ import annotations

import time

import streamlit as st

from stochsim.csv_output import ensemble_to_csv
from stochsim.ensemble import GRID_POINT_LIMIT, EnsembleStopped, run_ensemble
from stochsim.model import compile_model
from stochsim.plots import ensemble_plot, overlays_thinned
from ui import busy, model_tab
from ui.simulate_tab import CONTROLS_AND_PLOT, PANEL_LAYOUT
from ui.run_helpers import (nothing_can_happen, runnable_model, seed_or_none,
                             show_model_notes)

DEFAULT_RUNS = 100
# Above this N, warn that the ensemble will take a long time (team decision,
# M16: there is no cap on N).
LARGE_N = 100_000
DEFAULT_DT = 0.5
DEFAULT_T_END = 100.0


def render_panel() -> None:
    """The Ensemble panel: controls on the left, the plot filling the right."""
    state = st.session_state
    locked = busy.is_busy()
    saved = state.get("ens_result")

    left, right = st.columns(CONTROLS_AND_PLOT, gap="medium")
    with left.container(key="ens_controls"):      # scrolls if taller than the panel
        st.markdown("##### Ensemble",
                    help="Runs the model in the model panel N times and shows the "
                         "mean and standard deviation (SD) of every species over "
                         "time. In the plot, lines are the mean over all runs and "
                         "shaded bands are mean ± 1 SD.")
        c1, c2 = st.columns(2)
        n_runs = c1.number_input(
            "Number of runs N", key="ens_n", min_value=2, value=DEFAULT_RUNS, step=100,
            disabled=locked,
            help="How many independent runs. At least 2 (the SD needs N − 1 > 0). "
                 "More runs give smoother means and SDs but take longer.")
        dt = c2.number_input(
            "Time step Δt", key="ens_dt", min_value=0.0, value=DEFAULT_DT, step=0.1,
            disabled=locked, format="%g",
            help="Runs are read off at times 0, Δt, 2Δt, … up to the end time. "
                 f"At most {GRID_POINT_LIMIT:,} time points.")
        # Row 2: end time, seed, Run. Row 3: Download CSV, Plot options.
        # Compact, so the result banner below fits on a small laptop screen.
        c3, c4, c_run = st.columns([1, 1, 0.8], vertical_alignment="bottom")
        t_end = c3.number_input(
            "End time", key="ens_t_end", min_value=0.0, value=DEFAULT_T_END,
            disabled=locked, format="%g",
            help="Each run goes from time 0 to this time, in the model's time units.")
        seed_text = c4.text_input(
            "Seed", key="ens_seed", value="", placeholder="optional", disabled=locked,
            help="Optional. A whole number, e.g. 42. The same seed gives exactly the "
                 "same ensemble. Leave blank and a seed is chosen for you and shown.")
        run_pressed = c_run.button("Run", key="ens_run", type="primary",
                                   disabled=locked, width="stretch")
        if n_runs > LARGE_N:
            # Team decision (M16): no cap on N, but a warning for large values.
            st.warning(f"**N = {int(n_runs):,} is a large number of runs, so the "
                       "ensemble will take a long time.** For comparison, 10,000 runs "
                       "of a small model take about 2 minutes, so this may take "
                       f"{int(n_runs) / 10_000 * 2:,.0f} minutes or more. The progress "
                       "bar shows current run status.")
        # Row 3 is always drawn (greyed out until there is a result), and the
        # banner has a fixed place: otherwise, while a job runs, the browser
        # kept showing the previous page's buttons there, still clickable
        # (found in the browser test after M16).
        c_csv, c_options = st.columns(2)
        result = saved["result"] if saved else None
        c_csv.download_button(
            "Download CSV", data=saved["csv"] if saved else b"",
            file_name=(f"ensemble_seed{result.seed}_N{result.n_runs}.csv" if saved
                       else "ensemble.csv"),
            mime="text/csv", key="ens_csv", disabled=locked or saved is None,
            width="stretch",
            help="Columns: time, then mean and SD of each species. One row per "
                 "time point.")
        # Plot display choices in a pop-up, so the controls fit the panel.
        with c_options.popover("Plot options", icon=":material/tune:", width="stretch",
                               disabled=locked or saved is None,
                               help="Choose species, and show individual runs."):
            if saved is not None:
                _show_plot_controls(saved)
        if run_pressed:
            _start(model_tab.model_text(), int(n_runs), dt, t_end, seed_text)
        busy.slot("ensemble", _run)        # the progress bar appears here (M16)
        busy.stopped_note("ensemble", "The ensemble was stopped before it finished, "
                                      "so there is no result. Press Run to start again.")
        if state.get("ens_error"):
            st.error(state.ens_error)
        banner = st.empty()
        if saved is not None:
            with banner.container():
                _show_banner(saved)

    with right:
        if saved is None:
            st.caption("Press **Run** to simulate the model N times; the plot appears here.")
        else:
            _show_plot(saved)


def _start(model_text: str, n_runs: int, dt: float, t_end: float, seed_text: str) -> None:
    """Run button: check the inputs now (problems are shown straight away),
    then lock the page and run the ensemble (ui/busy.py)."""
    state = st.session_state
    state.ens_result = None
    state.ens_error = None
    seed_ok, seed = seed_or_none(seed_text)
    if not seed_ok:
        return
    if runnable_model(model_text) is None:
        return
    busy.request("ensemble", f"the ensemble ({n_runs:,} runs)", model_text=model_text,
                 n_runs=n_runs, dt=dt, t_end=t_end, seed=seed)


def _run(model_text: str, n_runs: int, dt: float, t_end: float, seed: int) -> None:
    """The ensemble itself, run with the page locked. Stores its result (or
    its error message) in st.session_state for the next page draw."""
    state = st.session_state
    checked = runnable_model(model_text)

    bar = st.progress(0.0, text=f"Run 0 of {n_runs:,}")
    last_percent = [-1]

    def progress(done: int, total: int) -> None:
        # Update the bar only when the whole percentage changes (at most 100
        # updates, however large N is).
        percent = 100 * done // total
        if percent != last_percent[0]:
            last_percent[0] = percent
            bar.progress(done / total, text=f"Run {done:,} of {total:,}")

    start = time.perf_counter()
    try:
        result = run_ensemble(compile_model(checked), n_runs, t_end, dt, seed, progress)
    except (EnsembleStopped, ValueError) as problem:
        bar.empty()
        state.ens_error = str(problem)     # shown after the page is unlocked
        return
    seconds = time.perf_counter() - start
    bar.empty()

    state.ens_number = state.get("ens_number", 0) + 1
    state.ens_result = {
        "number": state.ens_number,
        "result": result,
        "seconds": seconds,
        "model_text": model_text,
        "warnings": [p.message for p in checked.warnings],
        "stuck": nothing_can_happen(checked),
        "csv": ensemble_to_csv(result),
    }


def _show_plot_controls(saved: dict) -> None:
    """Species to plot and individual runs."""
    result = saved["result"]
    number = saved["number"]
    locked = busy.is_busy()
    kept = len(result.overlays)
    # Each ensemble has its own keys: a new model may have different species.
    st.multiselect(
        "Species to plot", options=result.species, default=result.species,
        key=f"ens_species_{number}", help="Choose which species appear in the plot.",
        disabled=locked)
    show_runs = st.toggle(
        "Show individual runs", key=f"ens_overlay_{number}", value=False,
        disabled=locked,
        help=f"Draw individual runs as thin lines under the mean. The first "
             f"{kept} runs are kept for this.")
    if show_runs:
        st.slider(
            "Number of runs shown", key=f"ens_overlay_n_{number}",
            min_value=1, max_value=kept, value=min(10, kept), disabled=locked,
            help="How many individual runs to draw.")


def _show_banner(saved: dict) -> None:
    result = saved["result"]
    if saved["model_text"] != model_tab.model_text():
        st.info("The model text has changed since this ensemble was run. Press "
                "Run to simulate the current model.")
    show_model_notes(saved["warnings"], saved["stuck"])
    st.success(
        f"Finished {result.n_runs:,} runs in {saved['seconds']:.1f} s (time 0–"
        f"{result.t_end:g}, Δt = {result.dt:g}). Seed used: **{result.seed}**.")


def _show_plot(saved: dict) -> None:
    state = st.session_state
    result = saved["result"]
    number = saved["number"]
    chosen = state.get(f"ens_species_{number}", result.species)
    overlay_runs = 0
    if state.get(f"ens_overlay_{number}"):
        overlay_runs = state.get(f"ens_overlay_n_{number}", 0)
    if not chosen:
        st.info("Choose at least one species to plot.")
        return
    # height="stretch": the plot fills the rest of the panel (ui/simulate_tab.py).
    figure = ensemble_plot(result, chosen, overlay_runs)
    figure.update_layout(**PANEL_LAYOUT)
    st.plotly_chart(figure,
                    key="ens_plot", width="stretch", height="stretch")
    # "Lines: mean, bands: ± 1 SD" is in the Ensemble heading's help and the
    # y-axis title, so the plot keeps that line of height.
    if overlays_thinned(result, len(chosen), overlay_runs):
        st.caption("With this many runs, species and time points, individual "
                   "runs are drawn from a thinned set of points that keeps every "
                   "peak and dip (means and bands use every point).")
