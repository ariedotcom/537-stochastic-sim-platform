"""Ensemble (spec section 5, item 3). Added in M9.

N, Δt, end time, seed, and a Run button with a progress bar. The result is
a plot of each species' mean with a shaded ±1 SD band, an overlay toggle
with a slider for the number of individual runs shown, and a CSV download.

Since the layout change after M16 it is drawn in two parts of the Simulate
tab: render_controls() in the control panel (inputs, Run, progress bar,
result banner, species to plot, individual-runs toggle and slider) and
render_figure() in the bottom-right quadrant (the plot and Download CSV).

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
from ui.run_helpers import (nothing_can_happen, runnable_model, seed_or_none,
                             show_model_notes)

DEFAULT_RUNS = 100
# Above this N, warn that the ensemble will take a long time (team decision,
# M16: there is no cap on N).
LARGE_N = 100_000
DEFAULT_DT = 0.5
DEFAULT_T_END = 100.0


def render_controls() -> None:
    """The Ensemble section of the control panel."""
    state = st.session_state
    st.markdown("#### Ensemble")
    st.caption("Runs the model N times and shows the mean and standard "
               "deviation (SD) of every species over time.")

    locked = busy.is_busy()
    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)
    n_runs = c1.number_input(
        "Number of runs N", key="ens_n", min_value=2, value=DEFAULT_RUNS, step=100, disabled=locked,
        help="How many independent runs. At least 2 (the SD needs N − 1 > 0). "
             "More runs give smoother means and SDs but take longer.")
    dt = c2.number_input(
        "Time step Δt", key="ens_dt", min_value=0.0, value=DEFAULT_DT, step=0.1, disabled=locked,
        format="%g",
        help="Runs are read off at times 0, Δt, 2Δt, … up to the end time. "
             f"At most {GRID_POINT_LIMIT:,} time points.")
    t_end = c3.number_input(
        "End time", key="ens_t_end", min_value=0.0, value=DEFAULT_T_END, disabled=locked,
        help="Each run goes from time 0 to this time, in the model's time units.")
    seed_text = c4.text_input(
        "Seed (optional)", key="ens_seed", value="", disabled=locked,
        help="A whole number, e.g. 42. The same seed gives exactly the same "
             "ensemble. Leave blank and a seed is chosen for you and shown.")

    if n_runs > LARGE_N:
        # Team decision (M16): no cap on N, but a warning for large values.
        st.warning(f"**N = {int(n_runs):,} is a large number of runs, so the ensemble "
                   "will take a long time.** For comparison, 10,000 runs of a small "
                   "model take about 2 minutes, so this may take "
                   f"{int(n_runs) / 10_000 * 2:,.0f} minutes or more. The progress bar "
                   "shows current run status.")

    if st.button("Run", key="ens_run", type="primary", disabled=locked):
        _start(model_tab.model_text(), int(n_runs), dt, t_end, seed_text)
    busy.slot("ensemble", _run)            # the progress bar appears here (M16)
    busy.stopped_note("ensemble", "The ensemble was stopped before it finished, "
                                  "so there is no result. Press Run to start again.")

    if state.get("ens_error"):
        st.error(state.ens_error)
    saved = state.get("ens_result")
    if saved is not None:
        _show_controls(saved)


def render_figure() -> None:
    """The bottom-right quadrant: the plot of the last ensemble."""
    st.markdown("#### Ensemble plot")
    saved = st.session_state.get("ens_result")
    if saved is None:
        st.caption("Press **Run** in the Ensemble section of the control panel "
                   "(bottom left) to see an ensemble here.")
        return
    _show_figure(saved)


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


def _show_controls(saved: dict) -> None:
    result = saved["result"]
    number = saved["number"]
    locked = busy.is_busy()

    if saved["model_text"] != model_tab.model_text():
        st.info("The model text has changed since this ensemble was run. Press "
                "Run to simulate the current model.")
    show_model_notes(saved["warnings"], saved["stuck"])
    st.success(
        f"Finished {result.n_runs:,} runs to time {result.t_end:g} in "
        f"{saved['seconds']:.1f} s ({len(result.grid):,} time points, Δt = "
        f"{result.dt:g}). Seed used: **{result.seed}** (enter it in the Seed box "
        "to repeat this exact ensemble).")

    # Each ensemble has its own keys: a new model may have different species.
    st.multiselect(
        "Species to plot", options=result.species, default=result.species,
        key=f"ens_species_{number}", help="Choose which species appear in the plot.",
        disabled=locked)
    kept = len(result.overlays)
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


def _show_figure(saved: dict) -> None:
    state = st.session_state
    result = saved["result"]
    number = saved["number"]
    chosen = state.get(f"ens_species_{number}", result.species)
    overlay_runs = 0
    if state.get(f"ens_overlay_{number}"):
        overlay_runs = state.get(f"ens_overlay_n_{number}", 0)

    if chosen:
        st.plotly_chart(ensemble_plot(result, chosen, overlay_runs),
                        key="ens_plot", width="stretch")
        note = "Lines: mean over all runs. Shaded bands: mean ± 1 SD."
        if overlays_thinned(result, len(chosen), overlay_runs):
            note += (" With this many runs, species and time points, individual "
                     "runs are drawn from a thinned set of points that keeps every "
                     "peak and dip (means and bands use every point).")
        st.caption(note)
    else:
        st.info("Choose at least one species to plot (Species to plot, in the "
                "control panel).")

    st.download_button(
        "Download CSV", data=saved["csv"],
        file_name=f"ensemble_seed{result.seed}_N{result.n_runs}.csv", mime="text/csv",
        key="ens_csv", disabled=busy.is_busy(),
        help="Columns: time, then mean and SD of each species. One row per time point.")
