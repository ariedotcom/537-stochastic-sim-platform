"""Validation tab (spec section 5, item 4). M10: V1 and V3.

One button per test V1–V5, each showing figures, statistics and PASS/FAIL.
V2 arrives in M11 and V4, V5 in M14. Each test uses its own fixed model and
seeds (stochsim/validation.py), not the Simulate tab's model text. Results are kept
in st.session_state, so they stay on screen while other tabs are used.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from stochsim import validation as v
from stochsim.examples import EXAMPLE_MODEL
from ui import busy
from stochsim.plots import (v1_histogram, v2_plot, v3_ensemble_plot, v3_plot, v4_plot, v5_plot, v5_z_plot,
                            z_plot)


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _banner(passed: bool, text: str) -> None:
    (st.success if passed else st.error)(f"**{_verdict(passed)}**: {text}")


def render() -> None:
    state = st.session_state
    locked = busy.is_busy()
    st.html(_STICKY_MODEL)
    st.subheader("Validation")
    st.caption("Each test checks the simulator against known results (spec "
               "section 6). Tests use their own fixed models and seeds, so they "
               "give the same result every time.")
    st.info("**These tests do not use the model in the Simulate tab.** Each test runs "
            "its own fixed model, shown with the test below. Editing the model text "
            "has no effect here.")

    # ---- V1 ---------------------------------------------------------------
    st.markdown("### V1 · Steady-state spread")
    st.markdown(
        f"The V1 model (births at rate 10, deaths at rate 0.1 per molecule) is run "
        f"{v.V1_RUNS:,} times to t = {v.V1_T_END:g}. At steady state A follows a "
        "Poisson distribution with mean 100, whose variance equals its mean. "
        f"**Pass:** |variance/mean − 1| < {v.V1_RATIO_LIMIT:.3f} and "
        f"|mean − 100| < {v.V1_MEAN_LIMIT}.")
    if st.button("Run V1", key="val_v1", type="primary", disabled=locked,
                 help="About a minute: 1,000 runs to t = 200."):
        state.val_v1_result = None
        busy.request("v1", "V1")
    busy.slot("v1", _run_v1)
    busy.stopped_note("v1", "V1 was stopped before it finished. Press Run V1 to start again.")
    _layout("V1", state.get("val_v1_result"),
            lambda: _show_model("V1", v.V1_MODEL, "the V1 model from spec section 6"),
            _v1_banner, _v1_figures, _v1_tables)

    st.divider()

    # ---- V2 ---------------------------------------------------------------
    st.markdown("### V2 · Agreement with Tellurium")
    st.markdown(
        f"Our simulator and Tellurium each run the model {v.V2_RUNS} times to "
        f"t = {v.V2_T_END:g} (Δt = {v.V2_DT:g}); Tellurium loads our Antimony export. "
        "At every time point after 0, the means and the SDs are compared as z-scores "
        "(the difference divided by its sampling error). **Pass:** for the means and "
        f"for the SDs, at least {v.AGREEMENT_WITHIN:.0%} of points have |z| < 2 and none "
        f"has |z| > {v.AGREEMENT_Z_LIMIT:g}. These marks were calibrated by simulation "
        "so that two agreeing simulators pass about 99% of the time (team decision, M11).")
    # Run comes first: nothing below it is needed to run V2 (team request).
    if st.button("Run V2", key="val_v2", type="primary", disabled=locked,
                 help="About 10 seconds."):
        state.val_v2_result = None
        busy.request("v2", "V2", reference=None)     # the built-in reference
    busy.slot("v2", _run_v2)
    busy.stopped_note("v2", "V2 was stopped before it finished. Press Run V2 to start again.")
    st.caption("V2 is judged against a Tellurium reference built into the app "
               f"(made with {v.BUILTIN_REFERENCE_MADE_WITH} by the script below), so "
               "Tellurium does not need to be installed. The reference and its script "
               "are below for checking; nothing needs to be downloaded to run V2.")
    # The reference download, the script and the optional upload go below the
    # model and figures (team request). The upload is read first, because the
    # V2 plot shows it, so the two parts are drawn into containers out of order.
    results, extras = st.container(), st.container()
    with extras:
        _reference_downloads(locked)
        user_reference = _user_reference_upload(locked)
    with results:
        _layout("V2", state.get("val_v2_result"),
                lambda: _show_model("V2", v.V2_MODEL, "the V2 model from spec section 6, "
                                    "which is the spec's example model"),
                _v2_banner, lambda r, sec: _v2_figures(r, sec, user_reference), _v2_tables)

    st.divider()

    # ---- V3 ---------------------------------------------------------------
    st.markdown("### V3 · Seed test")
    st.markdown(
        "The spec's example model is run with seed 42, again with seed 42, then "
        f"with seed 43: once as a single run (t_end = {v.V3_T_END:g}) and once as "
        f"an ensemble ({v.V3_ENSEMBLE_RUNS} runs, t_end = {v.V3_ENSEMBLE_T_END:g}, "
        f"Δt = {v.V3_ENSEMBLE_DT:g}), each time from scratch. **Pass:** both "
        "seed-42 CSVs are byte-identical to each other, and seed 43 gives a "
        "different CSV, for the single run and for the ensemble.")
    if st.button("Run V3", key="val_v3", type="primary", disabled=locked,
                 help="A few seconds."):
        state.val_v3_result = None
        busy.request("v3", "V3")
    busy.slot("v3", _run_v3)
    busy.stopped_note("v3", "V3 was stopped before it finished. Press Run V3 to start again.")
    _layout("V3", state.get("val_v3_result"),
            lambda: _show_model("V3", EXAMPLE_MODEL, "the spec's example model (the "
                                "same text the model text box starts with)"),
            _v3_banner, _v3_figures, _v3_tables)

    st.divider()

    # ---- V4 ---------------------------------------------------------------
    st.markdown("### V4 · Null event")
    st.markdown(
        f"The V1 model is run {v.V4_RUNS:,} times to t = {v.V4_T_END:g} (Δt = "
        f"{v.V4_DT:g}) with 49 events that change nothing (at times 1, 2, …, 49, "
        "k1 is set to itself), and again without events using an independent "
        "seed. If applying an event disturbed a run in any way, the two would "
        "differ. **Pass:** the agreement criterion (as in V2): for the means and "
        f"for the SDs, at least {v.AGREEMENT_WITHIN:.0%} of points have |z| < 2 and "
        f"none has |z| > {v.AGREEMENT_Z_LIMIT:g}.")
    if st.button("Run V4", key="val_v4", type="primary", disabled=locked,
                 help="About half a minute: 2 × 1,000 runs."):
        state.val_v4_result = None
        busy.request("v4", "V4")
    busy.slot("v4", _run_v4)
    busy.stopped_note("v4", "V4 was stopped before it finished. Press Run V4 to start again.")
    _layout("V4", state.get("val_v4_result"), _v4_model,
            _v4_banner, _v4_figures, _v4_tables)

    st.divider()

    # ---- V5 ---------------------------------------------------------------
    st.markdown("### V5 · Event correctness")
    st.markdown(
        f"The V1 model with the event `at time > 20: A = 0` is run {v.V5_RUNS:,} times "
        f"to t = {v.V5_T_END:g} (Δt = {v.V5_DT:g}). The model is linear, so its mean "
        "follows the exact ODE solution 100(1 − e^(−0.1t)) before t = 20 and "
        "100(1 − e^(−0.1(t − 20))) after it; any systematic gap is a bug. **Pass:** "
        "every run has A = 0 at t = 20, and the mean lies within 2 SE of the ODE at "
        f"≥ {v.V5_WITHIN:.0%} of points (spec section 6).")
    if st.button("Run V5", key="val_v5", type="primary", disabled=locked,
                 help="About 15 seconds: 1,000 runs."):
        state.val_v5_result = None
        busy.request("v5", "V5")
    busy.slot("v5", _run_v5)
    busy.stopped_note("v5", "V5 was stopped before it finished. Press Run V5 to start again.")
    _layout("V5", state.get("val_v5_result"),
            lambda: _show_model("V5", v.V5_MODEL, "the V1 model plus one event"),
            _v5_banner, _v5_figures, _v5_tables)


# ---- Layout of a test's results (team request, after M16) ------------------------
# As on the Simulate tab, the model and the figures are side by side, so both
# can be seen at once: PASS/FAIL banner on top, then [model | figures], then
# the tables.

MODEL_AND_FIGURES = [1, 2]

# The model column stays in view while the page scrolls past the figures
# beside it (most tests have two figures, taller than the window together).
_STICKY_MODEL = """<style>
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-val_model_"])
  > [data-testid="stColumn"]:first-child {
    position: sticky; top: 0.5rem; align-self: flex-start; }
</style>"""


def _layout(test, saved, model, banner, figures, tables) -> None:
    """saved is (result, seconds) or None; the other arguments draw parts."""
    if saved:
        banner(*saved)
    left, right = st.columns(MODEL_AND_FIGURES, gap="medium")
    with left.container(key=f"val_model_{test}"):
        model()
    with right:
        if saved:
            figures(*saved)
        else:
            st.caption(f"Press **Run {test}** above: its figures appear here, next "
                       "to the model.")
    if saved:
        tables(*saved)


# ---- The tests themselves, run with the page locked (ui/busy.py, M16) ------------

def _timed(key: str, run) -> None:
    """Run a test, keeping (result, seconds) in st.session_state[key]."""
    start = time.perf_counter()
    result = run()
    st.session_state[key] = (result, time.perf_counter() - start)


def _run_v1() -> None:
    bar = st.progress(0.0, text="V1: run 0 of 1,000")
    _timed("val_v1_result", lambda: v.run_v1(_progress(bar, "V1")))
    bar.empty()


def _run_v2(reference) -> None:
    with st.spinner("V2: running the simulator (the Tellurium reference is built in)…"):
        _timed("val_v2_result", lambda: v.run_v2(reference))


def _run_v3() -> None:
    with st.spinner("V3: running…"):
        _timed("val_v3_result", v.run_v3)


def _run_v4() -> None:
    bar = st.progress(0.0, text="V4: run 0 of 2,000")
    _timed("val_v4_result", lambda: v.run_v4(_progress(bar, "V4")))
    bar.empty()


def _run_v5() -> None:
    bar = st.progress(0.0, text="V5: run 0 of 1,000")
    _timed("val_v5_result", lambda: v.run_v5(_progress(bar, "V5")))
    bar.empty()


def _progress(bar, label):
    """A progress callback that updates the bar at most 100 times."""
    last = [-1]

    def update(done, total):
        if 100 * done // total != last[0]:
            last[0] = 100 * done // total
            bar.progress(done / total, text=f"{label}: run {done:,} of {total:,}")
    return update


def _v4_model() -> None:
    st.markdown("**Model used by V4** (the V1 model plus 49 events: "
                "`at time > 1: k1 = k1` … `at time > 49: k1 = k1`):")
    with st.expander("Show the full V4 model text"):
        st.code(v.V4_MODEL.strip(), language=None)


def _v4_banner(result: v.V4Result, seconds: float) -> None:
    a = result.agreement
    _banner(result.passed, f"means within |z| < 2 at {a.mean_summary[0]:.1%} of points, "
                           f"SDs at {a.sd_summary[0]:.1%} ({seconds:.0f} s).")


def _v4_figures(result: v.V4Result, seconds: float) -> None:
    st.plotly_chart(v4_plot(result), key="val_v4_plot", width="stretch")
    st.caption("Solid line and shaded band: with the 49 events. Dashed line and "
               "dotted edges: without events. They should lie on top of each other.")
    st.plotly_chart(z_plot(result), key="val_v4_z", width="stretch")
    st.caption("z-scores at every time point after 0. Dashed lines: ±2; solid: ±4.")


def _v4_tables(result: v.V4Result, seconds: float) -> None:
    a = result.agreement
    (m_within, m_worst, _, _), (s_within, s_worst, _, _) = a.mean_summary, a.sd_summary
    st.dataframe(pd.DataFrame({
        "Compared": ["means", "SDs"],
        "Points with |z| < 2": [f"{m_within:.1%}", f"{s_within:.1%}"],
        "Largest |z|": [f"{m_worst:.2f}", f"{s_worst:.2f}"],
        "Pass needs": [f"≥ {v.AGREEMENT_WITHIN:.0%} and ≤ {v.AGREEMENT_Z_LIMIT:g}"] * 2,
        "Result": [_verdict(a.mean_ok), _verdict(a.sd_ok)],
    }), hide_index=True)
    st.caption(f"Check that the events really fire: a run with events has "
               f"{result.event_rows} event rows (one at each of t = 1, …, 49).")


def _v5_banner(result: v.V5Result, seconds: float) -> None:
    _banner(result.passed, f"{result.runs_zero_at_20:,} of {result.n_runs:,} runs have "
                           f"A = 0 at t = 20, and the mean is within 2 SE of the ODE at "
                           f"{result.within:.1%} of points ({seconds:.0f} s).")


def _v5_figures(result: v.V5Result, seconds: float) -> None:
    st.plotly_chart(v5_plot(result), key="val_v5_plot", width="stretch")
    st.caption("Dark band: mean ± 2 SE (where the mean must lie, compared with the "
               "dashed exact ODE curve). Light band: the spread of single runs "
               "(± 1 SD), for orientation.")
    st.plotly_chart(v5_z_plot(result), key="val_v5_z", width="stretch")


def _v5_tables(result: v.V5Result, seconds: float) -> None:
    skipped = int(np.isnan(result.z).sum())
    used = int((~np.isnan(result.z)).sum())
    st.dataframe(pd.DataFrame({
        "Check": ["every run has A = 0 at t = 20",
                  "mean within 2 SE of the ODE"],
        "Value": [f"{result.runs_zero_at_20:,} of {result.n_runs:,} runs",
                  f"{result.within:.1%} of {used} points ({skipped} skipped)"],
        "Pass needs": ["all runs", f"≥ {v.V5_WITHIN:.0%}"],
        "Result": [_verdict(result.every_run_zero), _verdict(result.within >= v.V5_WITHIN)],
    }), hide_index=True)
    st.caption("Skipped points: t = 0 and t = 20, where the mean, the SD and the ODE "
               "are all exactly 0 (spec section 6, zero denominators; the every-run "
               "check covers t = 20).")


# The standalone script that makes V2's reference CSV (runs without the rest of
# this code, so users can download it and run it with Tellurium).
REFERENCE_SCRIPT = Path(__file__).resolve().parent.parent / "validation" / "tellurium_reference.py"


def _reference_downloads(locked: bool) -> None:
    """The built-in reference CSV, and the script that made it."""
    st.download_button("Download the built-in reference (tellurium_reference.csv)",
                       data=v.BUILTIN_REFERENCE.read_bytes(),
                       file_name="tellurium_reference.csv", mime="text/csv",
                       key="val_v2_reference", disabled=locked,
                       help="Means and SDs of 500 Tellurium runs at t = 0, 0.5, …, 50, "
                            "in the same format as the ensemble CSV.")
    script = REFERENCE_SCRIPT.read_text()
    with st.expander("Show the script that made the reference"):
        st.markdown(
            "A standalone Python script that needs only Tellurium. To make your "
            "own reference: `pip install tellurium`, then `python "
            "tellurium_reference.py` in a Terminal, in the script's folder (under a "
            "minute). It writes `tellurium_reference.csv` next to it.")
        # The download button sits just above the code box's copy button.
        _, download = st.columns([3, 1])
        download.download_button("Download script", data=script,
                                 file_name="tellurium_reference.py",
                                 mime="text/x-python", key="val_v2_script",
                                 disabled=locked, icon=":material/download:",
                                 width="stretch",
                                 help="Save the script as tellurium_reference.py.")
        st.code(script, language="python", height=420)   # scrolls inside


def _user_reference_upload(locked: bool):
    """Optional: the user's own Tellurium reference, plotted as a third set of
    lines but not used in the pass/fail calculation. Returns (grid, mean, sd)
    or None."""
    upload = st.file_uploader(
        "Optional: upload your own Tellurium reference CSV", type=["csv"],
        key="val_v2_csv", disabled=locked,
        help="For comparison only. It is not used in V2's pass/fail calculation, "
             "which always uses the built-in reference.")
    st.caption("**Optional, and not part of the test.** V2 passes or fails on the "
               "built-in reference only. An uploaded file (made with the script "
               "above) is added to the V2 plot as a third set of lines, "
               "\"(Tellurium, user)\".")
    if upload is None:
        return None
    try:
        species = v.compiled(v.V2_MODEL).species
        reference = v.read_reference_csv(upload.getvalue().decode("utf-8"), species)
    except (ValueError, UnicodeDecodeError, IndexError) as problem:
        st.error(f"This file cannot be used: {problem}")
        return None
    if not _has_v2_result():
        st.info(f"Loaded {upload.name}. Press **Run V2**: it will be plotted next "
                "to the built-in reference.")
    return reference


def _has_v2_result() -> bool:
    return bool(st.session_state.get("val_v2_result"))


def _show_model(test: str, text: str, description: str) -> None:
    """Show the exact model text a test runs, so it cannot be confused with
    the Simulate tab's model."""
    st.markdown(f"**Model used by {test}** ({description}):")
    st.code(text.strip(), language=None)


def _v1_banner(result: v.V1Result, seconds: float) -> None:
    _banner(result.passed,
            f"variance/mean = {result.ratio:.4f} and mean = {result.mean:.3f} "
            f"({len(result.final_a):,} runs, seed {result.seed}, {seconds:.0f} s).")


def _v1_figures(result: v.V1Result, seconds: float) -> None:
    st.plotly_chart(v1_histogram(result), key="val_v1_plot", width="stretch")


def _v1_tables(result: v.V1Result, seconds: float) -> None:
    st.dataframe(pd.DataFrame({
        "Statistic": ["mean of final A", "variance of final A", "variance / mean"],
        "Value": [f"{result.mean:.3f}", f"{result.variance:.3f}", f"{result.ratio:.4f}"],
        "Poisson(100)": ["100", "100", "1"],
        "Difference": [f"{result.mean - 100:+.3f}", "", f"{result.ratio - 1:+.4f}"],
        "Pass limit": [f"|difference| < {v.V1_MEAN_LIMIT}", "",
                       f"|difference| < {v.V1_RATIO_LIMIT:.4f}"],
        "Result": [_verdict(result.mean_ok), "", _verdict(result.ratio_ok)],
    }), hide_index=True)
    st.caption("A deviation of a few percent in variance/mean is expected: one "
               "standard error at N = 1,000 is about 4.5% (spec section 6).")


def _v2_banner(result: v.V2Result, seconds: float) -> None:
    a = result.agreement
    _banner(result.passed, f"means within |z| < 2 at {a.mean_summary[0]:.1%} of points, "
                           f"SDs at {a.sd_summary[0]:.1%} (reference: {result.source}, "
                           f"{seconds:.0f} s).")


def _v2_figures(result: v.V2Result, seconds: float, user_reference=None) -> None:
    st.plotly_chart(v2_plot(result, user_reference), key="val_v2_plot", width="stretch")
    note = ("Solid lines and shaded bands: the simulator (mean ± 1 SD). Dashed lines "
            "and dotted edges: the built-in Tellurium reference.")
    if user_reference is not None:
        note += (" Dash-dot lines and long-dash edges: your uploaded Tellurium "
                 "reference (not used in the pass/fail result). If it was made with "
                 "the same Tellurium version and seed as the built-in one, its lines "
                 "lie exactly on the dashed ones.")
    st.caption(note)
    st.plotly_chart(z_plot(result), key="val_v2_z", width="stretch")
    st.caption("z-scores at every time point after 0. Dashed lines: ±2; solid: ±4.")


def _v2_tables(result: v.V2Result, seconds: float) -> None:
    a = result.agreement
    (m_within, m_worst, m_skip, m_used), (s_within, s_worst, s_skip, s_used) = (
        a.mean_summary, a.sd_summary)
    st.dataframe(pd.DataFrame({
        "Compared": ["means", "SDs"],
        "Points with |z| < 2": [f"{m_within:.1%}", f"{s_within:.1%}"],
        "Largest |z|": [f"{m_worst:.2f}", f"{s_worst:.2f}"],
        "Points skipped": [m_skip, s_skip],
        "Points used": [m_used, s_used],
        "Pass needs": [f"≥ {v.AGREEMENT_WITHIN:.0%} and ≤ {v.AGREEMENT_Z_LIMIT:g}"] * 2,
        "Result": [_verdict(a.mean_ok), _verdict(a.sd_ok)],
    }), hide_index=True)
    st.caption("Skipped points are those where both simulators give the same value "
               "with zero spread, such as the boundary species X (spec section 6, "
               "zero denominators).")


def _v3_banner(result: v.V3Result, seconds: float) -> None:
    _banner(result.passed, f"seed 42 reproduces its CSVs byte for byte, and seed 43 "
                           f"gives different ones ({seconds:.1f} s).")


def _v3_figures(result: v.V3Result, seconds: float) -> None:
    st.markdown("**Single runs**")
    st.plotly_chart(v3_plot(result), key="val_v3_plot", width="stretch")
    st.caption("Species A in the three single runs. The two seed-42 runs lie exactly "
               "on top of each other (the dashed line runs along the thick one); "
               "seed 43 differs.")
    st.markdown(f"**Ensembles** ({v.V3_ENSEMBLE_RUNS} runs each)")
    st.plotly_chart(v3_ensemble_plot(result), key="val_v3_ens_plot", width="stretch")
    st.caption("Mean of species A in the three ensembles, each with its ± 1 SD band: "
               "blue shading and red cross-hatching for the two seed-42 ensembles, "
               "green shading for seed 43. The two seed-42 means and bands lie exactly "
               "on top of each other (the hatching sits precisely over the blue); "
               "seed 43's differ, though less than the single runs do, because "
               "averaging over runs smooths out chance.")


def _v3_tables(result: v.V3Result, seconds: float) -> None:
    rows = []
    for kind, checks in (("Single run", result.single), ("Ensemble", result.ensemble)):
        for n, check in enumerate(checks):
            rows.append({"CSV": kind, "Seed": f"{check.seed}" + (" (again)" if n == 1 else ""),
                         "Size (bytes)": f"{check.size:,}",
                         "SHA-256 fingerprint": check.sha256[:16] + "…"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.dataframe(pd.DataFrame({
        "Check": ["Single run: seed 42 twice identical", "Single run: seed 43 different",
                  "Ensemble: seed 42 twice identical", "Ensemble: seed 43 different"],
        "Result": [_verdict(result.single_same), _verdict(result.single_different),
                   _verdict(result.ensemble_same), _verdict(result.ensemble_different)],
    }), hide_index=True)
    st.caption("A SHA-256 fingerprint is a short code computed from every byte of a "
               "file: identical files have identical fingerprints, and changing a "
               "single byte changes it completely.")
