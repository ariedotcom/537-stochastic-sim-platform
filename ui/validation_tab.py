"""Validation tab (spec section 5, item 4). M10: V1 and V3.

One button per test V1–V5, each showing figures, statistics and PASS/FAIL.
V2 arrives in M11 and V4, V5 in M14. Each test uses its own fixed model and
seeds (stochsim/validation.py), not the Model tab's text. Results are kept
in st.session_state, so they stay on screen while other tabs are used.
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from stochsim import validation as v
from stochsim.examples import EXAMPLE_MODEL
from stochsim.plots import v1_histogram, v2_plot, v3_plot, z_plot


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _banner(passed: bool, text: str) -> None:
    (st.success if passed else st.error)(f"**{_verdict(passed)}**: {text}")


def render() -> None:
    state = st.session_state
    st.subheader("Validation")
    st.caption("Each test checks the simulator against known results (spec "
               "section 6). Tests use their own fixed models and seeds, so they "
               "give the same result every time.")
    st.info("**These tests do not use the model in the Model tab.** Each test runs "
            "its own fixed model, shown with the test below. Editing the Model tab "
            "has no effect here.")

    # ---- V1 ---------------------------------------------------------------
    st.markdown("### V1 · Steady-state spread")
    st.markdown(
        f"The V1 model (births at rate 10, deaths at rate 0.1 per molecule) is run "
        f"{v.V1_RUNS:,} times to t = {v.V1_T_END:g}. At steady state A follows a "
        "Poisson distribution with mean 100, whose variance equals its mean. "
        f"**Pass:** |variance/mean − 1| < {v.V1_RATIO_LIMIT:.3f} and "
        f"|mean − 100| < {v.V1_MEAN_LIMIT}.")
    _show_model("V1", v.V1_MODEL, "the V1 model from spec section 6")
    if st.button("Run V1", key="val_v1", type="primary",
                 help="About a minute: 1,000 runs to t = 200."):
        bar = st.progress(0.0, text="V1: run 0 of 1,000")
        last = [-1]

        def progress(done, total):
            if 100 * done // total != last[0]:
                last[0] = 100 * done // total
                bar.progress(done / total, text=f"V1: run {done:,} of {total:,}")

        start = time.perf_counter()
        state.val_v1_result = (v.run_v1(progress), time.perf_counter() - start)
        bar.empty()
    if state.get("val_v1_result"):
        _show_v1(*state.val_v1_result)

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
    _show_model("V2", v.V2_MODEL, "the V2 model from spec section 6, which is the "
                "spec's example model")
    reference = None
    if v.tellurium_available():
        st.caption("Tellurium is installed here, so V2 runs it directly.")
        ready = True
    else:
        st.caption("Tellurium is not installed here (it is not on the public app). "
                   "Run `python validation/tellurium_reference.py` on a computer with "
                   "Tellurium and upload the `tellurium_reference.csv` it writes.")
        upload = st.file_uploader("Tellurium reference CSV", type=["csv"], key="val_v2_csv")
        ready = upload is not None
        if upload is not None:
            try:
                species = v.compiled(v.V2_MODEL).species
                reference = v.read_reference_csv(upload.getvalue().decode("utf-8"), species)
            except (ValueError, UnicodeDecodeError) as problem:
                st.error(f"This file cannot be used: {problem}")
                ready = False
    if st.button("Run V2", key="val_v2", type="primary", disabled=not ready,
                 help="About 10 seconds."):
        start = time.perf_counter()
        state.val_v2_result = (v.run_v2(reference), time.perf_counter() - start)
    if state.get("val_v2_result"):
        _show_v2(*state.val_v2_result)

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
    _show_model("V3", EXAMPLE_MODEL, "the spec's example model (the same text the "
                "Model tab starts with)")
    if st.button("Run V3", key="val_v3", type="primary", help="A few seconds."):
        start = time.perf_counter()
        state.val_v3_result = (v.run_v3(), time.perf_counter() - start)
    if state.get("val_v3_result"):
        _show_v3(*state.val_v3_result)

    st.divider()

    # ---- V4, V5 -----------------------------------------------------------
    st.markdown("### V4 · Null event  ·  V5 · Event correctness")
    c1, c2 = st.columns(2)
    c1.button("Run V4", key="val_v4", disabled=True, help="Arrives in milestone M14.")
    c2.button("Run V5", key="val_v5", disabled=True, help="Arrives in milestone M14.")
    st.caption("Arrive in milestone M14 (need events, M13).")


def _show_model(test: str, text: str, description: str) -> None:
    """Show the exact model text a test runs, so it cannot be confused with
    the Model tab's model."""
    st.markdown(f"**Model used by {test}** ({description}):")
    st.code(text.strip(), language=None)


def _show_v1(result: v.V1Result, seconds: float) -> None:
    _banner(result.passed,
            f"variance/mean = {result.ratio:.4f} and mean = {result.mean:.3f} "
            f"({len(result.final_a):,} runs, seed {result.seed}, {seconds:.0f} s).")
    st.plotly_chart(v1_histogram(result), key="val_v1_plot", width="stretch")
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


def _show_v2(result: v.V2Result, seconds: float) -> None:
    a = result.agreement
    (m_within, m_worst, m_skip, m_used), (s_within, s_worst, s_skip, s_used) = (
        a.mean_summary, a.sd_summary)
    _banner(result.passed, f"means within |z| < 2 at {m_within:.1%} of points, SDs at "
                           f"{s_within:.1%} (reference: {result.source}, {seconds:.0f} s).")
    st.plotly_chart(v2_plot(result), key="val_v2_plot", width="stretch")
    st.caption("Solid lines and shaded bands: ours (mean ± 1 SD). Dashed lines and "
               "dotted edges: Tellurium.")
    st.plotly_chart(z_plot(result), key="val_v2_z", width="stretch")
    st.caption("z-scores at every time point after 0. Dashed lines: ±2; solid: ±4.")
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


def _show_v3(result: v.V3Result, seconds: float) -> None:
    _banner(result.passed, f"seed 42 reproduces its CSVs byte for byte, and seed 43 "
                           f"gives different ones ({seconds:.1f} s).")
    st.plotly_chart(v3_plot(result), key="val_v3_plot", width="stretch")
    st.caption("Species A in the three single runs. The two seed-42 runs lie exactly "
               "on top of each other (the dashed line runs along the thick one); "
               "seed 43 differs.")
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
