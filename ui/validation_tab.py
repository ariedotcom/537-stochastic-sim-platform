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
from stochsim.plots import v1_histogram, v3_plot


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

    # ---- V1 ---------------------------------------------------------------
    st.markdown("### V1 · Steady-state spread")
    st.markdown(
        f"The V1 model (births at rate 10, deaths at rate 0.1 per molecule) is run "
        f"{v.V1_RUNS:,} times to t = {v.V1_T_END:g}. At steady state A follows a "
        "Poisson distribution with mean 100, whose variance equals its mean. "
        f"**Pass:** |variance/mean − 1| < {v.V1_RATIO_LIMIT:.3f} and "
        f"|mean − 100| < {v.V1_MEAN_LIMIT}.")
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
    st.button("Run V2", key="val_v2", disabled=True,
              help="Arrives in milestone M11.")
    st.caption("Arrives in milestone M11 (needs the Antimony export).")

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
