"""Plotly figures (spec section 5). Single-run step plot (M6); ensemble
plots are added in M9."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from stochsim.gillespie import Run

# Plot thinning (team decision, M6). A run with more rows than this is drawn
# from at most 4 points per time slice, PLOT_SLICES slices in all. Sending a
# million-step line to the browser made the line fail to appear (M6 hand
# test, firing-cap model). Runs needed by the spec have about 4,100 rows at
# most, so they are never thinned. The CSV always has every row.
PLOT_ROW_LIMIT = 20_000
PLOT_SLICES = 5_000


def is_thinned(run: Run) -> bool:
    """True if step_plot draws a thinned version of this run."""
    return len(run.times) > PLOT_ROW_LIMIT


def thin_steps(times: np.ndarray, values: np.ndarray,
               slices: int = PLOT_SLICES) -> np.ndarray:
    """Rows to draw for one species of a long run (row numbers, in order).

    The time axis is cut into `slices` equal slices. In each slice we keep
    the first row, the row with the lowest count, the row with the highest
    count, and the last row. Every kept point is a real (time, count) pair
    of the run, every peak and dip is kept, and a slice is narrower than a
    screen pixel, so the picture looks the same as the full line.
    Zooming in far shows the thinned line; the CSV has every row.
    """
    n = len(times)
    span = times[-1] - times[0]
    if span <= 0:
        return np.array([0, n - 1]) if n > 1 else np.array([0])
    edges = times[0] + span * np.arange(1, slices) / slices
    starts = np.concatenate([[0], np.searchsorted(times, edges, side="left"), [n]])
    keep = []
    for start, stop in zip(starts[:-1], starts[1:]):
        if stop > start:
            part = values[start:stop]
            keep += [start, start + int(np.argmin(part)),
                     start + int(np.argmax(part)), stop - 1]
    return np.unique(keep)


def step_plot(run: Run, species: list[str], t_end: float) -> go.Figure:
    """Counts of the chosen species against time, drawn as steps.

    line_shape="hv": each count stays flat until the next firing, then
    jumps (spec section 5). For the plot only, the last state is repeated
    at t_end, because the counts stay as they are until the end of the run;
    without this, the last step would have no flat part. The CSV keeps
    exactly the recorded rows.

    If the run stopped at the firing cap, the lines are NOT extended: the
    state after the stop is unknown. A dashed line marks where it stopped.
    """
    times = run.times
    counts = run.counts
    if times[-1] < t_end and not run.stopped_at_cap:
        times = np.append(times, t_end)
        counts = np.vstack([counts, counts[-1]])

    figure = go.Figure()
    for name in species:
        column = run.species.index(name)
        x, y = times, counts[:, column]
        if is_thinned(run):
            rows = thin_steps(x, y)
            x, y = x[rows], y[rows]
        figure.add_trace(go.Scatter(
            x=x, y=y, name=name, mode="lines", line_shape="hv"))
    figure.update_layout(
        xaxis_title="Time", yaxis_title="Molecule count",
        legend_title="Species", hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10))
    figure.update_xaxes(range=[0, t_end])
    if run.stopped_at_cap:
        figure.add_vline(x=float(run.times[-1]), line_dash="dash",
                         annotation_text="run stopped (firing limit)")
    return figure
