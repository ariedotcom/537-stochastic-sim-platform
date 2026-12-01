"""Plotly figures (spec section 5). Single-run step plot (M6); ensemble
plots are added in M9."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from stochsim.gillespie import Run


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
        figure.add_trace(go.Scatter(
            x=times, y=counts[:, column], name=name,
            mode="lines", line_shape="hv"))
    figure.update_layout(
        xaxis_title="Time", yaxis_title="Molecule count",
        legend_title="Species", hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10))
    figure.update_xaxes(range=[0, t_end])
    if run.stopped_at_cap:
        figure.add_vline(x=float(run.times[-1]), line_dash="dash",
                         annotation_text="run stopped (firing limit)")
    return figure
