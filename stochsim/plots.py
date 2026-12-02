"""Plotly figures (spec section 5): single-run step plot (M6) and ensemble
mean ± SD band plot with optional overlays (M9)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.colors import hex_to_rgb, qualitative

from stochsim.gillespie import Run

# Plot thinning (team decision, M6). A run with more rows than this is drawn
# from at most 4 points per time slice, PLOT_SLICES slices in all. Sending a
# million-step line to the browser made the line fail to appear (M6 hand
# test, firing-cap model). Runs needed by the spec have about 4,100 rows at
# most, so they are never thinned. The CSV always has every row.
PLOT_ROW_LIMIT = 20_000
PLOT_SLICES = 5_000

# Overlay thinning (team decision, M9). With a fine grid, 100 overlay runs of
# 5 species are 5 million points, which took 2 minutes to draw and then
# crashed the browser; even 500,000 points crashed it. So all overlay lines
# together get a budget of OVERLAY_POINT_BUDGET points, shared equally.
# A line longer than its share is thinned (keeping each slice's first,
# lowest, highest and last value). Mean lines and SD bands always use every
# grid point. Measured: 500 overlay lines of 101 points (50,000 in all) draw
# in about 5 s.
OVERLAY_POINT_BUDGET = 100_000


def overlay_points_per_line(result, n_species: int, overlay_runs: int) -> int:
    """How many points each overlay line may have within the budget."""
    lines = max(1, n_species * min(overlay_runs, len(result.overlays)))
    return max(4, OVERLAY_POINT_BUDGET // lines)


def overlays_thinned(result, n_species: int, overlay_runs: int) -> bool:
    """True if ensemble_plot draws thinned overlay lines for these choices."""
    return overlay_runs > 0 and len(result.grid) > overlay_points_per_line(
        result, n_species, overlay_runs)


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


def ensemble_plot(result, species: list[str], overlay_runs: int = 0) -> go.Figure:
    """Mean of each chosen species with a shaded ±1 SD band (spec section 5).

    overlay_runs > 0 also draws that many individual runs (the first ones
    kept, at most 100) as thin steps in the species' colour, underneath
    (thinned for display if they would exceed OVERLAY_POINT_BUDGET points).
    Hovering over a mean line shows the mean and SD at that grid time.
    The band is drawn exactly as mean − SD to mean + SD, so for small counts
    its lower edge can go below 0.
    """
    colours = qualitative.Plotly
    grid = result.grid
    overlay_runs = min(overlay_runs, len(result.overlays))
    thin = overlays_thinned(result, len(species), overlay_runs)
    slices = overlay_points_per_line(result, len(species), overlay_runs) // 4
    figure = go.Figure()
    for i, name in enumerate(species):
        s = result.species.index(name)
        colour = colours[i % len(colours)]
        r, g, b = hex_to_rgb(colour)
        mean, sd = result.mean[:, s], result.sd[:, s]

        for k in range(overlay_runs):
            x, y = grid, result.overlays[k, :, s]
            if thin:
                rows = thin_steps(x, y, slices)
                x, y = x[rows], y[rows]
            figure.add_trace(go.Scatter(
                x=x, y=y, mode="lines", line_shape="hv",
                line=dict(color=f"rgba({r},{g},{b},0.35)", width=0.8),
                legendgroup=name, showlegend=False, hoverinfo="skip"))
        # Band: an invisible upper edge, then the lower edge filled up to it.
        figure.add_trace(go.Scatter(
            x=grid, y=mean + sd, mode="lines", line=dict(width=0),
            legendgroup=name, showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(
            x=grid, y=mean - sd, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=f"rgba({r},{g},{b},0.2)",
            legendgroup=name, showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(
            x=grid, y=mean, mode="lines", name=name, legendgroup=name,
            line=dict(color=colour, width=2), customdata=sd,
            hovertemplate=f"{name}: mean %{{y:.4g}}, SD %{{customdata:.4g}}<extra></extra>"))
    figure.update_layout(
        xaxis_title="Time", yaxis_title="Molecule count (mean ± 1 SD)",
        legend_title="Species", hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10))
    figure.update_xaxes(range=[0, float(grid[-1])])
    return figure
