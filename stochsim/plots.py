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
    time_gridlines(figure, t_end)       # vertical gridlines, as on the ensemble plot
    if run.stopped_at_cap:
        figure.add_vline(x=float(run.times[-1]), line_dash="dash",
                         annotation_text="run stopped (firing limit)")
    return figure


# Vertical gridlines on the time axis (team requests, M16 and after): about
# five labelled times across the axis at "nice" steps (1, 2 or 5 × a power of
# ten), with each step between labels split into GRID_LINES_PER_LABEL parts
# by thinner lines, whatever the end time.
TIME_LABELS = 5
GRID_LINES_PER_LABEL = 5


def nice_step(span: float, labels: int = TIME_LABELS) -> float:
    """The smallest of 1, 2, 5 × 10^k that gives at most about `labels`
    steps across `span` (e.g. 100 -> 20, 1000 -> 200, 30 -> 10)."""
    raw = span / labels
    power = 10.0 ** np.floor(np.log10(raw))
    for multiple in (1, 2, 5, 10):
        if multiple * power >= raw * (1 - 1e-9):
            return float(multiple * power)
    return float(10 * power)


def time_gridlines(figure: go.Figure, t_end: float) -> None:
    """Time axis from 0 to t_end with labelled gridlines at nice steps and
    thinner gridlines splitting each step into GRID_LINES_PER_LABEL parts."""
    figure.update_xaxes(range=[0, t_end], showgrid=True)
    if t_end > 0:
        step = nice_step(t_end)
        figure.update_xaxes(
            tick0=0, dtick=step, gridcolor="rgba(128, 128, 128, 0.35)",
            minor=dict(tick0=0, dtick=step / GRID_LINES_PER_LABEL, showgrid=True,
                       gridcolor="rgba(128, 128, 128, 0.15)"))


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
    # Vertical gridlines, so time values can be read off the plot.
    time_gridlines(figure, float(grid[-1]))
    return figure


def v1_histogram(result) -> go.Figure:
    """V1 (spec section 6): histogram of final A, with the Poisson(100)
    distribution overlaid, scaled to the number of runs."""
    from stochsim.validation import V1_POISSON_MEAN, poisson_pmf

    values = result.final_a.astype(int)
    low, high = int(values.min()), int(values.max())
    k = np.arange(min(low, 60), max(high, 140) + 1)
    counts = np.array([(values == x).sum() for x in k])
    expected = len(values) * poisson_pmf(k, V1_POISSON_MEAN)

    figure = go.Figure()
    figure.add_trace(go.Bar(x=k, y=counts, name=f"Simulated ({len(values):,} runs)",
                            marker_color="rgba(99,110,250,0.6)"))
    figure.add_trace(go.Scatter(x=k, y=expected, name="Poisson(100), expected",
                                mode="lines", line=dict(color="black", width=2)))
    figure.update_layout(
        xaxis_title="Final A (at t = 200)", yaxis_title="Number of runs",
        bargap=0, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99))
    return figure


V3_STYLES = [dict(color="rgb(99,110,250)", width=4),
             dict(color="rgb(239,85,59)", width=1.5, dash="dash"),
             dict(color="rgba(0,160,120,0.8)", width=1.5)]
V3_NAMES = ["Seed 42 (first run)", "Seed 42 (second run)", "Seed 43"]


def v3_plot(result) -> go.Figure:
    """V3: species A in the three single runs. The two seed-42 runs should
    lie exactly on top of each other; seed 43 should differ."""
    figure = go.Figure()
    for run, style, name in zip(result.runs, V3_STYLES, V3_NAMES):
        a = run.species.index("A")
        figure.add_trace(go.Scatter(x=run.times, y=run.counts[:, a], name=name,
                                    mode="lines", line_shape="hv", line=style))
    figure.update_layout(xaxis_title="Time", yaxis_title="A (molecule count)",
                         margin=dict(l=10, r=10, t=30, b=10))
    return figure


def v3_ensemble_plot(result) -> go.Figure:
    """V3: mean of species A in the three ensembles, each with its ± 1 SD band:
    first seed-42 run shaded blue, second seed-42 run cross-hatched red (it
    should lie exactly over the blue), seed 43 shaded green. The two seed-42
    means should coincide; seed 43's should differ (a little: means vary
    less than single runs)."""
    bands = [dict(fillcolor="rgba(99,110,250,0.15)"),
             dict(fillcolor="rgba(0,0,0,0)",
                  fillpattern=dict(shape="x", fgcolor="rgba(239,85,59,0.55)",
                                   bgcolor="rgba(0,0,0,0)", size=8, solidity=0.15)),
             dict(fillcolor="rgba(0,160,120,0.15)")]
    figure = go.Figure()
    a = result.ensembles[0].species.index("A")
    # Bands are drawn first (underneath the lines), but legendrank lists the
    # means first in the legend, then the bands (team request).
    for k, (ens, band, name) in enumerate(zip(result.ensembles, bands, V3_NAMES)):
        m, sd = ens.mean[:, a], ens.sd[:, a]
        figure.add_trace(go.Scatter(x=ens.grid, y=m + sd, mode="lines", line=dict(width=0),
                                    showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=ens.grid, y=m - sd, mode="lines", line=dict(width=0),
                                    fill="tonexty", name=f"{name}: ± 1 SD",
                                    hoverinfo="skip", legendrank=1004 + k, **band))
    for k, (ens, style, name) in enumerate(zip(result.ensembles, V3_STYLES, V3_NAMES)):
        figure.add_trace(go.Scatter(x=ens.grid, y=ens.mean[:, a], name=f"{name}: mean",
                                    mode="lines", line=style, legendrank=1001 + k))
    figure.update_layout(xaxis_title="Time", yaxis_title="A (mean over runs)",
                         legend=dict(traceorder="normal"),
                         margin=dict(l=10, r=10, t=30, b=10))
    return figure


def compare_plot(grid, species, mean1, sd1, label1, mean2, sd2, label2,
                 full_legend: bool = False, third=None) -> go.Figure:
    """Two ensembles, mean ± 1 SD of each species: the first as solid lines
    with shaded bands, the second as dashed lines with dotted band edges.
    Used by V2 (ours vs Tellurium) and V4 (with vs without events).

    full_legend (V4, team request): the legend also lists each ± 1 SD band,
    the line entries say "mean", and the means are listed before the bands.
    third (V2, team request): an optional (mean, sd, label) drawn as
    dash-dot lines with long-dash band edges (the user's uploaded reference).
    """
    colours = qualitative.Plotly
    figure = go.Figure()
    t = grid
    mean_suffix = ": mean" if full_legend else ""
    for i, name in enumerate(species):
        colour = colours[i % len(colours)]
        r, g, b = hex_to_rgb(colour)
        rank = 1000 + 10 * i            # means rank + 1, + 2; bands + 3, + 4; third + 5, + 6
        m, s_ = mean1[:, i], sd1[:, i]
        figure.add_trace(go.Scatter(x=t, y=m + s_, mode="lines", line=dict(width=0),
                                    legendgroup=name, showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=t, y=m - s_, mode="lines", line=dict(width=0),
                                    fill="tonexty", fillcolor=f"rgba({r},{g},{b},0.15)",
                                    legendgroup=name, showlegend=full_legend,
                                    name=f"{name} ({label1}): ± 1 SD", legendrank=rank + 3,
                                    hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=t, y=m, mode="lines", name=f"{name} ({label1}){mean_suffix}",
                                    legendgroup=name, legendrank=rank + 1,
                                    line=dict(color=colour, width=2)))
        rm, rs = mean2[:, i], sd2[:, i]
        figure.add_trace(go.Scatter(x=t, y=rm, mode="lines", name=f"{name} ({label2}){mean_suffix}",
                                    legendgroup=name, legendrank=rank + 2,
                                    line=dict(color=colour, width=2, dash="dash")))
        for k, edge in enumerate((rm + rs, rm - rs)):
            figure.add_trace(go.Scatter(x=t, y=edge, mode="lines", legendgroup=name,
                                        showlegend=full_legend and k == 0,
                                        name=f"{name} ({label2}): ± 1 SD", legendrank=rank + 4,
                                        hoverinfo="skip",
                                        line=dict(color=colour, width=1, dash="dot")))
        if third is not None:
            um, us, label3 = third[0][:, i], third[1][:, i], third[2]
            figure.add_trace(go.Scatter(x=t, y=um, mode="lines",
                                        name=f"{name} ({label3}){mean_suffix}",
                                        legendgroup=name, legendrank=rank + 5,
                                        line=dict(color=colour, width=2, dash="dashdot")))
            for k, edge in enumerate((um + us, um - us)):
                figure.add_trace(go.Scatter(x=t, y=edge, mode="lines", legendgroup=name,
                                            showlegend=full_legend and k == 0,
                                            name=f"{name} ({label3}): ± 1 SD",
                                            legendrank=rank + 6, hoverinfo="skip",
                                            line=dict(color=colour, width=1,
                                                      dash="longdash")))
    figure.update_layout(xaxis_title="Time", yaxis_title="Molecule count (mean ± 1 SD)",
                         margin=dict(l=10, r=10, t=30, b=10))
    # Plotly reverses legends that contain a filled area; keep the ranks' order
    # (simulator / first set, then the second, then the third).
    figure.update_layout(legend=dict(traceorder="grouped"))
    return figure


def v2_plot(result, user_reference=None) -> go.Figure:
    """V2: our simulator (solid, shaded) against the built-in Tellurium
    reference (dashed, dotted edges); optionally also the user's uploaded
    Tellurium reference (dash-dot, long-dash edges), which is only plotted,
    not used in the pass/fail calculation."""
    third = None
    if user_reference is not None:
        _, user_mean, user_sd = user_reference
        third = (user_mean, user_sd, "Tellurium, user")
    return compare_plot(result.grid, result.species, result.ours_mean, result.ours_sd,
                        "simulator", result.ref_mean, result.ref_sd, "Tellurium",
                        third=third)


def v4_plot(result) -> go.Figure:
    """V4: with the 49 null events (solid) against without (dashed)."""
    return compare_plot(result.grid, result.species, result.with_mean, result.with_sd,
                        "with 49 events", result.without_mean, result.without_sd,
                        "without events", full_legend=True)


def z_plot(result) -> go.Figure:
    """V2: the z-scores of means and SDs at every grid point (t > 0), with the
    ±2 and ±4 lines of the agreement criterion."""
    colours = qualitative.Plotly
    t = result.grid[result.grid > 0]
    figure = go.Figure()
    for i, name in enumerate(result.species):
        colour = colours[i % len(colours)]
        for z, label, symbol in ((result.agreement.z_mean[:, i], "mean", "circle"),
                                 (result.agreement.z_sd[:, i], "SD", "x")):
            if np.all(np.isnan(z)):
                continue           # e.g. a boundary species: every point skipped
            figure.add_trace(go.Scatter(x=t, y=z, mode="markers", name=f"{name} {label}",
                                        marker=dict(color=colour, symbol=symbol, size=5)))
    for level, dash in ((2, "dash"), (-2, "dash"), (4, "solid"), (-4, "solid")):
        figure.add_hline(y=level, line_dash=dash, line_color="grey", line_width=1)
    figure.update_layout(xaxis_title="Time", yaxis_title="z", margin=dict(l=10, r=10, t=30, b=10))
    return figure


def v5_plot(result) -> go.Figure:
    """V5: mean of A with a ±2 SE band (SE = SD / sqrt(N)), against the exact
    ODE solution; plus each run's spread (±1 SD) for orientation."""
    t, m, sd = result.grid, result.mean, result.sd
    se = sd / np.sqrt(result.n_runs)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=t, y=m + sd, mode="lines", line=dict(width=0),
                                showlegend=False, hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=t, y=m - sd, mode="lines", line=dict(width=0),
                                fill="tonexty", fillcolor="rgba(99,110,250,0.12)",
                                name="runs: mean ± 1 SD", hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=t, y=m + 2 * se, mode="lines", line=dict(width=0),
                                showlegend=False, hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=t, y=m - 2 * se, mode="lines", line=dict(width=0),
                                fill="tonexty", fillcolor="rgba(99,110,250,0.45)",
                                name="mean ± 2 SE", hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=t, y=m, mode="lines", name=f"mean of {result.n_runs:,} runs",
                                line=dict(color="rgb(99,110,250)", width=2)))
    figure.add_trace(go.Scatter(x=t, y=result.ode, mode="lines", name="exact (ODE)",
                                line=dict(color="black", width=2, dash="dash")))
    figure.update_layout(xaxis_title="Time", yaxis_title="A (molecule count)",
                         margin=dict(l=10, r=10, t=30, b=10))
    return figure


def v5_z_plot(result) -> go.Figure:
    """V5: (mean − ODE) / SE at every grid point, with the ±2 lines."""
    figure = go.Figure(go.Scatter(x=result.grid, y=result.z, mode="markers",
                                  marker=dict(size=5), name="z"))
    for level in (2, -2):
        figure.add_hline(y=level, line_dash="dash", line_color="grey", line_width=1)
    figure.update_layout(xaxis_title="Time", yaxis_title="z = (mean − ODE) / SE",
                         margin=dict(l=10, r=10, t=30, b=10))
    return figure
