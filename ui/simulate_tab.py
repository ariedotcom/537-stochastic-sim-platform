"""Simulate tab (layout change after M16, team request): the Model, Single
run and Ensemble tabs combined, so the model can be read and edited next to
the plots.

Three panels that together fill the screen height, so the page does not
scroll. The left column is 1/4 of the width, the right column 3/4:

    +----------------+----------+---------------------+
    | Model panel    | Single   |  single-run plot    |
    | (GUI / Text    | controls |                     |
    |  entry)        +----------+---------------------+
    |                | Ensemble |  ensemble plot      |
    |                | controls |                     |
    +----------------+----------+---------------------+

Heights follow the browser window (CSS, below): the model panel is the full
height available, and the right panels share it (45% / 55%). In each run
panel the controls take the left part and scroll if they are taller than the
panel; the plot fills the right part at the panel's full height. If a panel's contents are still taller than the
panel (e.g. the GUI tables, or a very small window), that panel scrolls
inside itself; the page does not.
"""

from __future__ import annotations

import streamlit as st


# Height of everything above the panels (title row, tabs) plus a
# small margin below them, in pixels. The panels share the rest of the window.
TOP = 140
GAP = 16           # between the two right-hand panels
SINGLE_SHARE = 0.45  # of the right column's height; the ensemble panel (more
                     # controls) gets the rest
PANEL_PADDING = 26  # a run panel's padding (0.75rem) and border, top plus bottom
BANNER = 80        # the "Running …" banner (ui/busy.py): panels shrink by this
MIN_TEXT = 220    # the model text box never gets shorter than this
MIN_PLOT = 140     # plots never get smaller than this; the panel scrolls instead

_STYLE = f"""<style>
/* Page (applies to every tab): Streamlit's empty header bar is hidden (it
   overlapped the title once the space above the page was reduced), and
   there is less empty space above and below the content. */
[data-testid="stHeader"] {{ display: none !important; }}
/* The page script (ui/page_scripts.py) draws nothing: take no room for it. */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > script:only-child) {{
    display: none !important; }}
.stMainBlockContainer {{ padding-top: 1rem !important; padding-bottom: 0 !important; }}
/* A smaller page title, in one row with the "How to use" button (app.py). */
.stMainBlockContainer h1 {{ font-size: 1.75rem !important; padding: 0 !important; }}

/* Panel heights follow the window: --top is the room above the panels (more
   while a job runs, for the "Running …" banner). */
.stMain {{ --top: {TOP}px; }}
.stMain:has(.st-key-busy_stop) {{ --top: {TOP + BANNER}px; }}
.st-key-sim_model_panel {{ --h: calc(100vh - var(--top)); }}
.st-key-sim_single_panel {{ --h: calc((100vh - var(--top) - {GAP}px) * {SINGLE_SHARE}); }}
.st-key-sim_ensemble_panel {{ --h: calc((100vh - var(--top) - {GAP}px) * {1 - SINGLE_SHARE:.2f}); }}
/* "flex: 0 0 auto" stops Streamlit's layout from overriding the height. */
.st-key-sim_model_panel, .st-key-sim_single_panel, .st-key-sim_ensemble_panel {{
    height: var(--h) !important; flex: 0 0 auto !important; overflow-y: auto !important; }}

/* Model panel: the text box fills the height its neighbours leave. */
[data-testid="stLayoutWrapper"]:has(> .st-key-model_text_slot) {{
    flex: 1 1 0 !important; min-height: {MIN_TEXT}px; }}
.st-key-model_text_slot {{ height: 100%; }}

/* Run panels: the row of [controls | plot] fills the panel (its height minus
   the panel's padding and border); the controls scroll if they are taller,
   and the plot fills the right-hand column. */
.st-key-sim_single_panel > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"],
.st-key-sim_ensemble_panel > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"],
.st-key-single_controls, .st-key-ens_controls {{
    height: calc(var(--h) - {PANEL_PADDING}px) !important; }}
/* Run panels: thinner padding, and the controls closer together, so the
   plots are taller and the controls fit a small laptop screen. */
.st-key-sim_single_panel, .st-key-sim_ensemble_panel {{ padding: 0.75rem !important; }}
.st-key-single_controls, .st-key-ens_controls {{ gap: 0.5rem !important; }}
/* Number boxes in the run controls without their - / + buttons, so the
   narrow boxes show the whole number (arrow keys still step). */
.st-key-single_controls [data-testid="stNumberInputStepDown"],
.st-key-single_controls [data-testid="stNumberInputStepUp"],
.st-key-ens_controls [data-testid="stNumberInputStepDown"],
.st-key-ens_controls [data-testid="stNumberInputStepUp"] {{ display: none !important; }}
.st-key-single_controls, .st-key-ens_controls {{
    overflow-y: auto !important; flex: 0 0 auto !important; padding-right: 0.25rem; }}
.st-key-sim_single_panel [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
.st-key-sim_ensemble_panel [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{
    height: 100%; }}
.st-key-sim_single_panel [data-testid="stElementContainer"]:has(.stPlotlyChart),
.st-key-sim_ensemble_panel [data-testid="stElementContainer"]:has(.stPlotlyChart) {{
    flex: 1 1 0 !important; min-height: {MIN_PLOT}px; }}

/* Slimmer result banners inside the run panels. */
.st-key-sim_single_panel [data-testid="stAlertContainer"],
.st-key-sim_ensemble_panel [data-testid="stAlertContainer"] {{
    padding: 0.4rem 0.75rem !important; }}
.st-key-sim_single_panel [data-testid="stAlertContainer"] p,
.st-key-sim_ensemble_panel [data-testid="stAlertContainer"] p {{
    font-size: 0.875rem !important; }}
/* Elements keep their own height (Streamlit would otherwise squash them,
   e.g. the model text box); only the plots stretch. */
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {{ flex-shrink: 0; }}
</style>"""


# The model panel takes the left quarter (model lines are short), the run
# panels the rest.
MODEL_AND_RUNS = [1, 3]

# Inside each run panel: controls on the left, the plot on the right.
CONTROLS_AND_PLOT = [1, 2]

# The plots are short in a panel, so their legends go in one row above the
# plot instead of a column beside it (a column would need scrolling).
PANEL_LAYOUT = dict(
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                title_text=""),
    margin=dict(l=10, r=24, t=24, b=6))   # r: room for the last time label


def render() -> None:
    from ui import ensemble_tab, model_tab, single_run_tab   # they import PANEL_LAYOUT
    st.html(_STYLE)
    left, right = st.columns(MODEL_AND_RUNS)
    model_box = left.container(border=True, key="sim_model_panel")
    single_box = right.container(border=True, key="sim_single_panel")
    ensemble_box = right.container(border=True, key="sim_ensemble_panel")

    with model_box:
        model_tab.render()
    with single_box:
        single_run_tab.render_panel()
    with ensemble_box:
        ensemble_tab.render_panel()
