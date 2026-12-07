"""Simulate tab (layout change after M16, team request): the Model, Single
run and Ensemble tabs combined, so the model can be read and edited next to
the plots.

The tab is four quadrants. The left column is 1/3 of the width, the right
column 2/3:

    +----------------+--------------------------------+
    | Model panel    | Single run plot                |
    | (GUI / Text    | (plot, Download CSV)           |
    |  entry)        |                                |
    +----------------+--------------------------------+
    | Control panel  | Ensemble plot                  |
    | Single run,    | (plot, Download CSV)           |
    | then Ensemble  |                                |
    +----------------+--------------------------------+

Each quadrant is a box of fixed height that scrolls if its contents are
taller. The boxes are made first and filled afterwards: the control panel
is filled before the plots, because the plots use its species choices.
"""

from __future__ import annotations

import streamlit as st

from ui import ensemble_tab, model_tab, single_run_tab

QUADRANT_HEIGHT = 650   # pixels; each quadrant scrolls if its contents are taller

# Inside a box of fixed height, Streamlit lets elements shrink to fit, which
# squashed the model text box under the Check model button once the check
# result appeared (found in the browser test). Elements keep their own
# height instead, and the box scrolls.
_NO_SHRINK = """<style>
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] { flex-shrink: 0; }
</style>"""


def render() -> None:
    st.html(_NO_SHRINK)
    top_left, top_right = st.columns([1, 2])
    bottom_left, bottom_right = st.columns([1, 2])
    model_box = top_left.container(height=QUADRANT_HEIGHT, border=True)
    single_box = top_right.container(height=QUADRANT_HEIGHT, border=True)
    controls_box = bottom_left.container(height=QUADRANT_HEIGHT, border=True)
    ensemble_box = bottom_right.container(height=QUADRANT_HEIGHT, border=True)

    with model_box:
        model_tab.render()
    with controls_box:
        single_run_tab.render_controls()
        st.divider()
        ensemble_tab.render_controls()
    with single_box:
        single_run_tab.render_figure()
    with ensemble_box:
        ensemble_tab.render_figure()
