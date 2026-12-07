"""Long jobs lock the page (team decision, M16).

Why: Streamlit reruns the whole page whenever a control is used, and a rerun
stops whatever was running. During a long ensemble, pressing another Run
button or typing in the model text silently stopped the ensemble (M16 hand
test). So while a job runs, every control on the page is disabled, and a
banner at the top offers a Stop button, the only way to interrupt it.

How a job runs:
  1. A tab's Run button checks its inputs (errors are shown straight away)
     and calls request(): the job is recorded and the page is redrawn.
  2. On that redraw every control is drawn disabled (is_busy() is True), and
     each tab marks with slot() where its progress bar should appear.
  3. At the end of app.py, run_pending() runs the job in its slot, so all
     tabs are already drawn (locked) while it works.
  4. When it finishes, the job is cleared and the page is redrawn unlocked;
     the tab shows the result it stored in st.session_state.
If the user presses Stop, Streamlit interrupts the job; the `finally` below
clears it and records that it was stopped, and the tab says so.
"""

from __future__ import annotations

import streamlit as st

_JOB = "busy_job"          # {"name", "label", "args", "started"} or None
_STOPPED = "busy_stopped"  # name of a job the user stopped (shown once)
_SLOTS = "busy_slots"      # name -> (container, runner), for this page draw


def begin_page() -> None:
    """Call first in app.py, on every page draw."""
    state = st.session_state
    state[_SLOTS] = {}
    job = state.get(_JOB)
    if job is not None and job["started"]:
        # The job was interrupted without reaching its clean-up (safety net).
        state[_JOB] = None
        state[_STOPPED] = job["name"]


def is_busy() -> bool:
    """True while a job is waiting to run or running: draw controls disabled."""
    return st.session_state.get(_JOB) is not None


def request(name: str, label: str, **args) -> None:
    """Record a job and redraw the page (locked). Does not return."""
    st.session_state[_JOB] = {"name": name, "label": label, "args": args,
                              "started": False}
    st.rerun()


def slot(name: str, runner) -> None:
    """Mark where job `name` shows its progress; runner(**args) does the work."""
    st.session_state[_SLOTS][name] = (st.container(), runner)


def banner() -> None:
    """The "running" banner with its Stop button (top of the page, all tabs).

    It is always drawn as one container, empty when nothing runs. Otherwise
    the tabs below would move down when the banner appears, and Streamlit
    would reset them to the first tab (found in the M16 browser test).
    """
    holder = st.container()
    job = st.session_state.get(_JOB)
    if job is None:
        return
    # One row (message, then Stop), so the page grows as little as possible.
    message, stop = holder.columns([12, 1], vertical_alignment="center")
    message.info(f"**Running {job['label']}…** All controls are locked until it "
                 "finishes, because any change would interrupt it. You can still look "
                 "at the other tabs. Press **Stop** to stop it.")
    stop.button("Stop", key="busy_stop", help="Stop the job that is running.")
    # Pressing Stop redraws the page, which interrupts the job (see run_pending).


def stopped_note(name: str, text: str) -> None:
    """Show `text` once if the user stopped job `name`."""
    if st.session_state.get(_STOPPED) == name:
        st.warning(text)
        st.session_state[_STOPPED] = None


def run_pending() -> None:
    """Call last in app.py: run the waiting job, then redraw unlocked."""
    state = st.session_state
    job = state.get(_JOB)
    if job is None or job["started"]:
        return
    container, runner = state[_SLOTS][job["name"]]
    job["started"] = True
    finished = False
    try:
        with container:
            runner(**job["args"])
        finished = True
    finally:
        # Reached when the job finishes, and also when Stop interrupts it.
        state[_JOB] = None
        if not finished:
            state[_STOPPED] = job["name"]
    st.rerun()
