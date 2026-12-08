"""M16 tests: long jobs lock the page (team decision, M16; ui/busy.py).

M16 hand test: during an ensemble, using another control (e.g. a Run button
in another tab) silently stopped the ensemble. Now, while a job runs, every
control is disabled and a banner offers a Stop button.
Run with:  pytest tests/test_m16_locking.py -v
"""

import pytest
from streamlit.runtime.scriptrunner_utils.exceptions import StopException
from streamlit.testing.v1 import AppTest

from ui import busy, ensemble_tab

V1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"
CONTROL_KINDS = ("button", "text_input", "number_input", "text_area", "multiselect",
                 "toggle", "slider", "selectbox", "segmented_control", "download_button")


def controls(app):
    for kind in CONTROL_KINDS:
        for element in getattr(app, kind):
            yield kind, element


def test_page_is_locked_while_a_job_is_waiting_or_running(monkeypatch):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_input(key="single_seed").set_value("1").run()
    app.button(key="single_run").click().run()           # a result to show while locked
    # Hold the next job before it runs, to look at the locked page.
    monkeypatch.setattr(busy, "run_pending", lambda: None)
    app.button(key="ens_run").click().run()
    assert not app.exception
    assert any("Running the ensemble" in i.value for i in app.info)
    unlocked = [(kind, getattr(e, "key", None) or getattr(e, "label", ""))
                for kind, e in controls(app) if not e.disabled]
    assert unlocked == [("button", "busy_stop")]         # only Stop can be used
    assert app.session_state["single_result"] is not None  # old results stay visible


def test_finished_job_unlocks_the_page():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.number_input(key="ens_n").set_value(20).run()
    app.button(key="ens_run").click().run()
    assert not app.exception
    assert app.session_state["ens_result"] is not None
    assert app.session_state["busy_job"] is None
    assert not app.button(key="ens_run").disabled and not app.text_area[0].disabled
    assert not any(b.key == "busy_stop" for b in app.button)  # no banner, no Stop


def test_stop_ends_the_job_and_says_so(monkeypatch):
    # Pressing Stop makes Streamlit interrupt the running job; imitate that.
    def interrupted(*args, **kwargs):
        raise StopException()
    monkeypatch.setattr(ensemble_tab, "run_ensemble", interrupted)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.button(key="ens_run").click().run()
    assert app.session_state["busy_job"] is None          # cleaned up
    app.run()                                              # the next page draw
    assert not app.exception
    assert any("The ensemble was stopped before it finished" in w.value
               for w in app.warning)
    assert app.session_state["ens_result"] is None
    assert not app.button(key="ens_run").disabled          # unlocked again
    app.run()
    assert not any("was stopped" in w.value for w in app.warning)   # shown once


def test_interrupted_job_without_clean_up_is_not_restarted():
    # Safety net: a job marked as started at the start of a page draw was
    # interrupted; it is cleared, not run again.
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.session_state["busy_job"] = {"name": "v1", "label": "V1", "args": {},
                                     "started": True}
    app.run()
    assert not app.exception
    assert app.session_state["busy_job"] is None
    assert any("V1 was stopped" in w.value for w in app.warning)


@pytest.mark.parametrize("button, result_key", [("val_v3", "val_v3_result"),
                                                ("single_run", "single_result")])
def test_other_jobs_run_through_the_lock_too(button, result_key):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.button(key=button).click().run()
    assert not app.exception
    assert app.session_state[result_key] is not None
    assert app.session_state["busy_job"] is None


def plot_options(app):
    return [b for b in app.get("popover") if b.proto.popover.label == "Plot options"]


def test_plot_options_are_greyed_out_while_a_job_runs(monkeypatch):
    # Team report after M16: the ensemble's Plot options could still be opened
    # during an ensemble. Both run panels always draw their Download CSV /
    # Plot options row, so the browser cannot keep showing an old, clickable one.
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    for options in plot_options(app):                    # nothing to plot yet
        assert options.proto.popover.disabled
    app.button(key="single_run").click().run()
    app.number_input(key="ens_n").set_value(20).run()
    app.button(key="ens_run").click().run()              # both have results
    assert [o.proto.popover.disabled for o in plot_options(app)] == [False, False]
    monkeypatch.setattr(busy, "run_pending", lambda: None)
    app.button(key="ens_run").click().run()              # locked, ensemble waiting
    assert not app.exception
    assert [o.proto.popover.disabled for o in plot_options(app)] == [True, True]
    assert app.download_button(key="ens_csv").disabled
    assert app.download_button(key="single_csv").disabled
