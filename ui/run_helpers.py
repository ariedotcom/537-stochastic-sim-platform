"""Shared by the Single run (M6) and Ensemble (M9) tabs: read the seed box
and check the model before a run, showing any problem to the user."""

from __future__ import annotations

import streamlit as st

from stochsim.checker import CheckedModel, check_model
from stochsim.seeds import new_seed, read_seed


def seed_or_none(seed_text: str) -> tuple[bool, int | None]:
    """(ok, seed). A blank box gives a fresh seed; a bad entry shows an error."""
    try:
        seed = read_seed(seed_text)
    except ValueError as problem:
        st.error(str(problem))
        return False, None
    return True, new_seed() if seed is None else seed


def runnable_model(model_text: str) -> CheckedModel | None:
    """The checked model, or None after telling the user why it cannot run."""
    checked = check_model(model_text)
    if not checked.ok:
        count = len(checked.errors)
        st.error(f"**The model has {count} error{'s' if count > 1 else ''}.** "
                 "Fix them in the Model tab (Check model shows them too).")
        for problem in checked.errors:
            st.markdown(f"- {problem.message}")
        return None
    if not checked.reactions:
        st.warning("The model has no reactions, so there is nothing to simulate.")
        return None
    return checked


def state_event_count(checked: CheckedModel) -> int:
    """How many events are state-triggered ("at A > c"), not yet applied."""
    return sum(event.trigger != "time" for event in checked.events)


def show_model_notes(state_events: int, warnings: list[str]) -> None:
    """Warnings shown with every result: state-triggered events not applied
    yet (until M15), and values not used by any reaction."""
    if state_events:
        # Fixed-time events are applied from M13; state-triggered ones from M15.
        st.warning(f"This model has {state_events} state-triggered event"
                   f"{'s' if state_events > 1 else ''} (such as \"at A > 150\"). These "
                   "are not applied yet (they are added in milestone M15), so this run "
                   "ignores them. Events at a fixed time (\"at time > 20\") are applied.")
    for message in warnings:
        st.warning(message)
