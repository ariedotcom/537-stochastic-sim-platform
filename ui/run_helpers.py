"""Shared by the Single run (M6) and Ensemble (M9) sections: read the seed box
and check the model before a run, showing any problem to the user."""

from __future__ import annotations

import streamlit as st

from stochsim.checker import CheckedModel, check_model
from stochsim.model import compile_model, propensities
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
                 f"Fix {'them' if count > 1 else 'it'} in the model panel (Check model "
                 f"shows {'them' if count > 1 else 'it'} too).")
        for problem in checked.errors:
            st.markdown(f"- {problem.message}")
        return None
    if not checked.reactions:
        st.warning("The model has no reactions, so there is nothing to simulate.")
        return None
    return checked


def nothing_can_happen(checked: CheckedModel) -> bool:
    """True if no reaction can ever fire: every propensity is 0 at the start
    and no event could change that (M16: explain "0 firings" to the user)."""
    if checked.events:
        return False
    compiled = compile_model(checked)
    return not propensities(compiled, compiled.x0).any()


def show_model_notes(warnings: list[str], stuck: bool = False) -> None:
    """Notes shown with every result: a model in which nothing can happen
    (M16), and values not used by any reaction."""
    if stuck:
        st.info("No reaction can fire in this model: at the start, every reaction "
                "is missing what it needs (a reactant with amount 0, or a rate "
                "constant of 0), so the amounts never change. Check the initial "
                "amounts and rate constants in the model panel.")
    for message in warnings:
        st.warning(message)
