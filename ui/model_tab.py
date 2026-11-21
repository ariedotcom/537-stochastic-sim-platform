"""Model tab (spec section 5, item 1). M1 builds the form and the text box.

How the pieces fit together:
  * The four form tables are Streamlit data editors. Their contents are kept
    in st.session_state as pandas DataFrames, so they survive reruns.
  * After the reactions table is edited, any new species or rate constant is
    added to its table (stochsim.form.sync_tables).
  * The "Generate model text" button writes stochsim.form.generate_model_text
    into the text box. Information flows form -> text only: the form never
    reads the text box, so editing the text cannot change the form.

Coming later in this tab: file upload (.txt/.ant) and the "Check model"
button (M2/M3).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from stochsim.examples import EXAMPLE_MODEL
from stochsim.form import (
    EventRow,
    RateConstantRow,
    ReactionRow,
    SpeciesRow,
    generate_model_text,
    sync_tables,
)

REACTION_COLUMNS = ["name", "reactants", "products", "rate_constant"]
SPECIES_COLUMNS = ["name", "amount", "boundary"]
CONSTANT_COLUMNS = ["name", "value"]
EVENT_COLUMNS = ["condition", "assignments"]


# --------------------------------------------------------------------------
# Converting between DataFrames (what the editors use) and form rows
# --------------------------------------------------------------------------

def _text(cell) -> str:
    """A table cell as stripped text. Empty cells (None or NaN) become ""."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return ""
    return str(cell).strip()


def _empty_frame(columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="object") for c in columns})
    if "boundary" in columns:
        frame["boundary"] = frame["boundary"].astype("bool")
    return frame


def _reaction_rows(df: pd.DataFrame) -> list[ReactionRow]:
    return [ReactionRow(*(_text(r[c]) for c in REACTION_COLUMNS)) for _, r in df.iterrows()]


def _ticked(cell) -> bool:
    """A checkbox cell as True/False. An empty cell (new row) counts as unticked."""
    return False if cell is None or pd.isna(cell) else bool(cell)


def _species_rows(df: pd.DataFrame) -> list[SpeciesRow]:
    return [SpeciesRow(_text(r["name"]), _text(r["amount"]), _ticked(r["boundary"]))
            for _, r in df.iterrows()]


def _constant_rows(df: pd.DataFrame) -> list[RateConstantRow]:
    return [RateConstantRow(_text(r["name"]), _text(r["value"])) for _, r in df.iterrows()]


def _event_rows(df: pd.DataFrame) -> list[EventRow]:
    return [EventRow(_text(r["condition"]), _text(r["assignments"])) for _, r in df.iterrows()]


def _species_frame(rows: list[SpeciesRow]) -> pd.DataFrame:
    if not rows:
        return _empty_frame(SPECIES_COLUMNS)
    return pd.DataFrame([[r.name, r.amount, r.boundary] for r in rows], columns=SPECIES_COLUMNS)


def _constant_frame(rows: list[RateConstantRow]) -> pd.DataFrame:
    if not rows:
        return _empty_frame(CONSTANT_COLUMNS)
    return pd.DataFrame([[r.name, r.value] for r in rows], columns=CONSTANT_COLUMNS)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

def _init_state() -> None:
    state = st.session_state
    state.setdefault("reactions_df", _empty_frame(REACTION_COLUMNS))
    state.setdefault("species_df", _empty_frame(SPECIES_COLUMNS))
    state.setdefault("constants_df", _empty_frame(CONSTANT_COLUMNS))
    state.setdefault("events_df", _empty_frame(EVENT_COLUMNS))
    # The editors' keys include this number. Raising it gives the editors
    # fresh keys, so they redraw from the saved DataFrames (needed after rows
    # are added automatically).
    state.setdefault("form_version", 0)
    state.setdefault("model_text", EXAMPLE_MODEL)


# --------------------------------------------------------------------------
# Drawing the tab
# --------------------------------------------------------------------------

def render() -> None:
    _init_state()
    state = st.session_state
    version = state.form_version

    st.subheader("Enter a model with the form")
    st.caption("Fill in the tables, then press **Generate model text**. "
               "Species and rate constants typed into a reaction are added "
               "to their tables automatically.")

    st.markdown("**Reactions** (one per row)")
    reactions = st.data_editor(
        state.reactions_df,
        key=f"reactions_editor_{version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "name": st.column_config.TextColumn(
                "Name (optional)", help="e.g. J1. Unnamed reactions are named J1, J2, ... by position."),
            "reactants": st.column_config.TextColumn(
                "Reactants", help="e.g. A + B, 2 A, or leave blank for none. At most 2 molecules."),
            "products": st.column_config.TextColumn(
                "Products", help="Same format as reactants, e.g. C or 2 C. Blank for none."),
            "rate_constant": st.column_config.TextColumn(
                "Rate constant", help="Name of the rate constant, e.g. k1."),
        },
    )

    st.markdown("**Species**")
    species = st.data_editor(
        state.species_df,
        key=f"species_editor_{version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "name": st.column_config.TextColumn("Species", help="Species name, e.g. A."),
            "amount": st.column_config.TextColumn(
                "Initial amount", help="Whole number of molecules, e.g. 100 or 1e2."),
            "boundary": st.column_config.CheckboxColumn(
                "Fixed amount (boundary)", default=False,
                help="Tick if this species' count never changes (written as $X)."),
        },
    )

    st.markdown("**Rate constants**")
    constants = st.data_editor(
        state.constants_df,
        key=f"constants_editor_{version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "name": st.column_config.TextColumn("Rate constant", help="Name, e.g. k1."),
            "value": st.column_config.TextColumn(
                "Value", help="A number >= 0, e.g. 0.001 or 1e-3."),
        },
    )

    st.markdown("**Events** (one per row)")
    events = st.data_editor(
        state.events_df,
        key=f"events_editor_{version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "condition": st.column_config.TextColumn(
                "Condition", help="time > T, or species > threshold, e.g. time > 20 or A > 150."),
            "assignments": st.column_config.TextColumn(
                "Assignments", help="e.g. A = 0, or several separated by commas: A = 0, k1 = 2."),
        },
    )

    # Add any species / rate constants that were typed into the reactions.
    new_species, new_constants, changed = sync_tables(
        _reaction_rows(reactions), _species_rows(species), _constant_rows(constants))
    if changed:
        # Save every table as currently edited, then redraw the editors.
        state.reactions_df = reactions
        state.species_df = _species_frame(new_species)
        state.constants_df = _constant_frame(new_constants)
        state.events_df = events
        state.form_version += 1
        st.rerun()

    if st.button("Generate model text", type="primary",
                 help="Write the form's model into the text box below (replaces its contents)."):
        # Allowed because the text box below has not been drawn yet in this run.
        state.model_text = generate_model_text(
            _reaction_rows(reactions), _species_rows(species),
            _constant_rows(constants), _event_rows(events))

    st.divider()
    st.subheader("Model text")
    st.text_area(
        "Model text", key="model_text", height=360, label_visibility="collapsed",
        help="Model language of spec section 2. Editing this text does not change the form.")
