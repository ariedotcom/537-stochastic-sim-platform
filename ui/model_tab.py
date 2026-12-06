"""Model tab (spec section 5, item 1). M1 builds the form and the text box.

How the pieces fit together:
  * The four form tables are Streamlit data editors. Their contents are kept
    in st.session_state as pandas DataFrames, so they survive reruns.
  * After the reactions table is edited, any new species or rate constant is
    added to its table (stochsim.form.sync_tables).
  * The "Generate model text" button writes stochsim.form.generate_model_text
    into the text box. Information flows form -> text only: the form never
    reads the text box, so editing the text cannot change the form.

The "Check model" button (M2, M3) checks the text box and shows either all
errors, or the species with initial amounts, rate constants, reactions,
events and any warnings (spec section 5). From M4 the reactions table also
shows each propensity, and the stoichiometry matrix is shown.

File upload (spec section 5, added after M16): a .txt file is read into the
text box, replacing its contents, and is then checked like typed text. It
must use our model language (spec section 2). Team decision: .ant files are
not offered (the spec lists .txt/.ant), because the Export tab's .ant file is
full Antimony, which the model language does not accept.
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
    format_rate_constant,
    generate_model_text,
    reaction_problems,
    sync_tables,
)
from stochsim.checker import CheckedModel, check_model
from ui import busy
from stochsim.model import compile_model, propensities, propensity_formula
from stochsim.parser import format_counts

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


def _plain_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Give a table the plain row index 0, 1, 2, ...

    Needed because Streamlit shows any other kind of index as an extra,
    editable first column that must be filled in. A new row with that cell
    empty is never sent back to Python, so its species were not added to
    the tables (bug found in M1 hand test, part B step 1).
    """
    frame = frame.reset_index(drop=True)
    # Show empty text cells as blank rather than a grey "None".
    text_columns = [c for c in frame.columns if c != "boundary"]
    frame[text_columns] = frame[text_columns].astype("object").where(
        frame[text_columns].notna(), "")
    return frame


def _empty_frame(columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="object") for c in columns},
                         index=pd.RangeIndex(0))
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
    # The species and rate-constant editors' keys include this number.
    # Raising it gives those two editors fresh keys, so they redraw from the
    # saved DataFrames (needed after rows are added automatically).
    # The reactions and events editors keep fixed keys and are never
    # redrawn, so typing in them is never interrupted.
    state.setdefault("tables_version", 0)
    state.setdefault("model_text", EXAMPLE_MODEL)
    # Becomes True the first time Generate is pressed (stricter messages).
    state.setdefault("generate_pressed", False)


# --------------------------------------------------------------------------
# Drawing the tab
# --------------------------------------------------------------------------

def render() -> None:
    _init_state()
    state = st.session_state
    version = state.tables_version

    st.subheader('Enter a model with the form, or enter one directly into the '
                 '"Model text" box below')
    st.caption("Fill in the tables, then press **Generate model text**. "
               "Species and rate constants typed into a reaction are added "
               "to their tables automatically.")

    st.markdown("**Reactions** (one per row)")
    reactions = st.data_editor(
        state.reactions_df,
        disabled=busy.is_busy(),
        key="reactions_editor",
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

    # Messages about reaction cells that cannot be read go here, just under
    # the reactions table. The box is filled in further down, once we know
    # whether Generate has been pressed.
    reaction_messages = st.container()

    st.markdown("**Species**")
    species = st.data_editor(
        state.species_df,
        disabled=busy.is_busy(),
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
        disabled=busy.is_busy(),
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
        disabled=busy.is_busy(),
        key="events_editor",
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
        # Save the two tables as currently edited plus the new rows, then
        # redraw just those two editors.
        state.species_df = _plain_index(_species_frame(new_species))
        state.constants_df = _plain_index(_constant_frame(new_constants))
        state.tables_version += 1
        st.rerun()

    if st.button("Generate model text", type="primary", disabled=busy.is_busy(),
                 help="Write the form's model into the text box below (replaces its contents)."):
        # Allowed because the text box below has not been drawn yet in this run.
        # From now on, also flag rows whose rate constant is missing even if
        # their reactants or products are blank (see reaction_problems).
        state.generate_pressed = True
        state.model_text = generate_model_text(
            _reaction_rows(reactions), _species_rows(species),
            _constant_rows(constants), _event_rows(events))

    # Reaction cells that cannot be read are still written into the text as
    # typed when Generate is pressed; these messages tell the user straight away.
    with reaction_messages:
        for problem in reaction_problems(_reaction_rows(reactions),
                                         include_incomplete=state.generate_pressed):
            st.error(problem)

    st.divider()
    st.subheader("Model text")
    st.caption("When the page loads, this box holds an example model (from spec "
               "section 1) so you can try the app straight away. Replace it with "
               "your own model, typed here, generated with the form above, or "
               "loaded from a file. Uploaded or entered models must follow the same "
               "syntax as the example model. Lines starting with # are comments; "
               "they are optional and can be left out of your own models.")
    upload = st.file_uploader(
        "Load a model file (.txt)", type=["txt"], key="model_file",
        disabled=busy.is_busy(),
        help="Replaces the text below with the file's contents. The file must "
             "follow the same syntax as the example model (spec section 2).")
    if upload is not None and state.get("model_file_loaded") != upload.file_id:
        # Load each uploaded file once, so later edits to the text are kept.
        state.model_file_loaded = upload.file_id
        text, problem = read_model_file(upload.getvalue())
        if problem:
            state.model_file_note = ("error", f"{upload.name} could not be loaded: {problem}")
        else:
            state.model_text = text       # allowed: the text box is drawn below
            state.model_file_note = ("success", f"Loaded {upload.name} into the text box. "
                                                "Press Check model to check it.")
    note = state.get("model_file_note")
    if note is not None and upload is not None:
        (st.error if note[0] == "error" else st.success)(note[1])
    st.text_area(
        "Model text", key="model_text", height=360, label_visibility="collapsed",
        disabled=busy.is_busy(),
        help="Model language of spec section 2. Editing this text does not change the form.")

    if st.button("Check model", key="check_model", disabled=busy.is_busy(),
                 help="Read the model text, check it, and show what was understood."):
        state.last_check = (state.model_text, check_model(state.model_text))
    # Keep showing the result until the text is edited.
    last = state.get("last_check")
    if last is not None and last[0] == state.model_text:
        show_check_results(last[1])


MAX_MODEL_FILE_BYTES = 1_000_000   # a model file is a few hundred bytes


def read_model_file(data: bytes) -> tuple[str, str | None]:
    """The text of an uploaded model file, or ("", problem) if it cannot be read.

    Windows line endings are turned into plain ones. The contents are not
    checked here: Check model does that, exactly as for typed text.
    """
    if len(data) > MAX_MODEL_FILE_BYTES:
        return "", "the file is too large for a model file (over 1 MB)."
    try:
        text = data.decode("utf-8-sig")     # also removes a byte-order mark
    except UnicodeDecodeError:
        return "", "it is not a plain text file (UTF-8)."
    return text.replace("\r\n", "\n").replace("\r", "\n"), None


def show_check_results(model: CheckedModel) -> None:
    """Spec section 5: all errors, or the model plus any warnings."""
    if not model.ok:
        count = len(model.errors)
        st.error(f"**{count} error{'s' if count > 1 else ''} found.** "
                 f"Fix {'them' if count > 1 else 'it'} and press Check model again.")
        for problem in model.errors:
            st.markdown(f"- {problem.message}")
        return

    if not model.reactions:
        st.warning("No reactions found in the model text.")
        return
    st.success("Model OK.")
    for problem in model.warnings:
        st.warning(problem.message)

    st.markdown("**Species**")
    st.dataframe(pd.DataFrame({
        "Species": model.species,
        "Initial amount": [model.initial_amounts[s] for s in model.species],
        "Boundary": ["yes" if s in model.boundary_species else "" for s in model.species],
    }), hide_index=True)

    st.markdown("**Rate constants**")
    st.dataframe(pd.DataFrame({
        "Rate constant": model.rate_constants,
        # Same number style as the form's generated text, e.g. 2, 0.001, 1e-05.
        "Value": [format_rate_constant(repr(model.rate_values[k]))
                  for k in model.rate_constants],
    }), hide_index=True)

    compiled = compile_model(model)
    a0 = propensities(compiled, compiled.x0)
    st.markdown(f"**Reactions** ({len(model.reactions)})")
    st.dataframe(pd.DataFrame({
        "Line": [r.line for r in model.reactions],
        "Name": [r.name for r in model.reactions],
        "Reactants": [format_counts(r.reactants) for r in model.reactions],
        "Products": [format_counts(r.products) for r in model.reactions],
        "Rate constant": [r.rate_constant for r in model.reactions],
        "Propensity": [propensity_formula(compiled, j) for j in range(len(a0))],
        "Propensity at t = 0": [f"{value:.6g}" for value in a0],
    }), hide_index=True)

    st.markdown("**Stoichiometry matrix** (change in each species when a reaction fires)")
    matrix = pd.DataFrame(compiled.stoichiometry, index=compiled.species,
                          columns=compiled.reaction_names)
    st.dataframe(matrix)
    if compiled.boundary.any():
        st.caption("Rows of boundary species are zero: their counts never change.")

    if model.events:
        st.markdown(f"**Events** ({len(model.events)})")
        st.dataframe(pd.DataFrame({
            "Line": [e.line for e in model.events],
            "When": [f"{e.trigger} > {e.threshold:g}" for e in model.events],
            "Sets": [", ".join(f"{a.target} = {a.symbol if a.symbol else a.value}"
                               for a in e.assignments) for e in model.events],
        }), hide_index=True)

