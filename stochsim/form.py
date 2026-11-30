"""M1: turn the model-entry form into model-language text.

Spec references:
  - section 1, "Form output rules"  (what the generated text looks like)
  - section 2, grammar             (what a reaction "term" is: [posint] ["$"] ident)
  - section 5, Model tab           (species and rate constants typed into
                                     reactions are added to their tables)
  - section 9, M1                  (acceptance test)

This file has no Streamlit code. The UI (ui/model_tab.py) turns the form's
tables into the small "row" objects below, and calls two functions:

  sync_tables(...)          -> adds missing species / rate-constant rows
  generate_model_text(...)  -> builds the text that goes into the text box

Design rule used throughout: the form never silently fixes or drops something
it cannot read. If a cell cannot be understood (e.g. reactants "A ++ B" or an
amount "abc"), it is written into the text unchanged, so that the model
checker (M3) reports it with a line number. The checker, not the form, is the
single place where errors are judged.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

# --------------------------------------------------------------------------
# Rows of the four form tables
# --------------------------------------------------------------------------
# Every cell is kept as the text the user typed (already stripped of leading
# and trailing spaces), so "1e2" stays "1e2" until we format it.


@dataclass
class ReactionRow:
    name: str = ""           # optional, e.g. "J1"
    reactants: str = ""      # e.g. "A + B", "2 A", or "" for none
    products: str = ""       # same format as reactants
    rate_constant: str = ""  # e.g. "k1"


@dataclass
class SpeciesRow:
    name: str = ""
    amount: str = ""         # typed text, e.g. "100" or "1e2"
    boundary: bool = False   # "fixed amount (boundary)" checkbox


@dataclass
class RateConstantRow:
    name: str = ""
    value: str = ""          # typed text, e.g. "0.001" or "1e-3"


@dataclass
class EventRow:
    condition: str = ""      # e.g. "time > 20" or "A > 150"
    assignments: str = ""    # e.g. "A = 0" or "A = 0, k1 = 2"


@dataclass
class Term:
    """One term of a reaction side, e.g. "2 A" or "$X" (spec section 2: term)."""
    coefficient: int | None  # None when no number was typed ("A" rather than "2 A")
    boundary: bool           # True when typed with "$"
    species: str


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

# "at" and "time" are keywords, not identifiers (spec section 2: ident).
RESERVED_WORDS = {"at", "time"}

# An identifier: a letter or "_", then letters, digits or "_".
IDENT_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"

# One term: optional whole number, optional "$", identifier.
# Spaces are allowed between the parts, so "2A", "2 A" and "$ X" are all read.
TERM_RE = re.compile(r"^(?:(\d+)\s*)?(\$)?\s*(" + IDENT_PATTERN + r")$")
IDENT_RE = re.compile(r"^" + IDENT_PATTERN + r"$")


def is_identifier(text: str) -> bool:
    """True if `text` is a valid name for a species or rate constant."""
    return bool(IDENT_RE.match(text)) and text not in RESERVED_WORDS


def collapse_spaces(text: str) -> str:
    """Strip the ends and turn every run of whitespace into one space."""
    return " ".join(text.split())


def read_side(text: str) -> tuple[list[Term] | None, str | None]:
    """Read one side of a reaction as typed in the form.

    Returns (terms, problem):
      * readable side: (list of terms, None); a blank side gives ([], None)
      * unreadable side: (None, a plain-language description of the problem)

    Repeated species are NOT combined here ("A + A" stays two terms);
    combining is the parser's job (M2), so the text keeps what the user typed.
    """
    text = text.strip()
    if text == "":
        return [], None
    terms = []
    for piece in text.split("+"):
        piece = piece.strip()
        if piece == "":
            return None, ("has an empty term: check for two '+' signs in a row, "
                          "or a '+' at the start or end")
        match = TERM_RE.match(piece)
        if match is None:
            return None, (f"'{piece}' is not a species term: expected a name such "
                          "as A, optionally with a whole number in front, such as 2 A")
        number, dollar, name = match.groups()
        if name in RESERVED_WORDS:
            return None, f"'{name}' is a reserved word and cannot be a species name"
        coefficient = int(number) if number is not None else None
        if coefficient == 0:
            return None, f"'{piece}': the number in front must be at least 1"
        terms.append(Term(coefficient, dollar is not None, name))
    return terms, None


def parse_side(text: str) -> list[Term] | None:
    """The terms of one reaction side, or None if it cannot be read."""
    return read_side(text)[0]


def reaction_problems(reactions: list[ReactionRow],
                      include_incomplete: bool = False) -> list[str]:
    """Plain-language messages for reaction rows the form cannot read.

    Rows are numbered from 1 as they appear in the table. Only problems the
    form can see in a single cell are reported here: a side that cannot be
    read, a missing or invalid rate-constant name, or an invalid reaction
    name. Model rules (e.g. too many reactant molecules, duplicate names)
    are checked by the model checker (M3).

    A missing rate constant is only reported once the row looks finished,
    so the message does not appear while the user is still typing the row:
      * include_incomplete=False (while typing): only when both reactants
        and products are filled in;
      * include_incomplete=True (after Generate is pressed): for every
        non-blank row, because reactants or products may rightly be blank
        (e.g. "D -> ; k5"), and such a row must not slip through.
    Unreadable cells are always reported straight away.
    """
    problems = []
    for number, row in enumerate(reactions, start=1):
        if is_blank_reaction(row):
            continue
        where = f"Reaction row {number}"
        name = row.name.strip()
        if name and not is_identifier(name):
            problems.append(f"{where}: '{name}' is not a valid reaction name "
                            "(use letters, digits and _, starting with a letter or _).")
        for label, side in (("reactants", row.reactants), ("products", row.products)):
            problem = read_side(side)[1]
            if problem:
                problems.append(f"{where}, {label}: {problem}.")
        k = row.rate_constant.strip()
        row_looks_finished = bool(row.reactants.strip() and row.products.strip())
        if k == "":
            if include_incomplete or row_looks_finished:
                problems.append(f"{where}: the rate constant is missing.")
        elif not is_identifier(k):
            problems.append(f"{where}: '{k}' is not a valid rate-constant name "
                            "(use letters, digits and _, starting with a letter or _).")
    return problems


def format_species_amount(raw: str) -> str:
    """Write a species amount as an integer (spec section 1).

    "100", "100.0" and "1e2" all become "100". Decimal is used rather than
    float so very large counts are not rounded. A value that is not a whole
    number, or not a number at all, is returned unchanged so the checker (M3)
    can report it with its line number. Negative whole numbers are written as
    integers too (e.g. "-5"); the checker rejects them.
    """
    text = raw.strip()
    try:
        value = Decimal(text)
    except InvalidOperation:
        return text
    if not value.is_finite() or value != value.to_integral_value():
        return text
    return str(int(value))


def format_rate_constant(raw: str) -> str:
    """Write a rate constant as repr(float(value)) without a trailing ".0".

    Spec section 1 examples: "2" -> "2", "0.001" -> "0.001",
    "0.0005" -> "0.0005", "0.00001" -> "1e-05". Text that is not a finite
    number is returned unchanged for the checker (M3) to report.
    """
    text = raw.strip()
    try:
        value = float(text)
    except ValueError:
        return text
    if not math.isfinite(value):
        return text
    written = repr(value)
    if written.endswith(".0"):
        written = written[:-2]
    return written


# --------------------------------------------------------------------------
# Symbols that appear in the reactions
# --------------------------------------------------------------------------

@dataclass
class ReactionSymbols:
    species: list[str]          # in order of first appearance
    rate_constants: list[str]   # in order of first appearance
    typed_boundary: set[str]    # species typed with "$" somewhere


def is_blank_reaction(row: ReactionRow) -> bool:
    return not (row.name or row.reactants or row.products or row.rate_constant)


def symbols_in_reactions(reactions: list[ReactionRow]) -> ReactionSymbols:
    """Collect species and rate constants from the reactions, in order.

    Order of first appearance means: reaction by reaction, reactants before
    products, left to right, then the rate constant. A side that cannot be
    read, or a rate-constant name that is not a valid identifier, adds no
    symbols (like a syntax-error line in spec section 2).
    """
    species: list[str] = []
    constants: list[str] = []
    typed_boundary: set[str] = set()
    for row in reactions:
        if is_blank_reaction(row):
            continue
        for side in (row.reactants, row.products):
            terms = parse_side(side)
            if terms is None:
                continue
            for term in terms:
                if term.species not in species:
                    species.append(term.species)
                if term.boundary:
                    typed_boundary.add(term.species)
        k = row.rate_constant.strip()
        if is_identifier(k) and k not in constants:
            constants.append(k)
    return ReactionSymbols(species, constants, typed_boundary)


# --------------------------------------------------------------------------
# Keeping the species and rate-constant tables up to date
# --------------------------------------------------------------------------

def sync_tables(
    reactions: list[ReactionRow],
    species_rows: list[SpeciesRow],
    constant_rows: list[RateConstantRow],
) -> tuple[list[SpeciesRow], list[RateConstantRow], bool]:
    """Add a row for every species / rate constant typed into a reaction.

    New rows are added at the end of their table with an empty value. If a
    species was typed with "$" in a reaction, its boundary box is ticked, so
    the table shows what the generated text will say.

    Rows are never removed: if a reaction is deleted, its species stay in the
    table with whatever the user typed (an unused symbol later gets a warning
    from the checker, spec section 2).

    Returns (species_rows, constant_rows, changed).
    """
    found = symbols_in_reactions(reactions)
    new_species = [SpeciesRow(r.name, r.amount, r.boundary) for r in species_rows]
    new_constants = [RateConstantRow(r.name, r.value) for r in constant_rows]
    changed = False

    names_in_table = {r.name for r in new_species}
    for name in found.species:
        if name not in names_in_table:
            new_species.append(SpeciesRow(name, "", name in found.typed_boundary))
            names_in_table.add(name)
            changed = True
    for row in new_species:
        if row.name in found.typed_boundary and not row.boundary:
            row.boundary = True
            changed = True

    names_in_table = {r.name for r in new_constants}
    for name in found.rate_constants:
        if name not in names_in_table:
            new_constants.append(RateConstantRow(name, ""))
            names_in_table.add(name)
            changed = True

    return new_species, new_constants, changed


# --------------------------------------------------------------------------
# Generating the model text
# --------------------------------------------------------------------------

def _format_side(text: str, boundary: set[str]) -> str:
    """Write one reaction side, e.g. "2 A + $X". Unreadable text is kept as typed."""
    terms = parse_side(text)
    if terms is None:
        return collapse_spaces(text)
    pieces = []
    for term in terms:
        name = ("$" if term.species in boundary else "") + term.species
        if term.coefficient is not None:
            name = f"{term.coefficient} {name}"
        pieces.append(name)
    return " + ".join(pieces)


def format_reaction(row: ReactionRow, boundary: set[str]) -> str:
    """One reaction line, matching spec section 1 spacing:

        "J1: A + B -> C; k1"   "J4: -> A; k4"   "J5: D -> ; k5"
    """
    name = row.name.strip()
    left = _format_side(row.reactants, boundary)
    right = _format_side(row.products, boundary)
    line = f"{name}: " if name else ""
    line += f"{left} " if left else ""
    line += f"-> {right}; {row.rate_constant.strip()}"
    return line


def _ordered_rows(rows, order: list[str]):
    """Rows for the symbols in `order` first (in that order), then the rest
    in table order. If a name appears in several rows, all are kept, so the
    checker can report "given a value twice"."""
    result = []
    for name in order:
        result.extend(r for r in rows if r.name == name)
    result.extend(r for r in rows if r.name not in order)
    return result


def generate_model_text(
    reactions: list[ReactionRow],
    species_rows: list[SpeciesRow],
    constant_rows: list[RateConstantRow],
    event_rows: list[EventRow],
) -> str:
    """Build model-language text from the form (spec section 1, "Form output rules").

    Order: reactions, species amounts, rate constants, events. No comments.
    Species and rate constants: first those used in the reactions, in order of
    first appearance, then rows added by hand, in table order.
    A species or rate constant whose value cell is blank gets no line, so the
    checker (M3) reports "Missing value for ...".
    """
    found = symbols_in_reactions(reactions)
    # A species is a boundary species if its box is ticked or it was typed
    # with "$". It is then written with "$" every time it appears (spec
    # section 2: "$" anywhere means boundary everywhere).
    boundary = {r.name for r in species_rows if r.boundary} | found.typed_boundary

    lines: list[str] = []

    for row in reactions:
        if not is_blank_reaction(row):
            lines.append(format_reaction(row, boundary))

    for row in _ordered_rows(species_rows, found.species):
        if row.name and row.amount.strip():
            lines.append(f"{row.name} = {format_species_amount(row.amount)}")

    for row in _ordered_rows(constant_rows, found.rate_constants):
        if row.name and row.value.strip():
            lines.append(f"{row.name} = {format_rate_constant(row.value)}")

    for row in event_rows:
        condition = collapse_spaces(row.condition)
        assignments = collapse_spaces(row.assignments)
        if condition or assignments:
            lines.append(f"at {condition}: {assignments}")

    return "\n".join(lines)
