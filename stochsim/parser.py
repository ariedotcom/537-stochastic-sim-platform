"""M2: read the reactions from model text.

Spec references:
  - section 2, grammar and "Rules" (reactions, comments, line numbers,
    combining repeated species, boundary species, naming Ji)

Team decision (M2) on naming: "position i" counts every line containing
"->", including a broken one, so a typo does not rename later reactions.
A line without "->" (e.g. "A => B; k") is not counted.
  - section 9, M2 (acceptance test)

What M2 does and does not do
----------------------------
M2 reads reaction lines only. Every other non-blank line (initial amounts,
rate-constant values, events, and lines with syntax errors) is kept in
ParsedModel.other_lines with its line number. M3 will read those lines and
add all error checking: syntax errors, too many reactant molecules,
duplicate names, a name used as both species and rate constant, and missing
values. Until then, a line that is not a valid reaction is simply not a
reaction; nothing is reported.

A reaction line, from the grammar in spec section 2:

    reaction = [ ident ":" ] side "->" side ";" ident
    side     = [ term { "+" term } ]
    term     = [ posint ] [ "$" ] ident

The rules for a single term ("2 A", "$X", ...) are shared with the M1 form
(stochsim.form.read_side), so the form and the parser cannot disagree about
what a valid term is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from stochsim.form import IDENT_PATTERN, Term, is_identifier, read_side


@dataclass
class Reaction:
    """One reaction, e.g. "J3: 2 A -> D; k3"."""
    name: str                   # given name, or "Ji" if unnamed (i = position)
    reactants: dict[str, int]   # species -> count, e.g. {"A": 2}; {} for none
    products: dict[str, int]    # same format
    rate_constant: str          # e.g. "k3"
    line: int                   # line number in the text (first line is 1)
    named_in_text: bool         # False if the name "Ji" was given by the parser


@dataclass
class ParsedModel:
    reactions: list[Reaction] = field(default_factory=list)
    # Species and rate constants in order of first appearance in the
    # reactions (reaction by reaction, reactants before products).
    species: list[str] = field(default_factory=list)
    rate_constants: list[str] = field(default_factory=list)
    # Species marked "$" anywhere; boundary everywhere (spec section 2).
    boundary_species: list[str] = field(default_factory=list)
    # Non-blank lines that are not reactions: (line number, text without
    # comment). Read by M3 (values, events, syntax errors).
    other_lines: list[tuple[int, str]] = field(default_factory=list)


# The overall shape of a reaction line. Each part is checked in more detail
# afterwards:  optional "name :", left side, "->", right side, ";", rate constant.
# The sides may not contain ":" or ";", so "J1: A: B -> C; k" is not a reaction.
REACTION_RE = re.compile(
    r"^(?:(?P<name>" + IDENT_PATTERN + r")\s*:)?"
    r"(?P<left>[^:;]*?)->(?P<right>[^:;]*);"
    r"\s*(?P<rate>" + IDENT_PATTERN + r")$"
)


def strip_comment(line: str) -> str:
    """Remove everything from "#" to the end of the line."""
    return line.split("#", 1)[0]


def combine(terms: list[Term]) -> dict[str, int]:
    """Add up repeated species: "A + A" and "2 A" both give {"A": 2}.

    A term without a number counts as 1. Species keep the order in which
    they first appear.
    """
    counts: dict[str, int] = {}
    for term in terms:
        counts[term.species] = counts.get(term.species, 0) + (term.coefficient or 1)
    return counts


def read_reaction(statement: str, line: int):
    """Read one statement as a reaction.

    Returns (reaction, terms of both sides), or None if the statement is not
    a valid reaction. The reaction's name is None here if none was given;
    parse_model fills in "Ji" once it knows the reaction's position.
    """
    match = REACTION_RE.match(statement.strip())
    if match is None:
        return None
    name = match.group("name")
    rate = match.group("rate")
    if (name is not None and not is_identifier(name)) or not is_identifier(rate):
        return None                          # "at" or "time" used as a name
    left_terms, _ = read_side(match.group("left"))
    right_terms, _ = read_side(match.group("right"))
    if left_terms is None or right_terms is None:
        return None                          # e.g. "A ++ B" or "A -> B -> C"
    reaction = Reaction(
        name=name,
        reactants=combine(left_terms),
        products=combine(right_terms),
        rate_constant=rate,
        line=line,
        named_in_text=name is not None,
    )
    return reaction, left_terms + right_terms


def parse_model(text: str) -> ParsedModel:
    """Read all reactions from model text (spec section 2)."""
    model = ParsedModel()
    # Position of the current reaction line, counting every statement that
    # contains "->", even one that turns out not to be a valid reaction.
    # Team decision (M2): a typo in one reaction must not change the
    # automatic names of the reactions after it. Otherwise the typo would
    # also cause a confusing "duplicate name" error (see test
    # test_broken_reaction_line_still_counts_as_a_position).
    position = 0

    # Split on "\n" only (not str.splitlines, which also splits on rarer
    # characters such as form feeds and would shift the line numbers).
    # A "\r" left over from Windows line endings is removed.
    for number, raw_line in enumerate(text.split("\n"), start=1):
        statement = strip_comment(raw_line.rstrip("\r")).strip()
        if statement == "":
            continue                         # blank line or comment only

        if "->" in statement:
            position += 1
        result = read_reaction(statement, number)
        if result is None:
            model.other_lines.append((number, statement))
            continue
        reaction, terms = result

        # An unnamed reaction at position i among all reaction lines is "Ji".
        if reaction.name is None:
            reaction.name = f"J{position}"
        model.reactions.append(reaction)

        for term in terms:
            if term.species not in model.species:
                model.species.append(term.species)
            if term.boundary and term.species not in model.boundary_species:
                model.boundary_species.append(term.species)
        if reaction.rate_constant not in model.rate_constants:
            model.rate_constants.append(reaction.rate_constant)

    return model


def format_counts(counts: dict[str, int]) -> str:
    """Show reactants or products as in the spec, e.g. {A: 2, B: 1}."""
    return "{" + ", ".join(f"{s}: {n}" for s, n in counts.items()) + "}"
