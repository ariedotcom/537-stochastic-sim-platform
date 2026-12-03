"""M3: read values and events, and check the whole model.

Spec references:
  - section 2: grammar for assignments and events; rules for values,
    events and errors
  - section 9, M3: acceptance test

How it works
------------
check_model(text) first calls parse_model (M2), which reads the reaction
lines. It then goes through the steps below. Each step adds to two lists:
errors (the model cannot be used) and warnings (the model can still be used).

  1. Reactions: duplicate names, a name used as both species and rate
     constant, more than 2 reactant molecules, and a reaction whose name is
     also a species or rate-constant name (team decision, M3: such a model
     could not be exported to Antimony or SBML). The reactions decide which
     names are species and which are rate constants.
  2. Other lines: each one must be an assignment ("A = 100") or an event
     ("at time > 20: A = 0"); anything else is a syntax error. A line with
     a syntax error adds no symbols. (A broken reaction line, one that
     contains "->", was already skipped by M2.)
  3. Assignments: value given twice, negative values, non-whole species
     amounts, and a warning for a name not used in any reaction.
  4. Missing values: every species and rate constant needs a value.
  5. Events: trigger and targets must be species or rate constants, with
     the right kind of right-hand side (spec section 2, "Events").

Errors are listed by line number; missing-value errors, which have no line,
come last in order of first appearance.

Events are read and checked here, and applied by the simulation
(stochsim/gillespie.py: fixed-time events from M13, state-triggered from M15).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from stochsim.form import IDENT_PATTERN, is_identifier
from stochsim.parser import Reaction, parse_model

SPECIES = "species"
RATE_CONSTANT = "rate constant"

# number = [ "-" ] ( decimal | scientific ), e.g. 2, 0.05, 1e-3, -5
NUMBER_PATTERN = r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"

ASSIGNMENT_RE = re.compile(
    rf"^(?P<name>{IDENT_PATTERN})\s*=\s*(?P<value>{NUMBER_PATTERN})$")
# "at", then the trigger, ":", then the assignments. "at" must be a whole
# word, so a name such as "atom" does not start an event.
EVENT_RE = re.compile(r"^at\b\s*(?P<trigger>[^:]*):(?P<assignments>.*)$")
TRIGGER_RE = re.compile(
    rf"^(?P<name>{IDENT_PATTERN})\s*>\s*(?P<value>{NUMBER_PATTERN})$")
EVENT_ASSIGNMENT_RE = re.compile(
    rf"^(?P<target>{IDENT_PATTERN})\s*=\s*"
    rf"(?:(?P<number>{NUMBER_PATTERN})|(?P<symbol>{IDENT_PATTERN}))$")


@dataclass
class Problem:
    """One error or warning."""
    kind: str                  # short code, e.g. "syntax"; used by the tests
    message: str               # plain-language text shown to the user
    line: int | None = None    # None for missing-value errors
    symbol: str | None = None  # the name the message is about, if any


@dataclass
class EventAssignment:
    target: str
    value: int | float | None = None  # if the right-hand side is a number
    symbol: str | None = None         # if it is a species or rate constant


@dataclass
class Event:
    line: int
    trigger: str            # "time" or a species name
    threshold: float        # the number after ">"
    assignments: list[EventAssignment]


@dataclass
class CheckedModel:
    reactions: list[Reaction] = field(default_factory=list)
    species: list[str] = field(default_factory=list)          # first-appearance order
    boundary_species: list[str] = field(default_factory=list)
    rate_constants: list[str] = field(default_factory=list)   # first-appearance order
    initial_amounts: dict[str, int] = field(default_factory=dict)
    rate_values: dict[str, float] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    errors: list[Problem] = field(default_factory=list)
    warnings: list[Problem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if the model has no errors and can be simulated."""
        return not self.errors


def _is_whole(value: Decimal) -> bool:
    return value == value.to_integral_value()


def check_model(text: str) -> CheckedModel:
    """Read model text and report every error and warning (spec section 2)."""
    parsed = parse_model(text)
    model = CheckedModel(reactions=parsed.reactions,
                         boundary_species=parsed.boundary_species)
    errors: list[Problem] = []

    # ---- 1. Reactions ---------------------------------------------------------
    role: dict[str, str] = {}   # name -> SPECIES or RATE_CONSTANT (its first use)
    order: list[str] = []       # all names, in order of first appearance
    reported_both: set[str] = set()

    def note(name: str, kind: str, line: int) -> None:
        if name not in role:
            role[name] = kind
            order.append(name)
        elif role[name] != kind and name not in reported_both:
            reported_both.add(name)
            errors.append(Problem(
                "species_and_rate_constant",
                f"{name} is used as both a species and a rate constant (line {line})",
                line, name))

    first_line_of_name: dict[str, int] = {}
    for reaction in parsed.reactions:
        if reaction.name in first_line_of_name:
            errors.append(Problem(
                "duplicate_name",
                f"Duplicate reaction name {reaction.name} (line {reaction.line})",
                reaction.line, reaction.name))
        else:
            first_line_of_name[reaction.name] = reaction.line
        for name in list(reaction.reactants) + list(reaction.products):
            note(name, SPECIES, reaction.line)
        note(reaction.rate_constant, RATE_CONSTANT, reaction.line)
        # Boundary species count too (spec section 2).
        molecules = sum(reaction.reactants.values())
        if molecules > 2:
            errors.append(Problem(
                "too_many_reactants",
                f"Too many reactant molecules on line {reaction.line}: "
                f"found {molecules}, at most 2 are allowed",
                reaction.line, reaction.name))

    # A reaction may not share its name with a species or rate constant.
    # Checked after all reactions are read, because the species or rate
    # constant may appear in a later reaction. Reported on the reaction's line.
    for reaction in parsed.reactions:
        kind = role.get(reaction.name)
        if kind is not None:
            how = "" if reaction.named_in_text else " (named automatically)"
            errors.append(Problem(
                "reaction_name_clash",
                f"Reaction {reaction.name}{how} has the same name as a {kind}; "
                f"rename one of them (line {reaction.line})",
                reaction.line, reaction.name))

    model.species = [n for n in order if role[n] == SPECIES]
    model.rate_constants = [n for n in order if role[n] == RATE_CONSTANT]

    # ---- 2. Other lines: assignments, events, syntax errors ------------------
    assignments: list[tuple[int, str, Decimal]] = []
    raw_events: list[tuple[int, str, Decimal, list[tuple[str, Decimal | None, str | None]]]] = []
    for line, statement in parsed.other_lines:
        assignment = _read_assignment(statement)
        event = None if assignment else _read_event(statement)
        if assignment:
            assignments.append((line, *assignment))
        elif event:
            raw_events.append((line, *event))
        else:
            errors.append(Problem("syntax", f"Syntax error on line {line}", line))

    # ---- 3. Assignments -------------------------------------------------------
    assigned: set[str] = set()
    for line, name, value in assignments:
        kind = role.get(name)
        if kind is None:
            # Not in any reaction: one warning, otherwise ignored (spec section 2).
            if name not in assigned:
                model.warnings.append(Problem(
                    "unused",
                    f"{name} is given a value on line {line} but is not used in "
                    "any reaction; it is ignored",
                    line, name))
            assigned.add(name)
            continue
        if name in assigned:
            errors.append(Problem("assigned_twice",
                                  f"{name} is given a value twice (line {line})",
                                  line, name))
            continue
        assigned.add(name)
        if kind == SPECIES:
            if value < 0:
                errors.append(Problem("negative",
                                      f"Initial amount of {name} must be ≥ 0 (line {line})",
                                      line, name))
            elif not _is_whole(value):
                errors.append(Problem("not_whole",
                                      f"Initial amount of {name} must be a whole number "
                                      f"(line {line})", line, name))
            else:
                model.initial_amounts[name] = int(value)
        else:
            if value < 0:
                errors.append(Problem("negative",
                                      f"Rate constant {name} must be ≥ 0 (line {line})",
                                      line, name))
            else:
                model.rate_values[name] = float(value)

    # ---- 4. Missing values ----------------------------------------------------
    for name in order:
        if name not in assigned:
            errors.append(Problem("missing_value", f"Missing value for {name}", None, name))

    # ---- 5. Events ------------------------------------------------------------
    for line, trigger, threshold, event_assignments in raw_events:
        if trigger != "time" and role.get(trigger) != SPECIES:
            errors.append(Problem(
                "event_trigger_not_species",
                f"Event trigger {trigger} is not a species (line {line})", line, trigger))
        checked = []
        for target, number, symbol in event_assignments:
            checked.append(_check_event_assignment(
                target, number, symbol, role, line, errors))
        model.events.append(Event(line, trigger, float(threshold), checked))

    # Errors with a line number in line order, then missing values.
    # (sorted() keeps the original order of errors on the same line.)
    model.errors = sorted(errors, key=lambda p: (p.line is None, p.line or 0))
    return model


def _read_assignment(statement: str):
    """("A", Decimal("100")) for "A = 100", or None if not an assignment."""
    match = ASSIGNMENT_RE.match(statement)
    if match is None or not is_identifier(match.group("name")):
        return None
    return match.group("name"), Decimal(match.group("value"))


def _read_event(statement: str):
    """Read "at trigger: target = value, ..." or return None (syntax error)."""
    match = EVENT_RE.match(statement)
    if match is None:
        return None
    trigger = TRIGGER_RE.match(match.group("trigger").strip())
    if trigger is None:
        return None              # e.g. "at time < 5: ..." (only ">" is allowed)
    name = trigger.group("name")
    if name != "time" and not is_identifier(name):
        return None
    assignments = []
    for piece in match.group("assignments").split(","):
        part = EVENT_ASSIGNMENT_RE.match(piece.strip())
        if part is None or not is_identifier(part.group("target")):
            return None
        number, symbol = part.group("number"), part.group("symbol")
        if symbol is not None and not is_identifier(symbol):
            return None          # "time" or "at" on the right-hand side
        assignments.append((part.group("target"),
                            Decimal(number) if number is not None else None,
                            symbol))
    return name, Decimal(trigger.group("value")), assignments


def _check_event_assignment(target, number, symbol, role, line, errors) -> EventAssignment:
    """Check one "target = value" of an event (spec section 2, "Events")."""
    result = EventAssignment(target, symbol=symbol)
    target_kind = role.get(target)
    if target_kind is None:
        errors.append(Problem(
            "event_target_unknown",
            f"Event target {target} is not a species or rate constant (line {line})",
            line, target))
        return result
    if symbol is not None:
        if role.get(symbol) is None:
            errors.append(Problem(
                "event_value_unknown",
                f"{symbol}, used as a value in an event, is not a species or rate "
                f"constant (line {line})", line, symbol))
        elif target_kind == SPECIES and role[symbol] == RATE_CONSTANT:
            errors.append(Problem(
                "event_species_set_to_rate_constant",
                f"Event sets species {target} to rate constant {symbol}; a species can "
                f"only be set to a whole number or another species (line {line})",
                line, target))
        return result
    # The right-hand side is a number.
    if number < 0:
        errors.append(Problem(
            "event_negative",
            f"Event sets {target} to a negative value; it must be ≥ 0 (line {line})",
            line, target))
    elif target_kind == SPECIES and not _is_whole(number):
        errors.append(Problem(
            "event_species_not_whole",
            f"Event sets species {target} to a non-whole value (line {line})",
            line, target))
    else:
        result.value = int(number) if target_kind == SPECIES else float(number)
    return result
