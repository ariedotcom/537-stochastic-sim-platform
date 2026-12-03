"""M11: export a checked model as Antimony text, for loading into Tellurium.

Spec references:
  - section 1 (exports), section 6 V2 (loaded with te.loada), section 6.1
    (known differences in exported models), section 9, M11.

What is written
---------------
  * Every reaction with its name (automatic names Ji included) and its
    propensity from spec section 3 as the rate law, e.g.
        J3: 2 A -> D; k3*A*(A-1)/2
    so a stochastic simulator in another tool uses the same propensities.
  * Boundary species keep their "$" mark.
  * All species are declared substanceOnly in one compartment of size 1, so
    the rate laws work on amounts (molecule counts), not concentrations
    (spec section 6.1).
  * Initial amounts, rate-constant values, and events (named E1, E2, ...).

Known differences for models with events are listed in spec section 6.1.
"""

from __future__ import annotations

from stochsim.checker import CheckedModel
from stochsim.model import compile_model, propensity_formula

COMPARTMENT = "default_compartment"


def _side(counts: dict[str, int], boundary: set[str]) -> str:
    terms = []
    for name, count in counts.items():
        written = ("$" if name in boundary else "") + name
        terms.append(written if count == 1 else f"{count} {written}")
    return " + ".join(terms)


def _number(value: float) -> str:
    """Rate constants and event values as in the form (2, 0.001, 1e-05)."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def _event_names(count: int, taken: set[str]) -> list[str]:
    """E1, E2, ... skipping any name the model already uses."""
    names, n = [], 1
    while len(names) < count:
        if f"E{n}" not in taken:
            names.append(f"E{n}")
        n += 1
    return names


def to_antimony(checked: CheckedModel) -> str:
    """Antimony text for a checked model. The model must have no errors."""
    if not checked.ok:
        raise ValueError("Only a model without errors can be exported.")
    compiled = compile_model(checked)
    boundary = set(checked.boundary_species)

    lines = ["// Exported by the Stochastic Simulation Platform.",
             "// Rate laws are the mass-action propensities of the platform",
             "// (molecule counts in a compartment of size 1).",
             "",
             f"compartment {COMPARTMENT} = 1;"]
    lines.append("substanceOnly species " + ", ".join(
        ("$" if s in boundary else "") + s + f" in {COMPARTMENT}"
        for s in checked.species) + ";")

    lines += ["", "// Reactions"]
    for j, reaction in enumerate(checked.reactions):
        left = _side(reaction.reactants, boundary)
        right = _side(reaction.products, boundary)
        arrow = f"{left} -> {right}".strip()
        lines.append(f"{reaction.name}: {arrow}; {propensity_formula(compiled, j)};")

    lines += ["", "// Initial amounts (molecule counts)"]
    lines += [f"{s} = {checked.initial_amounts[s]};" for s in checked.species]
    lines += ["", "// Rate constants"]
    lines += [f"{k} = {_number(checked.rate_values[k])};" for k in checked.rate_constants]

    if checked.events:
        taken = set(checked.species) | set(checked.rate_constants) | {
            r.name for r in checked.reactions}
        lines += ["", "// Events (see spec section 6.1 for known differences)"]
        for name, event in zip(_event_names(len(checked.events), taken), checked.events):
            assignments = ", ".join(
                f"{a.target} = {a.symbol if a.symbol is not None else _number(a.value)}"
                for a in event.assignments)
            lines.append(f"{name}: at {event.trigger} > {_number(event.threshold)}: "
                         f"{assignments};")
    return "\n".join(lines) + "\n"
