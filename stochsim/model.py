"""M4: stoichiometry matrix and propensities.

Spec references:
  - section 3, "Propensities" table and Step 4 (stoichiometry matrix,
    boundary-species rows are zero)
  - section 9, M4 (acceptance test)

compile_model turns a checked model (M3) into numpy arrays, so the
simulation engine (M5) can work with numbers instead of names:

  species          names, in order of first appearance; row order of everything
  x0               initial counts, one per species
  stoichiometry    matrix nu, one row per species, one column per reaction:
                   (count in products) - (count in reactants).
                   Rows of boundary species are all zero, so their counts
                   never change.
  rates            value of each rate constant (an event may change these, M13)
  rate_index       for each reaction, which entry of `rates` it uses

Propensities (spec section 3, all mass action):

  reaction form          propensity a_j(x)
  -> ...                 k
  A -> ...               k * A
  A + B -> ...           k * A * B
  2 A -> ... (or A + A)  k * A * (A - 1) / 2

Boundary species appear in propensities with their fixed count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stochsim.checker import CheckedModel

NO_SPECIES = -1   # marks "no reactant here" in first_reactant / second_reactant


@dataclass
class CompiledAssignment:
    """One "target = value" of an event, with names turned into indexes."""
    target_is_species: bool   # True: sets a species count; False: a rate constant
    target: int               # index into species or into rates
    source: str               # "number", "species" or "rate"
    index: int                # index into species or rates (unused for "number")
    value: float              # the number (used for "number" only)


@dataclass
class FixedEvent:
    """A fixed-time event "at time > T" (spec section 3.1), fired at t = time."""
    time: float
    assignments: list[CompiledAssignment]
    line: int


@dataclass
class StateEvent:
    """A state-triggered event "at A > c" (applied from M15)."""
    species: int
    threshold: float
    assignments: list[CompiledAssignment]
    line: int


@dataclass
class CompiledModel:
    species: list[str]
    boundary: np.ndarray          # bool, one per species
    x0: np.ndarray                # int64, one per species
    reaction_names: list[str]
    rate_constant_names: list[str]
    rates: np.ndarray             # float64, one per rate constant
    rate_index: np.ndarray        # int, one per reaction: index into rates
    stoichiometry: np.ndarray     # int64, shape (number of species, number of reactions)
    # Reactant description, one entry per reaction (index into species):
    first_reactant: np.ndarray    # NO_SPECIES if the reaction has no reactants
    second_reactant: np.ndarray   # NO_SPECIES unless there are two different reactants
    pair: np.ndarray              # bool: True for "2 A" (or "A + A")
    # Events in file order (spec section 3.1); fixed-time ones are applied from
    # M13, state-triggered ones from M15.
    fixed_events: list[FixedEvent] = None
    state_events: list[StateEvent] = None


def compile_model(checked: CheckedModel) -> CompiledModel:
    """Build the arrays for a checked model. The model must have no errors."""
    if not checked.ok:
        raise ValueError("compile_model needs a model without errors")

    species = list(checked.species)
    row = {name: i for i, name in enumerate(species)}
    constants = list(checked.rate_constants)
    n_reactions = len(checked.reactions)

    boundary = np.array([s in checked.boundary_species for s in species], dtype=bool)
    x0 = np.array([checked.initial_amounts[s] for s in species], dtype=np.int64)
    rates = np.array([checked.rate_values[k] for k in constants], dtype=np.float64)

    stoichiometry = np.zeros((len(species), n_reactions), dtype=np.int64)
    rate_index = np.zeros(n_reactions, dtype=np.int64)
    first = np.full(n_reactions, NO_SPECIES, dtype=np.int64)
    second = np.full(n_reactions, NO_SPECIES, dtype=np.int64)
    pair = np.zeros(n_reactions, dtype=bool)

    for j, reaction in enumerate(checked.reactions):
        rate_index[j] = constants.index(reaction.rate_constant)

        # Column j of the stoichiometry matrix: products minus reactants.
        for name, count in reaction.products.items():
            stoichiometry[row[name], j] += count
        for name, count in reaction.reactants.items():
            stoichiometry[row[name], j] -= count

        # Reactants for the propensity. M3 guarantees at most 2 molecules,
        # so the reactants are one of: none, {A: 1}, {A: 2}, {A: 1, B: 1}.
        reactants = list(reaction.reactants.items())
        if len(reactants) >= 1:
            first[j] = row[reactants[0][0]]
            pair[j] = reactants[0][1] == 2
        if len(reactants) == 2:
            second[j] = row[reactants[1][0]]

    # Boundary species never change (spec section 3, Step 4).
    stoichiometry[boundary, :] = 0

    # Events, with names turned into indexes.
    def assignment(item) -> CompiledAssignment:
        target_is_species = item.target in row
        target = row[item.target] if target_is_species else constants.index(item.target)
        if item.symbol is None:
            return CompiledAssignment(target_is_species, target, "number", -1, float(item.value))
        if item.symbol in row:
            return CompiledAssignment(target_is_species, target, "species", row[item.symbol], 0.0)
        return CompiledAssignment(target_is_species, target, "rate",
                                  constants.index(item.symbol), 0.0)

    fixed_events, state_events = [], []
    for event in checked.events:
        assignments = [assignment(a) for a in event.assignments]
        if event.trigger == "time":
            # Team decision (M13): "at time > T" with T < 0 is already true at
            # t = 0, so it fires at t = 0 (time never runs backwards).
            fixed_events.append(FixedEvent(max(event.threshold, 0.0), assignments, event.line))
        else:
            state_events.append(StateEvent(row[event.trigger], event.threshold,
                                           assignments, event.line))

    return CompiledModel(
        species=species, boundary=boundary, x0=x0,
        reaction_names=[r.name for r in checked.reactions],
        rate_constant_names=constants, rates=rates, rate_index=rate_index,
        stoichiometry=stoichiometry,
        first_reactant=first, second_reactant=second, pair=pair,
        fixed_events=fixed_events, state_events=state_events,
    )


def propensities(model: CompiledModel, x: np.ndarray,
                 rates: np.ndarray | None = None) -> np.ndarray:
    """Propensity of every reaction at counts x (spec section 3 table).

    `rates` defaults to the model's rate-constant values; the engine passes
    its own copy once events can change rate constants (M13).
    Counts are turned into floats first, so products of large counts cannot
    overflow the integer type.
    """
    if rates is None:
        rates = model.rates
    counts = np.asarray(x, dtype=np.float64)
    a = rates[model.rate_index].copy()                 # starts as k for every reaction

    has_first = model.first_reactant != NO_SPECIES
    a[has_first] *= counts[model.first_reactant[has_first]]         # k * A

    has_second = model.second_reactant != NO_SPECIES
    a[has_second] *= counts[model.second_reactant[has_second]]      # k * A * B

    A = counts[model.first_reactant[model.pair]]
    a[model.pair] *= (A - 1) / 2                                    # k * A * (A-1)/2
    return a


def propensity_formula(model: CompiledModel, j: int) -> str:
    """The propensity of reaction j as text, e.g. "k3*A*(A-1)/2"."""
    k = model.rate_constant_names[model.rate_index[j]]
    if model.first_reactant[j] == NO_SPECIES:
        return k
    A = model.species[model.first_reactant[j]]
    if model.pair[j]:
        return f"{k}*{A}*({A}-1)/2"
    if model.second_reactant[j] == NO_SPECIES:
        return f"{k}*{A}"
    return f"{k}*{A}*{model.species[model.second_reactant[j]]}"
