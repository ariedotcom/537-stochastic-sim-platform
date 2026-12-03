"""M12: export a checked model as SBML Level 3 Version 2, built with libsbml.

Spec references:
  - section 1 (exports), section 6.1 (known differences), section 9, M12.

What is written (spec section 9, M12, and 6.1)
----------------------------------------------
  * SBML Level 3 Version 2, with one compartment "default_compartment" of
    size 1 (SBML needs every species to sit in a compartment).
  * Species: initialAmount = our count, hasOnlySubstanceUnits="true" (rate
    laws work on amounts, i.e. molecule counts), boundaryCondition="true"
    for boundary species ($X).
  * Parameters (rate constants): constant="false" if an event sets them,
    otherwise constant="true".
  * Reactions: irreversible, with stoichiometries, and our propensity from
    spec section 3 as the kinetic law (e.g. k3 * A * (A - 1) / 2).
  * Events E1, E2, ...: trigger "time > T" or "species > threshold", with
    initialValue="true" and persistent="true", the same as the Antimony export
    (M11; see spec section 6.1 for how this differs from our simulator), and
    useValuesFromTriggerTime="true".

check_sbml() runs libsbml's checkConsistency() and returns its messages, for
the report shown in the Export tab.
"""

from __future__ import annotations

from dataclasses import dataclass

import libsbml

from stochsim.checker import CheckedModel
from stochsim.export_antimony import COMPARTMENT, _event_names, _number
from stochsim.model import compile_model, propensity_formula


class SbmlExportError(Exception):
    """libsbml refused part of the model (should not happen for a checked model)."""


def _ok(code: int, what: str) -> None:
    """libsbml setters return a status code; anything but success is a bug."""
    if code != libsbml.LIBSBML_OPERATION_SUCCESS:
        raise SbmlExportError(f"libsbml could not {what} "
                              f"({libsbml.OperationReturnValue_toString(code)}).")


def _math(formula: str, what: str):
    ast = libsbml.parseL3Formula(formula)
    if ast is None:
        raise SbmlExportError(f"libsbml could not read the formula for {what}: {formula}")
    return ast


def to_sbml(checked: CheckedModel) -> str:
    """SBML Level 3 Version 2 text for a checked model (no errors allowed)."""
    if not checked.ok:
        raise ValueError("Only a model without errors can be exported.")
    compiled = compile_model(checked)
    boundary = set(checked.boundary_species)
    set_by_events = {a.target for e in checked.events for a in e.assignments}

    document = libsbml.SBMLDocument(3, 2)
    model = document.createModel()
    _ok(model.setId("model"), "set the model id")

    compartment = model.createCompartment()
    _ok(compartment.setId(COMPARTMENT), "create the compartment")
    _ok(compartment.setSize(1.0), "set the compartment size")
    _ok(compartment.setSpatialDimensions(3), "set the compartment dimensions")
    _ok(compartment.setConstant(True), "set the compartment constant")

    for name in checked.species:
        species = model.createSpecies()
        _ok(species.setId(name), f"create species {name}")
        _ok(species.setCompartment(COMPARTMENT), f"place species {name}")
        _ok(species.setInitialAmount(float(checked.initial_amounts[name])),
            f"set the initial amount of {name}")
        _ok(species.setHasOnlySubstanceUnits(True), f"set amounts for {name}")
        _ok(species.setBoundaryCondition(name in boundary), f"set boundary for {name}")
        _ok(species.setConstant(False), f"set constant for {name}")

    for name in checked.rate_constants:
        parameter = model.createParameter()
        _ok(parameter.setId(name), f"create rate constant {name}")
        _ok(parameter.setValue(checked.rate_values[name]), f"set the value of {name}")
        _ok(parameter.setConstant(name not in set_by_events), f"set constant for {name}")

    for j, reaction_data in enumerate(checked.reactions):
        reaction = model.createReaction()
        _ok(reaction.setId(reaction_data.name), f"create reaction {reaction_data.name}")
        _ok(reaction.setReversible(False), f"make {reaction_data.name} irreversible")
        for counts, create in ((reaction_data.reactants, reaction.createReactant),
                               (reaction_data.products, reaction.createProduct)):
            for name, count in counts.items():
                reference = create()
                _ok(reference.setSpecies(name), f"add {name} to {reaction_data.name}")
                _ok(reference.setStoichiometry(float(count)), f"set stoichiometry of {name}")
                _ok(reference.setConstant(True), f"set stoichiometry constant of {name}")
        law = reaction.createKineticLaw()
        formula = propensity_formula(compiled, j)
        _ok(law.setMath(_math(formula, reaction_data.name)),
            f"set the rate law of {reaction_data.name}")

    if checked.events:
        taken = set(checked.species) | set(checked.rate_constants) | {
            r.name for r in checked.reactions}
        for name, event_data in zip(_event_names(len(checked.events), taken), checked.events):
            event = model.createEvent()
            _ok(event.setId(name), f"create event {name}")
            _ok(event.setUseValuesFromTriggerTime(True), f"set timing of {name}")
            trigger = event.createTrigger()
            _ok(trigger.setInitialValue(True), f"set the trigger start value of {name}")
            _ok(trigger.setPersistent(True), f"set the trigger of {name} persistent")
            condition = f"{event_data.trigger} > {_number(event_data.threshold)}"
            _ok(trigger.setMath(_math(condition, name)), f"set the trigger of {name}")
            for item in event_data.assignments:
                assignment = event.createEventAssignment()
                _ok(assignment.setVariable(item.target), f"set a target of {name}")
                value = item.symbol if item.symbol is not None else _number(item.value)
                _ok(assignment.setMath(_math(value, name)), f"set a value in {name}")

    return libsbml.writeSBMLToString(document)


@dataclass
class SbmlReport:
    level: int
    version: int
    errors: list[str]       # problems that make the file invalid
    warnings: list[str]     # advice, e.g. about units; the file is still valid

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def warnings_all_about_units(self) -> bool:
        """True if every warning is about units, which the platform does not use
        (spec section 1: units are out of scope)."""
        return all("unit" in w.lower() for w in self.warnings)


def check_sbml(sbml: str) -> SbmlReport:
    """libsbml's checkConsistency() on SBML text, sorted into errors and warnings."""
    document = libsbml.readSBMLFromString(sbml)
    document.checkConsistency()
    errors, warnings = [], []
    for i in range(document.getNumErrors()):
        problem = document.getError(i)
        text = f"{problem.getCategoryAsString()}: {problem.getMessage().strip()}"
        if problem.getSeverity() >= libsbml.LIBSBML_SEV_ERROR:
            errors.append(text)
        else:
            warnings.append(text)
    return SbmlReport(document.getLevel(), document.getVersion(), errors, warnings)
