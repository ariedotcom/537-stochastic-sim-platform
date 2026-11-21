"""M1 tests: model-entry form -> model text (spec section 9, M1; section 1 form rules).

The first two tests are the M1 acceptance test from the spec. The rest pin
down the formatting rules so later changes cannot quietly break them.
Run with:  pytest tests/test_m1_form.py -v
"""

from stochsim.form import (
    EventRow,
    RateConstantRow,
    ReactionRow,
    SpeciesRow,
    format_rate_constant,
    format_reaction,
    format_species_amount,
    generate_model_text,
    sync_tables,
)

# The exact text the spec requires for the M1 acceptance input.
M1_EXPECTED = """\
J1: A + B -> C; k1
$X -> A; k6
A = 100
B = 50
C = 0
X = 10
k1 = 0.001
k6 = 0.2
at time > 20: A = 0"""

M1_REACTIONS = [
    ReactionRow(name="J1", reactants="A + B", products="C", rate_constant="k1"),
    ReactionRow(name="", reactants="X", products="A", rate_constant="k6"),
]
M1_EVENTS = [EventRow(condition="time > 20", assignments="A = 0")]


def fill_m1_form(a_amount="100", k1_value="0.001"):
    """Do what the user does: type the reactions, let the tables fill in,
    then type the values and tick X's boundary box."""
    species, constants, _ = sync_tables(M1_REACTIONS, [], [])
    amounts = {"A": a_amount, "B": "50", "C": "0", "X": "10"}
    for row in species:
        row.amount = amounts[row.name]
        row.boundary = row.name == "X"
    values = {"k1": k1_value, "k6": "0.2"}
    for row in constants:
        row.value = values[row.name]
    return species, constants


# ---- M1 acceptance ---------------------------------------------------------

def test_m1_acceptance_exact_text():
    species, constants = fill_m1_form()
    assert generate_model_text(M1_REACTIONS, species, constants, M1_EVENTS) == M1_EXPECTED


def test_m1_tables_fill_automatically():
    species, constants, changed = sync_tables(M1_REACTIONS, [], [])
    assert changed
    assert [r.name for r in species] == ["A", "B", "C", "X"]
    assert [r.name for r in constants] == ["k1", "k6"]
    assert all(r.amount == "" for r in species)  # values are left for the user


def test_m1_scientific_notation_gives_same_text():
    species, constants = fill_m1_form(a_amount="1e2", k1_value="1e-3")
    assert generate_model_text(M1_REACTIONS, species, constants, M1_EVENTS) == M1_EXPECTED


# ---- Formatting rules (spec section 1) -------------------------------------

def test_rate_constant_examples_from_spec():
    assert format_rate_constant("2") == "2"
    assert format_rate_constant("2.0") == "2"
    assert format_rate_constant("0.001") == "0.001"
    assert format_rate_constant("0.0005") == "0.0005"
    assert format_rate_constant("0.00001") == "1e-05"


def test_species_amounts_written_as_integers():
    assert format_species_amount("100") == "100"
    assert format_species_amount("100.0") == "100"
    assert format_species_amount("1e2") == "100"
    # Not whole / not a number: left unchanged for the checker (M3) to report.
    assert format_species_amount("100.5") == "100.5"
    assert format_species_amount("abc") == "abc"


def test_reaction_spacing_matches_spec_examples():
    none = set()
    assert format_reaction(ReactionRow("J4", "", "A", "k4"), none) == "J4: -> A; k4"
    assert format_reaction(ReactionRow("J5", "D", "", "k5"), none) == "J5: D -> ; k5"
    assert format_reaction(ReactionRow("J3", "2A", "D", "k3"), none) == "J3: 2 A -> D; k3"
    assert format_reaction(ReactionRow("", "A+B", "C", "k1"), none) == "A + B -> C; k1"


def test_boundary_species_marked_everywhere():
    reactions = [ReactionRow("", "X", "A", "k6"), ReactionRow("", "A", "X", "k7")]
    species = [SpeciesRow("X", "10", True), SpeciesRow("A", "0", False)]
    text = generate_model_text(reactions, species, [], [])
    assert text.splitlines()[:2] == ["$X -> A; k6", "A -> $X; k7"]


def test_dollar_typed_in_reaction_ticks_boundary_box():
    species, _, _ = sync_tables([ReactionRow("", "$X", "A", "k6")], [], [])
    assert [(r.name, r.boundary) for r in species] == [("X", True), ("A", False)]


def test_order_reactions_first_then_hand_added_rows():
    reactions = [ReactionRow("", "B", "A", "k2")]
    species = [SpeciesRow("Z", "1"), SpeciesRow("A", "5"), SpeciesRow("B", "7")]
    constants = [RateConstantRow("k9", "1"), RateConstantRow("k2", "3")]
    text = generate_model_text(reactions, species, constants, [])
    assert text == "B -> A; k2\nB = 7\nA = 5\nZ = 1\nk2 = 3\nk9 = 1"


def test_blank_value_gives_no_line():
    # The checker (M3) will then report "Missing value for A".
    reactions = [ReactionRow("", "", "A", "k1")]
    text = generate_model_text(reactions, [SpeciesRow("A", "")], [RateConstantRow("k1", "1")], [])
    assert text == "-> A; k1\nk1 = 1"


def test_unreadable_side_kept_as_typed_and_adds_no_symbols():
    reactions = [ReactionRow("", "A ++ B", "C", "k1")]
    species, constants, _ = sync_tables(reactions, [], [])
    assert [r.name for r in species] == ["C"]
    assert generate_model_text(reactions, species, constants, []) == "A ++ B -> C; k1"


def test_blank_rows_are_skipped():
    reactions = [ReactionRow(), ReactionRow("", "A", "", "k1")]
    events = [EventRow(), EventRow("time > 5", "A = 0,  k1 = 2")]
    text = generate_model_text(reactions, [], [], events)
    assert text == "A -> ; k1\nat time > 5: A = 0, k1 = 2"
