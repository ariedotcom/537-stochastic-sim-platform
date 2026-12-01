"""M2 tests: reading reactions from model text (spec section 9, M2; section 2 rules).

The first four tests are the M2 acceptance test from the spec. The rest pin
down the reading rules of spec section 2.
Run with:  pytest tests/test_m2_parser.py -v
"""

from stochsim.examples import EXAMPLE_MODEL
from stochsim.parser import format_counts, parse_model

# ---- M2 acceptance -----------------------------------------------------------


def test_example_model_has_six_reactions_named_j1_to_j6():
    model = parse_model(EXAMPLE_MODEL)
    assert [r.name for r in model.reactions] == ["J1", "J2", "J3", "J4", "J5", "J6"]


def test_example_j3_has_reactants_a2():
    j3 = parse_model(EXAMPLE_MODEL).reactions[2]
    assert j3.reactants == {"A": 2}
    assert j3.products == {"D": 1}
    assert j3.rate_constant == "k3"


def test_example_x_is_boundary_species():
    assert parse_model(EXAMPLE_MODEL).boundary_species == ["X"]


def test_a_plus_a_is_combined():
    reaction = parse_model("A + A -> D; k3").reactions[0]
    assert reaction.reactants == {"A": 2}


# ---- Full check of the example model ------------------------------------------

def test_example_model_all_reactions():
    reactions = parse_model(EXAMPLE_MODEL).reactions
    got = [(r.name, r.reactants, r.products, r.rate_constant, r.line) for r in reactions]
    assert got == [
        ("J1", {"A": 1, "B": 1}, {"C": 1}, "k1", 2),
        ("J2", {"C": 1}, {"A": 1, "B": 1}, "k2", 3),
        ("J3", {"A": 2}, {"D": 1}, "k3", 4),
        ("J4", {}, {"A": 1}, "k4", 5),
        ("J5", {"D": 1}, {}, "k5", 6),
        ("J6", {"X": 1}, {"A": 1}, "k6", 7),   # unnamed, 6th reaction
    ]
    assert [r.named_in_text for r in reactions] == [True] * 5 + [False]


def test_example_species_and_rate_constants_in_order_of_first_appearance():
    model = parse_model(EXAMPLE_MODEL)
    assert model.species == ["A", "B", "C", "D", "X"]
    assert model.rate_constants == ["k1", "k2", "k3", "k4", "k5", "k6"]


def test_example_other_lines_left_for_m3():
    # Initial amounts and rate-constant values (lines 9-13 and 15-20).
    other = parse_model(EXAMPLE_MODEL).other_lines
    assert [n for n, _ in other] == [9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20]
    assert other[0] == (9, "A = 100")


# ---- Rules of spec section 2 -------------------------------------------------

def test_m1_generated_text_reads():
    text = ("J1: A + B -> C; k1\n$X -> A; k6\nA = 100\nB = 50\nC = 0\nX = 10\n"
            "k1 = 0.001\nk6 = 0.2\nat time > 20: A = 0")
    model = parse_model(text)
    assert [(r.name, r.reactants) for r in model.reactions] == [
        ("J1", {"A": 1, "B": 1}), ("J2", {"X": 1})]
    assert model.boundary_species == ["X"]
    assert model.other_lines[-1] == (9, "at time > 20: A = 0")


def test_unnamed_reaction_named_by_position_among_all_reactions():
    model = parse_model("R1: A -> B; k1\nB -> C; k2\nR3: C -> ; k3\n-> A; k4")
    assert [r.name for r in model.reactions] == ["R1", "J2", "R3", "J4"]


def test_repeated_species_combined_on_each_side():
    reaction = parse_model("A + B + A -> 2 C + C; k").reactions[0]
    # Too many reactant molecules is an M3 error; M2 only combines.
    assert reaction.reactants == {"A": 2, "B": 1}
    assert reaction.products == {"C": 3}


def test_dollar_anywhere_makes_species_boundary_and_is_not_part_of_name():
    model = parse_model("A -> B; k1\nB + $A -> C; k2\nC -> A; k3")
    assert model.boundary_species == ["A"]
    assert model.reactions[1].reactants == {"B": 1, "A": 1}
    assert model.species == ["A", "B", "C"]


def test_spacing_is_flexible():
    reaction = parse_model("  J1:A+B->2C;k1  ").reactions[0]
    assert (reaction.name, reaction.reactants, reaction.products, reaction.rate_constant) == (
        "J1", {"A": 1, "B": 1}, {"C": 2}, "k1")


def test_empty_sides():
    model = parse_model("-> A; k4\nD -> ; k5\n-> ; k0")
    assert [(r.reactants, r.products) for r in model.reactions] == [
        ({}, {"A": 1}), ({"D": 1}, {}), ({}, {})]


def test_comments_blank_lines_and_line_numbers():
    text = "# a comment\n\nJ1: A -> B; k1   # trailing comment\n   \nB -> ; k2"
    model = parse_model(text)
    assert [(r.name, r.line) for r in model.reactions] == [("J1", 3), ("J2", 5)]
    assert model.other_lines == []


def test_windows_line_endings():
    model = parse_model("J1: A -> B; k1\r\nB -> ; k2\r\n")
    assert [(r.name, r.rate_constant, r.line) for r in model.reactions] == [
        ("J1", "k1", 1), ("J2", "k2", 2)]


def test_lines_that_are_not_reactions_are_kept_for_m3():
    text = "\n".join([
        "A => B; k",        # 1: wrong arrow
        "A -> B",           # 2: no rate constant
        "A ++ B -> C; k",   # 3: empty term
        "A -> B -> C; k",   # 4: two arrows
        "2.5 A -> B; k",    # 5: non-whole coefficient
        "0 A -> B; k",      # 6: coefficient must be >= 1
        "at: A -> B; k",    # 7: reserved word as a name
        "A -> B; time",     # 8: reserved word as rate constant
        "A -> B; k1 k2",    # 9: extra text
        "A -> B; k",        # 10: fine
    ])
    model = parse_model(text)
    assert [n for n, _ in model.other_lines] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    # Lines 2-9 contain "->" and count as positions 1-8 (line 1 has "=>",
    # so it does not count); the valid reaction on line 10 is the 9th.
    assert [(r.name, r.line) for r in model.reactions] == [("J9", 10)]


def test_format_counts_matches_spec_notation():
    assert format_counts({"A": 2}) == "{A: 2}"
    assert format_counts({"A": 1, "B": 1}) == "{A: 1, B: 1}"
    assert format_counts({}) == "{}"



# ---- Naming when a reaction line is broken (team decision, M2) ----------------

def test_broken_reaction_line_still_counts_as_a_position():
    # Typo in J3 (line 4). The unnamed $X reaction is still the 6th reaction
    # line, so it is still J6 and does not clash with the real J5.
    broken = EXAMPLE_MODEL.replace("J3: 2 A -> D; k3", "J3: 2 A ++ -> D; k3")
    model = parse_model(broken)
    assert [r.name for r in model.reactions] == ["J1", "J2", "J4", "J5", "J6"]
    assert (4, "J3: 2 A ++ -> D; k3") in model.other_lines


def test_line_without_arrow_does_not_count_as_a_position():
    model = parse_model("A => B; k1\nB -> C; k2")
    assert [r.name for r in model.reactions] == ["J1"]
