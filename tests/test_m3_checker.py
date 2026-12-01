"""M3 tests: values, events and errors (spec section 9, M3; section 2 rules).

Each problem is compared as (kind, line, symbol) so the tests do not depend
on the exact wording of messages, except where the spec gives the wording
("Missing value for k2", "Syntax error on line n").
The first group is the M3 acceptance test from the spec, one test per bullet.
Run with:  pytest tests/test_m3_checker.py -v
"""

from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL


def problems(items):
    return [(p.kind, p.line, p.symbol) for p in items]


def with_line(model_text, old, new):
    """The model text with one line replaced (the old line must exist)."""
    assert old in model_text
    return model_text.replace(old, new)


# ---- M3 acceptance -----------------------------------------------------------

def test_example_model_loads():
    model = check_model(EXAMPLE_MODEL)
    assert model.ok and model.errors == [] and model.warnings == []
    assert model.initial_amounts == {"A": 100, "B": 50, "C": 0, "D": 0, "X": 10}
    assert model.rate_values == {"k1": 0.001, "k2": 0.1, "k3": 0.0005,
                                 "k4": 2.0, "k5": 0.05, "k6": 0.2}


def test_deleting_k2_gives_missing_value_for_k2():
    model = check_model(with_line(EXAMPLE_MODEL, "k2 = 0.1\n", ""))
    assert [p.message for p in model.errors] == ["Missing value for k2"]


def test_too_many_reactant_molecules_with_line_number():
    # The spec writes "J1: A + 2 B -> C"; here it replaces J1's reactants.
    model = check_model(with_line(EXAMPLE_MODEL, "J1: A + B -> C; k1", "J1: A + 2 B -> C; k1"))
    assert problems(model.errors) == [("too_many_reactants", 2, "J1")]


def test_wrong_arrow_is_syntax_error_with_line_number():
    model = check_model("A => B; k\nA = 1\nB = 0\nk = 1")
    assert [p.message for p in model.errors] == ["Syntax error on line 1"]


def test_species_amount_forms():
    def amount_line(value):
        return with_line(EXAMPLE_MODEL, "A = 100\n", f"A = {value}\n")
    assert check_model(amount_line("1e2")).initial_amounts["A"] == 100
    assert problems(check_model(amount_line("100.5")).errors) == [("not_whole", 9, "A")]
    assert problems(check_model(amount_line("-5")).errors) == [("negative", 9, "A")]


def test_unused_symbol_gives_warning_and_model_still_loads():
    model = check_model(EXAMPLE_MODEL + "k7 = 1\n")
    assert model.ok
    assert problems(model.warnings) == [("unused", 21, "k7")]


def test_m1_generated_text_parses_without_error():
    text = ("J1: A + B -> C; k1\n$X -> A; k6\nA = 100\nB = 50\nC = 0\nX = 10\n"
            "k1 = 0.001\nk6 = 0.2\nat time > 20: A = 0")
    model = check_model(text)
    assert model.ok and model.warnings == []
    event = model.events[0]
    assert (event.line, event.trigger, event.threshold) == (9, "time", 20.0)
    assert [(a.target, a.value, a.symbol) for a in event.assignments] == [("A", 0, None)]


def test_input_a_syntax_error_line_adds_no_symbols():
    text = "J1: A -> B; k1\nJ2: B => C; k2\nA = 10\nB = 0\nk1 = 1"
    model = check_model(text)
    assert [p.message for p in model.errors] == ["Syntax error on line 2"]
    assert model.warnings == []


def test_input_b_all_errors_reported_together():
    text = "J1: A + B -> C; k1\nJ1: C -> A; A\nA = 10\nA = 5\nB = 0\nk1 = 1"
    assert problems(check_model(text).errors) == [
        ("duplicate_name", 2, "J1"),
        ("species_and_rate_constant", 2, "A"),
        ("assigned_twice", 4, "A"),
        ("missing_value", None, "C"),
    ]


def test_input_c_reaction_and_event_rules():
    text = "J1: 2 A + B -> C; k1\nat time < 5: A = 0\nat A > 3: A = 0.5"
    assert problems(check_model(text).errors) == [
        ("too_many_reactants", 1, "J1"),
        ("syntax", 2, None),
        ("event_species_not_whole", 3, "A"),
        ("missing_value", None, "A"),
        ("missing_value", None, "B"),
        ("missing_value", None, "C"),
        ("missing_value", None, "k1"),
    ]


# ---- More rules from spec section 2 -------------------------------------------

V1 = "J1: -> A; k1\nJ2: A -> ; k2\nA = 0\nk1 = 10\nk2 = 0.1\n"   # spec section 6


def test_v1_model_loads():
    assert check_model(V1).ok


def test_boundary_species_count_toward_reactant_limit():
    model = check_model("$X + 2 A -> B; k\nX = 1\nA = 1\nB = 0\nk = 1")
    assert problems(model.errors) == [("too_many_reactants", 1, "J1")]


def test_a_plus_a_plus_a_is_too_many():
    model = check_model("A + A + A -> B; k\nA = 1\nB = 0\nk = 1")
    assert problems(model.errors) == [("too_many_reactants", 1, "J1")]


def test_negative_rate_constant():
    model = check_model(V1.replace("k2 = 0.1", "k2 = -0.1"))
    assert problems(model.errors) == [("negative", 5, "k2")]


def test_zero_values_are_allowed():
    assert check_model(V1.replace("k1 = 10", "k1 = 0")).ok


def test_unused_symbol_given_twice_is_only_a_warning():
    model = check_model(V1 + "k7 = 1\nk7 = 2\n")
    assert model.ok and problems(model.warnings) == [("unused", 6, "k7")]


def test_rate_constant_given_twice():
    assert problems(check_model(V1 + "k1 = 3\n").errors) == [("assigned_twice", 6, "k1")]


def test_number_forms():
    model = check_model(V1.replace("k2 = 0.1", "k2 = 1e-3").replace("A = 0", "A = 1.0e1"))
    assert model.ok
    assert model.rate_values["k2"] == 0.001 and model.initial_amounts["A"] == 10


def test_comments_and_blank_lines_ignored_in_values():
    assert check_model("# model\n\n" + V1.replace("k1 = 10", "k1 = 10   # births")).ok


def test_other_syntax_errors():
    for bad in ["A = ", "= 5", "A = 1 2", "A == 1", "A = +5", "time = 1", "A = abc",
                "at time > 5 A = 0", "at time > 5:", "at time > 5: A = 0,", "at > 5: A = 0",
                "at time >= 5: A = 0", "at time > 5: A = time", "hello"]:
        model = check_model(V1 + bad)
        assert problems(model.errors) == [("syntax", 6, None)], bad


def test_valid_events():
    text = V1 + "\n".join([
        "at time > 20: A = 0",
        "at A > 150: k1 = 0",
        "at time > 5: k1 = k2, k2 = A, k1 = 2.5",
        "at time > 7: A = A",
    ])
    model = check_model(text)
    assert model.ok, [p.message for p in model.errors]
    assert [(e.line, e.trigger, e.threshold) for e in model.events] == [
        (6, "time", 20.0), (7, "A", 150.0), (8, "time", 5.0), (9, "time", 7.0)]
    assert [(a.target, a.value, a.symbol) for a in model.events[2].assignments] == [
        ("k1", None, "k2"), ("k2", None, "A"), ("k1", 2.5, None)]


def test_event_rule_errors():
    text = V1 + "\n".join([
        "at k1 > 5: A = 0",       # 6: trigger is a rate constant
        "at Z > 5: A = 0",        # 7: trigger is not a symbol
        "at time > 5: Z = 0",     # 8: target is not a symbol
        "at time > 5: A = Z",     # 9: value is not a symbol
        "at time > 5: A = k1",    # 10: species set to a rate constant
        "at time > 5: A = -1",    # 11: negative
        "at time > 5: k1 = -1",   # 12: negative
    ])
    assert problems(check_model(text).errors) == [
        ("event_trigger_not_species", 6, "k1"),
        ("event_trigger_not_species", 7, "Z"),
        ("event_target_unknown", 8, "Z"),
        ("event_value_unknown", 9, "Z"),
        ("event_species_set_to_rate_constant", 10, "A"),
        ("event_negative", 11, "A"),
        ("event_negative", 12, "k1"),
    ]


def test_event_may_refer_to_reactions_written_after_it():
    text = "at time > 1: A = 0\nJ1: -> A; k1\nA = 0\nk1 = 1"
    assert check_model(text).ok


def test_symbols_from_broken_reaction_line_are_not_added():
    # Line 2 is a syntax error, so C and k2 need no values.
    text = "J1: A -> B; k1\nJ2: B -> C ->; k2\nA = 1\nB = 0\nk1 = 1"
    assert problems(check_model(text).errors) == [("syntax", 2, None)]


def test_duplicate_name_from_automatic_naming():
    text = "J2: A -> B; k1\nB -> A; k2\nA = 1\nB = 0\nk1 = 1\nk2 = 1"
    assert problems(check_model(text).errors) == [("duplicate_name", 2, "J2")]


def test_empty_model_has_no_errors():
    model = check_model("")
    assert model.ok and model.reactions == []



# ---- Reaction name equal to a species or rate-constant name (team decision, M3)

def test_reaction_named_like_a_species():
    text = "A: B -> A; k\nA = 0\nB = 1\nk = 1"
    model = check_model(text)
    assert problems(model.errors) == [("reaction_name_clash", 1, "A")]
    assert model.errors[0].message == (
        "Reaction A has the same name as a species; rename one of them (line 1)")


def test_reaction_named_like_a_rate_constant_used_later():
    text = "k2: A -> B; k1\nB -> A; k2\nA = 1\nB = 0\nk1 = 1\nk2 = 1"
    assert problems(check_model(text).errors) == [("reaction_name_clash", 1, "k2")]


def test_automatic_name_clash_says_so():
    # The unnamed reaction on line 1 is J1, and J1 is also a species.
    text = "-> J1; k\nJ1 = 0\nk = 1"
    model = check_model(text)
    assert problems(model.errors) == [("reaction_name_clash", 1, "J1")]
    assert "(named automatically)" in model.errors[0].message
