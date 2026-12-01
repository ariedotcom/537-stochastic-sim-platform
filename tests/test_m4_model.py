"""M4 tests: stoichiometry matrix and propensities (spec section 9, M4; section 3).

The first three tests are the M4 acceptance test from the spec.
Run with:  pytest tests/test_m4_model.py -v
"""

import numpy as np
import pytest

from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL
from stochsim.model import compile_model, propensities, propensity_formula


def compiled(text):
    checked = check_model(text)
    assert checked.ok, [p.message for p in checked.errors]
    return compile_model(checked)


def column(model, reaction):
    """A reaction's stoichiometry column as {species: change}."""
    j = model.reaction_names.index(reaction)
    return dict(zip(model.species, model.stoichiometry[:, j].tolist()))


# ---- M4 acceptance -------------------------------------------------------------

def test_column_of_a_plus_b_to_2c():
    model = compiled("J1: A + B -> 2 C; k1\nA = 1\nB = 1\nC = 0\nk1 = 1")
    assert model.species == ["A", "B", "C"]
    assert model.stoichiometry[:, 0].tolist() == [-1, -1, 2]


def test_boundary_row_x_is_all_zeros():
    model = compiled(EXAMPLE_MODEL)
    x_row = model.stoichiometry[model.species.index("X")]
    assert x_row.tolist() == [0, 0, 0, 0, 0, 0]


def test_example_propensities_at_initial_state():
    model = compiled(EXAMPLE_MODEL)
    a = propensities(model, model.x0)
    expected = {"J1": 5.0, "J2": 0.0, "J3": 2.475, "J4": 2.0, "J5": 0.0, "J6": 2.0}
    assert dict(zip(model.reaction_names, a.tolist())) == pytest.approx(expected, rel=1e-12)


# ---- Full check of the example model ------------------------------------------------

def test_example_full_stoichiometry_matrix():
    model = compiled(EXAMPLE_MODEL)
    assert model.species == ["A", "B", "C", "D", "X"]
    assert model.reaction_names == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert model.stoichiometry.tolist() == [
        #  J1  J2  J3  J4  J5  J6
        [-1, +1, -2, +1,  0, +1],   # A
        [-1, +1,  0,  0,  0,  0],   # B
        [+1, -1,  0,  0,  0,  0],   # C
        [ 0,  0, +1,  0, -1,  0],   # D
        [ 0,  0,  0,  0,  0,  0],   # X (boundary)
    ]


def test_example_initial_state_and_boundary_flags():
    model = compiled(EXAMPLE_MODEL)
    assert model.x0.tolist() == [100, 50, 0, 0, 10]
    assert model.boundary.tolist() == [False, False, False, False, True]


def test_example_propensity_formulas():
    model = compiled(EXAMPLE_MODEL)
    assert [propensity_formula(model, j) for j in range(6)] == [
        "k1*A*B", "k2*C", "k3*A*(A-1)/2", "k4", "k5*D", "k6*X"]


# ---- Propensity rules (spec section 3) -----------------------------------------------

def test_a_plus_a_same_as_2a():
    one = compiled("J1: A + A -> B; k\nA = 7\nB = 0\nk = 0.3")
    two = compiled("J1: 2 A -> B; k\nA = 7\nB = 0\nk = 0.3")
    assert propensities(one, one.x0).tolist() == propensities(two, two.x0).tolist()
    assert propensities(one, one.x0)[0] == pytest.approx(0.3 * 7 * 6 / 2)
    assert column(one, "J1") == column(two, "J1") == {"A": -2, "B": 1}


@pytest.mark.parametrize("count, expected", [(0, 0.0), (1, 0.0), (2, 1.0), (3, 3.0), (10, 45.0)])
def test_pair_propensity_counts_pairs(count, expected):
    model = compiled(f"J1: 2 A -> ; k\nA = {count}\nk = 1")
    assert propensities(model, model.x0)[0] == pytest.approx(expected)


def test_boundary_reactant_uses_fixed_count_and_product_row_is_zero():
    model = compiled("J1: $X + A -> B; k1\nJ2: B -> $X; k2\nX = 4\nA = 3\nB = 2\nk1 = 0.5\nk2 = 1")
    assert propensities(model, model.x0).tolist() == pytest.approx([0.5 * 4 * 3, 2.0])
    assert column(model, "J1") == {"X": 0, "A": -1, "B": 1}
    assert column(model, "J2") == {"X": 0, "A": 0, "B": -1}


def test_species_on_both_sides_has_net_change():
    model = compiled("J1: A + B -> A + C; k\nA = 1\nB = 1\nC = 0\nk = 1")
    assert column(model, "J1") == {"A": 0, "B": -1, "C": 1}


def test_shared_rate_constant_and_changed_rates():
    model = compiled("J1: A -> B; k\nJ2: B -> A; k\nA = 2\nB = 3\nk = 0.5")
    assert model.rate_constant_names == ["k"]
    assert propensities(model, model.x0).tolist() == pytest.approx([1.0, 1.5])
    # An event (M13) will change rate constants through a copy of `rates`.
    assert propensities(model, model.x0, rates=np.array([2.0])).tolist() == pytest.approx([4.0, 6.0])


def test_propensities_at_other_states():
    model = compiled(EXAMPLE_MODEL)
    x = np.array([3, 2, 5, 4, 10])
    expected = [0.001 * 3 * 2, 0.1 * 5, 0.0005 * 3 * 2 / 2, 2, 0.05 * 4, 0.2 * 10]
    assert propensities(model, x).tolist() == pytest.approx(expected, rel=1e-12)


def test_large_counts_do_not_overflow():
    model = compiled("J1: 2 A -> ; k\nA = 4000000000\nk = 1")
    assert propensities(model, model.x0)[0] == pytest.approx(4e9 * (4e9 - 1) / 2)


def test_model_with_errors_is_refused():
    with pytest.raises(ValueError):
        compile_model(check_model("J1: A -> B; k"))   # missing values
