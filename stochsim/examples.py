"""Example models quoted from the specification."""

# Spec section 1, "Input example (model text)". Pre-fills the text box (spec section 5).
EXAMPLE_MODEL = """\
# Reactions
J1: A + B -> C; k1
J2: C -> A + B; k2
J3: 2 A -> D; k3
J4: -> A; k4
J5: D -> ; k5
$X -> A; k6
# Initial amounts (molecule counts)
A = 100
B = 50
C = 0
D = 0
X = 10
# Rate constants
k1 = 0.001
k2 = 0.1
k3 = 0.0005
k4 = 2
k5 = 0.05
k6 = 0.2
"""
