"""Seeds typed by the user, or generated when none is typed (spec section 4).

Used by the Single run tab (M6) and the Ensemble tab (M9).
"""

from __future__ import annotations

import secrets

# Generated seeds are below one billion, so they are easy to read and retype.
GENERATED_SEED_LIMIT = 10**9


def read_seed(text: str) -> int | None:
    """The seed typed in a seed box, or None if the box is blank.

    A seed must be a whole number >= 0 written with digits only (numpy
    accepts any such number). Anything else raises ValueError with a message
    for the user.
    """
    text = text.strip()
    if text == "":
        return None
    if not text.isdigit():
        raise ValueError("The seed must be a whole number ≥ 0, e.g. 42, or left blank.")
    return int(text)


def new_seed() -> int:
    """A fresh random seed, shown to the user so the run can be repeated."""
    return secrets.randbelow(GENERATED_SEED_LIMIT)
