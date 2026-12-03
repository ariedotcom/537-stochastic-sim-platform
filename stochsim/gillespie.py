"""M5: one stochastic run with the Gillespie direct method.

Spec references:
  - section 3, Steps 1-4 (the algorithm, followed line by line below)
  - section 4, "Seeds" (a single run uses numpy.random.default_rng(seed))
  - section 9, M5 (acceptance test)

Events (spec section 3.1): fixed-time events ("at time > T", from M13) and
state-triggered events ("at A > c", from M15). State-triggered events are
checked at t = 0, after every firing and after every event group; each
event fires once.

Firing cap (team decision, M6): a run stops after MAX_FIRINGS reaction
firings, keeping everything simulated so far, and is marked as stopped
early. This protects the app from models that grow without limit. The
largest run the spec needs (V1 model, t_end = 200) has about 4,000 firings.

Random numbers: every step draws r1 and then r2 with two separate calls to
rng.random(), always in that order (spec section 3, Step 3). Keeping exactly
this order is what makes a seed reproduce a run byte for byte (V3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from stochsim.model import CompiledModel, propensities

# Most firings one run may have (team decision, M6). About 50 s of
# computing and 250 MB of memory at the cap, measured with our engine.
MAX_FIRINGS = 1_000_000


@dataclass
class Run:
    """The record of one run: one row per recorded state.

    Row 0 is the initial state at t = 0; then one row per reaction firing.
    If stopped_at_cap is True, the run reached MAX_FIRINGS before t_end and
    the state after the last recorded time is unknown.
    """
    species: list[str]
    times: np.ndarray    # float64, shape (rows,)
    counts: np.ndarray   # int64, shape (rows, number of species)
    stopped_at_cap: bool = False


def simulate(model: CompiledModel, t_end: float, rng,
             max_firings: int | None = None) -> Run:
    """One Gillespie direct-method run from t = 0 to t_end (spec section 3).

    rng is a random number generator with a .random() method, e.g.
    numpy.random.default_rng(seed). Use single_run() to run from a seed.
    max_firings defaults to MAX_FIRINGS (looked up when the run starts, so
    tests can lower it).
    """
    if not (math.isfinite(t_end) and t_end >= 0):
        raise ValueError("t_end must be a number >= 0")
    limit = MAX_FIRINGS if max_firings is None else max_firings
    stopped_at_cap = False

    nu = model.stoichiometry
    t = 0.0
    x = model.x0.copy()
    rates = model.rates.copy()     # events may change rate constants (M13)
    times = [t]            # the initial state is recorded at t = 0
    states = [x.copy()]

    # Fixed-time events, earliest first; events with the same time keep file
    # order. `next_event` points at the earliest one not yet fired.
    fixed = sorted(model.fixed_events or [], key=lambda e: e.time)
    next_event = 0

    # State-triggered events in file order, and which have fired (once each).
    state_events = list(model.state_events or [])
    fired = [False] * len(state_events)

    def check_state_events() -> None:
        """Spec section 3.1: every unfired state-triggered event whose
        condition is true forms a group, applied at the current t with its
        own row; then check again, until no more are true."""
        while True:
            due = [k for k, e in enumerate(state_events)
                   if not fired[k] and x[e.species] > e.threshold]
            if not due:
                return
            _apply_group([state_events[k] for k in due], x, rates)
            for k in due:
                fired[k] = True
            times.append(t)
            states.append(x.copy())

    check_state_events()           # checked at t = 0

    while True:
        # Step 1: every propensity, and their total a0. a0 is taken as the
        # last running total, so it is exactly the number that the choice
        # of reaction below is compared against.
        a = propensities(model, x, rates)
        cumulative = np.cumsum(a)
        a0 = float(cumulative[-1]) if len(cumulative) else 0.0
        T = fixed[next_event].time if next_event < len(fixed) else math.inf

        # Step 2: nothing can happen any more, unless a fixed-time event is
        # pending; then go to the event with tau = infinity and draw no
        # random numbers (spec section 3, Step 2).
        if a0 <= 0.0:
            if T > t_end:
                break
            tau, j = math.inf, -1
        else:
            # Step 3: r1 decides WHEN, r2 decides WHICH, always in this order.
            r1 = rng.random()
            r2 = rng.random()
            tau = -math.log(1.0 - r1) / a0     # 1 - r1 is in (0, 1], so no log(0)
            # Smallest j with a_1 + ... + a_j > r2 * a0. A reaction with zero
            # propensity adds nothing to the running total, so it is never chosen.
            j = int(np.searchsorted(cumulative, r2 * a0, side="right"))
            if j == len(a):
                # Only possible if rounding makes r2 * a0 equal a0 (r2 within
                # about 1e-16 of 1). Take the last reaction that can fire.
                j = int(np.flatnonzero(a > 0)[-1])

        # Spec section 3.1: if the next fixed-time event comes before the
        # next firing (T < t + tau) and not after t_end, jump to T, apply the
        # event group, discard tau and j, and go back to Step 1.
        if T < t + tau and T <= t_end:
            group = []
            while next_event < len(fixed) and fixed[next_event].time == T:
                group.append(fixed[next_event])
                next_event += 1
            t = T
            _apply_group(group, x, rates)
            times.append(t)
            states.append(x.copy())
            check_state_events()   # checked after every event group
            continue

        # Step 4: stop if the next firing would be after t_end; otherwise fire.
        if t + tau > t_end:
            break
        # Firing cap: another firing is due before t_end, but the run has
        # already had the most firings allowed. Stop and say so.
        if len(times) - 1 >= limit:
            stopped_at_cap = True
            break
        t += tau
        x += nu[:, j]
        times.append(t)
        states.append(x.copy())
        check_state_events()       # checked after every firing

    return Run(species=list(model.species),
               times=np.array(times, dtype=np.float64),
               counts=np.array(states, dtype=np.int64),
               stopped_at_cap=stopped_at_cap)


def _apply_group(group: list, x: np.ndarray, rates: np.ndarray) -> None:
    """Apply one event group (spec section 3.1, Event groups).

    1. Evaluate the right-hand side of every assignment in every event of the
       group, using the state before any of them is applied.
    2. Apply the assignments in file order.
    (Each event is in exactly one group, so each fires once. The caller
    appends the record row.)
    """
    values = []
    for event in group:
        for item in event.assignments:
            if item.source == "number":
                values.append(item.value)
            elif item.source == "species":
                values.append(x[item.index])
            else:
                values.append(rates[item.index])
    k = 0
    for event in group:
        for item in event.assignments:
            if item.target_is_species:
                x[item.target] = int(values[k])     # M3: always a whole number
            else:
                rates[item.target] = float(values[k])
            k += 1


def single_run(model: CompiledModel, t_end: float, seed: int,
               max_firings: int | None = None) -> Run:
    """A single run from a seed, as in spec section 4."""
    return simulate(model, t_end, np.random.default_rng(seed), max_firings)
