"""Validation tests (spec section 6). M10: V1 and V3. V2 (M11) and V4, V5
(M14) are added later.

Each test uses a fixed model and fixed seeds written below, so it gives the
same result every time (spec section 9), whatever is in the Model tab.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from stochsim.checker import check_model
from stochsim.csv_output import ensemble_to_csv, run_to_csv
from stochsim.ensemble import run_ensemble
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import Run, single_run
from stochsim.model import compile_model

# The V1 model (spec section 6): births at rate k1, deaths at rate k2 * A.
# At steady state A is Poisson-distributed with mean k1 / k2 = 100.
V1_MODEL = """\
J1: -> A; k1
J2: A -> ; k2
A = 0
k1 = 10
k2 = 0.1
"""


def compiled(text: str):
    checked = check_model(text)
    assert checked.ok, [p.message for p in checked.errors]
    return compile_model(checked)


# ---- V1 Steady-state spread --------------------------------------------------------

V1_RUNS = 1000
V1_T_END = 200.0
V1_SEED = 2026            # fixed seed for this statistical test (spec section 9)
V1_POISSON_MEAN = 100.0
# Pass limits exactly as spec section 6 writes them.
V1_RATIO_LIMIT = 3 * math.sqrt(2 / 999)   # ≈ 0.134
V1_MEAN_LIMIT = 0.95                      # 3 SE of the mean: 3 * sqrt(100 / 1000)


@dataclass
class V1Result:
    final_a: np.ndarray       # final A of each run (length 1000)
    mean: float
    variance: float           # sample variance (divides by N - 1)
    ratio: float              # variance / mean; 1 for a Poisson distribution
    ratio_ok: bool
    mean_ok: bool
    seed: int

    @property
    def passed(self) -> bool:
        return self.ratio_ok and self.mean_ok


def run_v1(progress=None, seed: int = V1_SEED) -> V1Result:
    """V1 (spec section 6): 1000 runs of the V1 model to t = 200.

    Only the final values matter, so the time grid is just t = 0 and t = 200.
    """
    model = compiled(V1_MODEL)
    result = run_ensemble(model, V1_RUNS, V1_T_END, V1_T_END, seed, progress)
    final_a = result.final_states[:, model.species.index("A")]
    return judge_v1(final_a, seed)


def judge_v1(final_a, seed: int) -> V1Result:
    """Apply the V1 pass criteria (spec section 6) to the final values of A.

    Separate from run_v1 so the tests can check that made-up data which is
    not Poisson(100) is judged FAIL.
    """
    final_a = np.asarray(final_a, dtype=float)
    mean = float(final_a.mean())
    variance = float(final_a.var(ddof=1))
    ratio = variance / mean
    return V1Result(
        final_a=final_a, mean=mean, variance=variance, ratio=ratio,
        ratio_ok=abs(ratio - 1) < V1_RATIO_LIMIT,
        mean_ok=abs(mean - V1_POISSON_MEAN) < V1_MEAN_LIMIT,
        seed=seed)


def poisson_pmf(k: np.ndarray, mean: float) -> np.ndarray:
    """P(A = k) for a Poisson distribution, computed with logarithms so large
    k does not overflow."""
    k = np.asarray(k, dtype=float)
    log_p = k * math.log(mean) - mean - np.array([math.lgamma(x + 1) for x in k])
    return np.exp(log_p)


# ---- V3 Seed test ---------------------------------------------------------------------

V3_SEEDS = (42, 42, 43)   # spec section 6: seed 42 twice, then seed 43
V3_T_END = 100.0          # single run
V3_ENSEMBLE_RUNS = 50
V3_ENSEMBLE_T_END = 50.0
V3_ENSEMBLE_DT = 0.5


@dataclass
class CsvCheck:
    """One CSV produced for V3, identified by its SHA-256 fingerprint."""
    seed: int
    size: int                 # bytes
    sha256: str


@dataclass
class V3Result:
    single: list[CsvCheck]        # seeds 42, 42, 43
    ensemble: list[CsvCheck]      # seeds 42, 42, 43
    runs: list[Run]               # the three single runs (for the figure)

    @staticmethod
    def _same(checks):            # seed 42 twice: identical bytes
        return checks[0].sha256 == checks[1].sha256

    @staticmethod
    def _different(checks):       # seed 42 vs 43: different bytes
        return checks[0].sha256 != checks[2].sha256

    @property
    def single_same(self) -> bool:
        return self._same(self.single)

    @property
    def single_different(self) -> bool:
        return self._different(self.single)

    @property
    def ensemble_same(self) -> bool:
        return self._same(self.ensemble)

    @property
    def ensemble_different(self) -> bool:
        return self._different(self.ensemble)

    @property
    def passed(self) -> bool:
        return (self.single_same and self.single_different
                and self.ensemble_same and self.ensemble_different)


def _fingerprint(seed: int, text: str) -> CsvCheck:
    data = text.encode("utf-8")
    return CsvCheck(seed=seed, size=len(data), sha256=hashlib.sha256(data).hexdigest())


def run_v3() -> V3Result:
    """V3 (spec section 6) on the spec's example model.

    Every run starts from scratch (a fresh model and generator), exactly as
    when a user presses Run twice with the same seed.
    """
    single, ensemble, runs = [], [], []
    for seed in V3_SEEDS:
        run = single_run(compiled(EXAMPLE_MODEL), V3_T_END, seed)
        runs.append(run)
        single.append(_fingerprint(seed, run_to_csv(run)))
        result = run_ensemble(compiled(EXAMPLE_MODEL), V3_ENSEMBLE_RUNS,
                              V3_ENSEMBLE_T_END, V3_ENSEMBLE_DT, seed)
        ensemble.append(_fingerprint(seed, ensemble_to_csv(result)))
    return V3Result(single=single, ensemble=ensemble, runs=runs)
