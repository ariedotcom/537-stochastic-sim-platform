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


# ---- Agreement criterion (spec section 6), used by V2 and V4 ---------------------------

# Pass marks (team decision, M11; replaces the spec's 95% and |z| > 4).
# Calibrated by simulation, V2 settings (500 runs each, 101 time points):
#   * same model in both simulators: the spec's rule passed only 58 of 120
#     comparisons, because neighbouring time points are correlated and the
#     fraction within 2 swings widely (lowest 77.5%); these marks passed
#     119 of 120;
#   * Tellurium given a rate constant 10% off: failed 34 of 34 comparisons;
#     5% off: failed 11 of 25.
# A fresh set of 100 same-model comparisons, with seeds not used to choose
# these marks, is reported in docs/acceptance/M11.md.
AGREEMENT_WITHIN = 0.80     # at least this fraction of points must have |z| < 2
AGREEMENT_Z_LIMIT = 4.5     # and no point may have |z| above this

@dataclass
class Agreement:
    """z-scores comparing two ensembles at every grid point with t > 0.

    Arrays have shape (grid points with t > 0, species). A point is skipped
    (NaN) when the denominator is 0 and the two values are equal; when the
    denominator is 0 and they differ it counts as a failure (z = inf).
    """
    species: list[str]
    z_mean: np.ndarray
    z_sd: np.ndarray

    @staticmethod
    def _summary(z):
        used = z[~np.isnan(z)]
        within = float(np.mean(np.abs(used) < 2)) if used.size else 1.0
        worst = float(np.max(np.abs(used))) if used.size else 0.0
        return within, worst, int(np.isnan(z).sum()), int(used.size)

    @property
    def mean_summary(self):     # (fraction |z| < 2, max |z|, points skipped, points used)
        return self._summary(self.z_mean)

    @property
    def sd_summary(self):
        return self._summary(self.z_sd)

    @staticmethod
    def _passes(summary):
        within, worst, _, _ = summary
        return within >= AGREEMENT_WITHIN and worst <= AGREEMENT_Z_LIMIT

    @property
    def mean_ok(self) -> bool:
        return self._passes(self.mean_summary)

    @property
    def sd_ok(self) -> bool:
        return self._passes(self.sd_summary)

    @property
    def passed(self) -> bool:
        return self.mean_ok and self.sd_ok


def _z(numerator, denominator):
    """numerator / denominator, with the spec's zero-denominator rule."""
    z = np.empty_like(numerator, dtype=float)
    zero = denominator == 0
    z[~zero] = numerator[~zero] / denominator[~zero]
    z[zero & (numerator == 0)] = np.nan          # equal values: skipped
    z[zero & (numerator != 0)] = np.inf          # different values: a failure
    return z


def agreement(species, grid, m1, s1, n1, m2, s2, n2) -> Agreement:
    """Spec section 6 agreement criterion, at every grid point with t > 0.

    Means and SDs are arrays of shape (grid points, species). Mean and SD are
    judged separately, each over all species and points together; V2 passes
    if both do (team decision, M11).
    """
    later = np.asarray(grid) > 0
    m1, s1, m2, s2 = (np.asarray(a, dtype=float)[later] for a in (m1, s1, m2, s2))
    z_mean = _z(m1 - m2, np.sqrt(s1**2 / n1 + s2**2 / n2))
    z_sd = _z(s1 - s2, np.sqrt(s1**2 / (2 * (n1 - 1)) + s2**2 / (2 * (n2 - 1))))
    return Agreement(species=list(species), z_mean=z_mean, z_sd=z_sd)


# ---- V2 Agreement with Tellurium -------------------------------------------------------

V2_MODEL = EXAMPLE_MODEL      # the V2 model in spec section 6 is the example model
V2_RUNS = 500
V2_T_END = 50.0
V2_DT = 0.5
V2_SEED = 2027                # our ensemble
V2_TELLURIUM_SEED = 2028      # the Tellurium ensemble (set once, before all runs)


def tellurium_available() -> bool:
    try:
        import tellurium  # noqa: F401
    except ImportError:
        return False
    return True


def tellurium_reference(antimony: str, species: list[str], n_runs: int = V2_RUNS,
                        t_end: float = V2_T_END, dt: float = V2_DT,
                        seed: int = V2_TELLURIUM_SEED, progress=None):
    """Gridded mean and SD of n_runs Tellurium Gillespie runs (spec section 6, V2).

    The model is loaded with te.loada. The seed is set once, then each run is
    r.reset(); r.gillespie(0, t_end, points). M11 checked that these gridded
    values are step values (the state at each grid time).
    Returns (grid, mean, sd), each species in the order given.
    """
    import tellurium as te

    points = int(round(t_end / dt)) + 1
    r = te.loada(antimony)
    r.setIntegrator("gillespie")
    r.getIntegrator().setValue("seed", seed)
    selections = ["time"] + list(species)
    runs = np.empty((n_runs, points, len(species)))
    for n in range(n_runs):
        r.reset()
        out = np.array(r.gillespie(0, t_end, points, selections=selections))
        runs[n] = out[:, 1:]
        if progress is not None:
            progress(n + 1, n_runs)
    grid = out[:, 0]
    return grid, runs.mean(axis=0), runs.std(axis=0, ddof=1)


def read_reference_csv(text: str, species: list[str]):
    """Read the reference CSV written by validation/tellurium_reference.py
    (same format as our ensemble CSV). Returns (grid, mean, sd) or raises
    ValueError with a message for the user."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    expected = ["time"] + [f"{s}_{kind}" for s in species for kind in ("mean", "sd")]
    header = lines[0].strip().split(",")
    if header != expected:
        raise ValueError(f"The CSV header should be {','.join(expected)}, "
                         f"but it is {lines[0].strip()}.")
    values = np.array([[float(x) for x in line.split(",")] for line in lines[1:]])
    grid = values[:, 0]
    expected_grid = np.arange(int(round(V2_T_END / V2_DT)) + 1) * V2_DT
    if len(grid) != len(expected_grid) or not np.allclose(grid, expected_grid):
        raise ValueError(f"The CSV should have {len(expected_grid)} rows, at times "
                         f"0, {V2_DT:g}, …, {V2_T_END:g}.")
    return grid, values[:, 1::2], values[:, 2::2]


@dataclass
class V2Result:
    species: list[str]
    grid: np.ndarray
    ours_mean: np.ndarray
    ours_sd: np.ndarray
    ref_mean: np.ndarray
    ref_sd: np.ndarray
    agreement: Agreement
    source: str                 # "Tellurium, run here" or "uploaded CSV"

    @property
    def passed(self) -> bool:
        return self.agreement.passed


def run_v2(reference=None, progress=None) -> V2Result:
    """V2: our ensemble against a Tellurium reference (spec section 6).

    reference is (grid, mean, sd) from an uploaded CSV; if None, Tellurium
    must be installed and is called directly.
    """
    from stochsim.export_antimony import to_antimony

    checked = check_model(V2_MODEL)
    model = compile_model(checked)
    ours = run_ensemble(model, V2_RUNS, V2_T_END, V2_DT, V2_SEED, progress)
    if reference is None:
        reference = tellurium_reference(to_antimony(checked), model.species)
        source = "Tellurium, run here"
    else:
        source = "uploaded CSV"
    grid, ref_mean, ref_sd = reference
    result = agreement(model.species, ours.grid, ours.mean, ours.sd, V2_RUNS,
                       ref_mean, ref_sd, V2_RUNS)
    return V2Result(species=model.species, grid=ours.grid, ours_mean=ours.mean,
                    ours_sd=ours.sd, ref_mean=ref_mean, ref_sd=ref_sd,
                    agreement=result, source=source)
