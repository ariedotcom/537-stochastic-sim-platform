"""Plot thinning (team decision, M6): very long runs are drawn from a thinned
set of points; the CSV keeps every row.
Run with:  pytest tests/test_plot_thinning.py -v
"""

import numpy as np

from stochsim.checker import check_model
from stochsim.csv_output import run_to_csv
from stochsim.examples import EXAMPLE_MODEL
from stochsim.gillespie import Run, single_run
from stochsim.model import compile_model
from stochsim.plots import PLOT_ROW_LIMIT, PLOT_SLICES, is_thinned, step_plot, thin_steps


def random_walk_run(rows, seed=0):
    """A long made-up run: one species doing a random walk, sorted times."""
    rng = np.random.default_rng(seed)
    times = np.concatenate([[0.0], np.cumsum(rng.exponential(0.01, rows - 1))])
    counts = 1000 + np.cumsum(rng.choice([-1, 1], rows))
    return Run(species=["A"], times=times, counts=counts.reshape(-1, 1).astype(np.int64))


def test_runs_the_spec_needs_are_not_thinned():
    assert PLOT_ROW_LIMIT > 4_100 * 4
    model = compile_model(check_model(EXAMPLE_MODEL))
    run = single_run(model, 100.0, 42)
    assert not is_thinned(run)
    assert len(step_plot(run, ["A"], 100.0).data[0].x) == len(run.times) + 1   # + point at t_end


def test_long_run_is_thinned_to_a_small_number_of_points():
    run = random_walk_run(300_000)
    assert is_thinned(run)
    trace = step_plot(run, ["A"], float(run.times[-1]) + 1).data[0]
    assert len(trace.x) <= 4 * PLOT_SLICES + 1
    assert trace.line.shape == "hv"


def test_every_drawn_point_is_a_real_point_of_the_run():
    run = random_walk_run(100_000)
    rows = thin_steps(run.times, run.counts[:, 0])
    assert np.all(np.diff(rows) > 0)                 # in time order, no repeats
    assert rows[0] == 0 and rows[-1] == len(run.times) - 1   # first and last kept


def test_lowest_and_highest_count_in_every_slice_are_kept():
    run = random_walk_run(100_000, seed=3)
    times, values = run.times, run.counts[:, 0]
    rows = thin_steps(times, values)
    slice_of = np.minimum((PLOT_SLICES * (times - times[0]) / (times[-1] - times[0])).astype(int),
                          PLOT_SLICES - 1)
    for s in np.unique(slice_of)[::50]:              # every 50th slice, for speed
        full = values[slice_of == s]
        drawn = values[rows][slice_of[rows] == s]
        assert drawn.min() == full.min() and drawn.max() == full.max()
    assert values[rows].min() == values.min() and values[rows].max() == values.max()


def test_thinned_plot_keeps_extension_rule_and_csv_keeps_every_row():
    run = random_walk_run(50_000)
    t_end = float(run.times[-1]) + 5
    x = step_plot(run, ["A"], t_end).data[0].x
    assert x[-1] == t_end                            # still extended to t_end
    assert len(run_to_csv(run).splitlines()) == 50_000 + 1


def test_thinned_capped_run_ends_at_the_stop():
    run = random_walk_run(50_000)
    run.stopped_at_cap = True
    figure = step_plot(run, ["A"], float(run.times[-1]) + 5)
    assert figure.data[0].x[-1] == run.times[-1]     # not extended
    assert len(figure.layout.shapes) == 1            # dashed stop line
