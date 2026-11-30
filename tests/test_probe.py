import numpy as np

from lrr.metrics import metrics
from lrr.probes import probe_checks


def test_probe_math_and_controls():
    assert all(check[0] for check in probe_checks(42).values())


def test_within_problem_ranking():
    rows = [dict(problem_id="p", checkpoint_type="fixed", checkpoint_value=128, rollout_id=str(i)) for i in range(3)]
    s, n, p = np.array([6, 0, 6]), np.full(3, 8), np.array([.6, .2, .7])
    report = metrics(rows, s, n, p)
    assert report["ranking_pairs"] == 2
    assert report["continuation_weighted"]["ranking"] == 1
