"""The metric helpers decide every number in the README, so check them by hand."""
import numpy as np
import pytest

from src.metrics import best_f1_threshold, scores_at


def test_scores_at_counts_and_f1():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
    s = scores_at(y, p, threshold=0.5)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)


def test_best_threshold_matches_brute_force():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    thr, f1 = best_f1_threshold(y, p)
    # cutoff 0.35 flags [0.4, 0.35, 0.8] -> precision 2/3, recall 1 -> F1 0.8 (the best possible)
    assert thr == pytest.approx(0.35)
    assert f1 == pytest.approx(0.8)
    assert scores_at(y, p, thr)["f1"] == pytest.approx(f1)


def test_nothing_flagged_gives_zero_not_crash():
    s = scores_at(np.array([0, 1]), np.array([0.1, 0.2]), threshold=0.9)
    assert s["f1"] == 0.0 and s["precision"] == 0.0 and s["recall"] == 0.0
