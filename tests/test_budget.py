import inspect
import numpy as np
from src import budget_eval
from src.budget_eval import alert_counts, budget_metrics, top_k_hits


def test_alert_counts_round_and_floor_at_one():
    assert alert_counts(1000, [0.01, 0.1]) == {0.01: 10, 0.1: 100}
    assert alert_counts(10, [0.01]) == {0.01: 1}


def test_top_k_recall_and_ppv():
    truth = np.array([1, 0, 1, 0, 0, 1])
    score = np.array([.9, .8, .7, .1, .2, .05])
    assert top_k_hits(truth, score, 2) == 1
    m = budget_metrics(truth, score, 3)
    assert m['tp'] == 2 and np.isclose(m['recall'], 2 / 3) and np.isclose(m['ppv'], 2 / 3)


def test_budget_metrics_ignore_threshold_and_scale():
    truth = np.array([0, 1, 0, 1])
    score = np.array([.01, .04, .02, .03])  # never wins argmax, still ranked perfectly
    assert budget_metrics(truth, score, 2)['recall'] == 1.0
    assert budget_metrics(truth, score * 50, 2) == budget_metrics(truth, score, 2)


def test_budget_runner_does_not_load_test_year():
    source = inspect.getsource(budget_eval)
    assert '2022.csv' not in source
    assert '2020.csv' in source and '2021.csv' in source
