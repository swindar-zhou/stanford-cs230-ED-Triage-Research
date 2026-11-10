import inspect
import numpy as np
from src import rigor_eval
from src.rigor_eval import apply_t, temperature, net_benefit, recall_at


def test_never_reads_test_year():
    assert '2022.csv' not in inspect.getsource(rigor_eval)


def test_temperature_recovers_known_scaling():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 4)) * 2
    p_true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(4, p=row) for row in p_true])
    over = apply_t(p_true, 0.5)                    # sharpened = overconfident
    assert abs(temperature(np.log(over), y) - 2.0) < 0.25


def test_net_benefit_and_weighted_recall():
    y = np.array([1, 0, 0, 1]); s = np.array([.9, .8, .1, .05])
    assert np.isclose(net_benefit(y, s, [0.5])[0], 1 / 4 - 1 / 4 * 1)
    assert recall_at(y, s, .5) == .5
    assert recall_at(y, s, .5, w=np.array([1, 1, 1, 1.])) == .5
