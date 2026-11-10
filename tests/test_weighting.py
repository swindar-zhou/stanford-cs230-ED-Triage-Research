import inspect
import numpy as np
from src.weighted_experiment import weights, main

def test_weighting_uses_counts_and_preserves_mean():
    y=np.array([0]*80+[1]*5+[2]*10+[3]*5)
    w=weights(y,1)
    assert np.isclose(w[y].mean(),1)
    assert np.allclose(w*np.bincount(y),25)
    assert w[1]>w[2]>w[0]

def test_zero_alpha_is_unweighted():
    assert np.allclose(weights(np.array([0,0,1,2,3]),0),1)

def test_weighted_runner_does_not_load_test_year():
    source=inspect.getsource(main)
    assert '2022.csv' not in source
    assert '2020.csv' in source and '2021.csv' in source
