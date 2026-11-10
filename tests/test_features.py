import inspect
import numpy as np
import pandas as pd
from src import feature_eval, features_v2
from src.feature_eval import GROUP_COLUMNS, MultiHot
from src.features_v2 import FORBIDDEN, FORBIDDEN_PREFIXES, arrival_hour_block


def test_no_outcome_or_excluded_variables_in_feature_groups():
    used = {c for cols in GROUP_COLUMNS.values() for c in cols}
    assert not used & FORBIDDEN
    assert not [c for c in used if c.startswith(FORBIDDEN_PREFIXES)]


def test_feature_code_never_reads_test_year():
    for module in (feature_eval, features_v2):
        assert '2022.csv' not in inspect.getsource(module)
    assert 2022 not in features_v2.YEARS


def test_arrival_hour_blocks():
    assert arrival_hour_block(pd.Series(['0030', '0615', '1259', '2359', '-9'])).tolist() == [0, 1, 2, 3, -1]


def test_multihot_uses_training_vocabulary_and_rare_bucket():
    m = MultiHot(min_count=2).fit(np.array([[10, 20, 0], [10, 30, 0], [20, 0, 0]]))
    assert m.vocab_.tolist() == [10, 20]
    assert m.transform(np.array([[10, 99, 0]])).tolist() == [[1, 0, 1]]


def test_transfer_types_never_reads_test_year():
    from src import transfer_types
    assert '2022.csv' not in inspect.getsource(transfer_types)
    assert 2022 not in transfer_types.YEARS
    assert transfer_types.is_mh(11550) and not transfer_types.is_mh(10501)
