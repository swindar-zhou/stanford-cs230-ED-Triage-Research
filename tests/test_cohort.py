import numpy as np
import pandas as pd
from src.build_cohort import label_row, clean_features, FLAGS, FEATURES

def row(**changes):
    r = {c: 0 for c in FLAGS}
    r.update(AGE=50, ADMIT=-7)
    r.update(changes)
    return r

def test_destinations():
    assert label_row(row(NOFU=1))[0] == 0
    assert label_row(row(ADMITHOS=1, ADMIT=1))[0] == 1
    assert label_row(row(ADMITHOS=1, ADMIT=2))[0] == 2
    assert label_row(row(TRANOTH=1))[0] == 3
    assert label_row(row(TRANPSYC=1))[0] == 3
    assert label_row(row(OBSHOS=1, ADMIT=6))[0] == 2

def test_ambiguous_is_not_discharge():
    assert label_row(row())[0] == -1
    assert label_row(row(ADMITHOS=1, ADMIT=-8))[0] == -1
    assert label_row(row(ADMITHOS=1, TRANOTH=1, ADMIT=1))[0] == -1
    assert label_row(row(OBSDIS=1, ADMITHOS=1, ADMIT=1))[0] == -1
    assert label_row(row(LEFTAMA=1, RETREFFU=1))[0] == -1
    assert label_row(row(NOFU=1, AGE=17))[0] == -1

def test_special_codes_and_units():
    r = {c: 1 for c in FEATURES}
    r.update(AGE=50, TEMPF=986, PULSE=998, BPDIAS=998, POPCT=-9, IMMEDR=-8, RFV1=10050)
    x = clean_features(pd.DataFrame([r]))
    assert x.TEMPF.iloc[0] == 98.6
    assert x[['PULSE', 'BPDIAS', 'POPCT', 'IMMEDR']].isna().all().all()

def test_outcome_columns_never_features():
    assert not set(FEATURES) & set(FLAGS + ['ADMIT', 'LOS', 'HDDIAG1', 'year', 'hospital', 'record_id'])
