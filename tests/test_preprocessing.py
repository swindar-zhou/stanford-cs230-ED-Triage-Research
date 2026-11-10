import numpy as np
import pandas as pd
from src.experiment import preprocessor

def test_validation_cannot_change_training_imputation():
    prep = preprocessor(['AGE', 'RFV1'])
    train = pd.DataFrame({'AGE': [20., 40., np.nan], 'RFV1': [10050., 10050., np.nan]})
    prep.fit(train)
    before = prep.named_transformers_['numeric'].named_steps['fill'].statistics_.copy()
    transformed = prep.transform(pd.DataFrame({'AGE': [100.], 'RFV1': [89990.]}))
    assert np.isfinite(transformed).all()
    assert np.array_equal(before, prep.named_transformers_['numeric'].named_steps['fill'].statistics_)
    assert before[0] == 30
