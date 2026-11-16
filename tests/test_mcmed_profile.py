import json
import numpy as np
import pandas as pd
from src.mcmed_profile import profile, suppress, report, MIN_CELL


def fake_visits(n=4000, seed=0):
    """Synthetic visits in the MC-MED column layout. Not real data."""
    rng = np.random.default_rng(seed)
    esi = rng.choice([1, 2, 3, 4, 5], n, p=[0.01, 0.24, 0.65, 0.09, 0.01])
    p_icu = np.select([esi == 1, esi == 2], [0.4, 0.05], 0.005)
    u = rng.random(n)
    dispo = np.where(u < p_icu, 'ICU', np.where(u < p_icu + 0.25, 'Inpatient', np.where(u < p_icu + 0.38, 'Observation', 'Discharge')))
    labels = {1: '1-Resuscitation', 2: '2-Emergent', 3: '3-Urgent', 4: '4-Semi-Urgent', 5: '5-Non-Urgent'}
    v = pd.DataFrame({'MRN': rng.integers(0, n // 2, n), 'CSN': np.arange(n),
                      'Arrival_time': (pd.Timestamp('2250-01-01', tz='UTC') + pd.to_timedelta(rng.integers(0, 600 * 24, n), unit='h')).strftime('%Y-%m-%dT%H:%M:%SZ'), 'Age': rng.integers(18, 90, n),
                      'Gender': rng.choice(['F', 'M'], n), 'Means_of_arrival': rng.choice(['Self', 'Ambulance'], n),
                      'Triage_Temp': rng.normal(37, 0.5, n), 'Triage_HR': rng.normal(85, 15, n), 'Triage_RR': rng.normal(17, 3, n),
                      'Triage_SpO2': rng.normal(97, 2, n), 'Triage_SBP': rng.normal(130, 20, n), 'Triage_DBP': rng.normal(80, 10, n),
                      'Triage_acuity': [labels[e] for e in esi], 'CC': rng.choice(['CHEST PAIN', 'ABDOMINAL PAIN', 'SHORTNESS OF BREATH', ''], n),
                      'ED_dispo': dispo, 'Hours_to_next_visit': np.where(rng.random(n) < 0.1, rng.uniform(1, 200, n), np.nan),
                      'Dispo_class_next_visit': rng.choice(['Discharge', 'Inpatient', 'ICU'], n),
                      'Hosp_LOS': np.where(dispo == 'Discharge', np.nan, rng.uniform(0.5, 6, n)),
                      'Admit_service': np.where(dispo == 'Discharge', None, rng.choice(['Medicine', 'Surgery', 'Rare Service'], n, p=[0.6, 0.399, 0.001]))})
    v.loc[rng.random(n) < 0.03, 'Triage_HR'] = np.nan
    v.loc[:2, 'Triage_acuity'] = 'Unknown'
    return v


def test_profile_runs_and_esi_is_informative():
    p = profile(fake_visits())
    assert p['visits'] == 4000
    assert sum(x['n'] or 0 for x in p['destination_mix'].values()) <= 4000
    assert p['esi_only_auroc']['icu_vs_rest_all_visits'] > 0.8            # built into the fake data
    assert 0 <= p['bounce_back_after_discharge']['returned_within_72h'] <= 1
    assert all(r['n'] >= 100 for r in p['chief_complaints']['highest_icu_rate'])
    assert '## 4.' in report(p, None)


def test_small_cells_are_suppressed_everywhere():
    p = profile(fake_visits())
    def walk(o):
        if isinstance(o, dict):
            for x in o.values(): yield from walk(x)
        elif isinstance(o, list):
            for x in o: yield from walk(x)
        else:
            yield o
    ints = [x for x in walk(p) if isinstance(x, int) and not isinstance(x, bool)]
    assert ints and all(x == 0 or x >= MIN_CELL for x in ints)
    assert p['esi_by_destination']['unknown'].get('ICU') is None or p['esi_by_destination']['unknown']['ICU'] >= MIN_CELL
    assert suppress({'a': 3, 'b': [12, 1], 'c': True, 'd': 0.004}) == {'a': None, 'b': [12, None], 'c': True, 'd': 0.004}
    json.dumps(p, default=str)


def test_profile_never_needs_post_triage_columns_as_features():
    # The profile reads outcome columns to describe outcomes; the cohort builder must still refuse them.
    from src.mcmed_cohort import build
    kept, audit = build(fake_visits(500))
    assert 'ED_dispo' not in kept.columns and 'Hours_to_next_visit' not in kept.columns
    assert audit['raw_visits'] == 500


def test_shifted_mcmed_dates_beyond_2262_are_rebased_exactly():
    import datetime as dt
    from src.mcmed_cohort import rebase_years
    raw = ['2283-03-02T07:36:59Z', '2296-02-29T23:00:00Z', '2152-01-01T00:00:00Z', None, '2340-06-01']
    t = rebase_years(pd.Series(raw))
    assert t[0] == pd.Timestamp('1883-03-02 07:36:59')
    assert t[1] == pd.Timestamp('1896-02-29 23:00:00')                 # leap day survives (2296 and 1896 are leap years)
    assert pd.isna(t[3]) and t[4] == pd.Timestamp('1940-06-01')
    for r, x in zip(raw, t):                                          # weekday unchanged (400-year cycle)
        if r:
            assert dt.date.fromisoformat(r[:10]).weekday() == x.dayofweek
    gap = rebase_years(pd.Series(['2300-01-01T00:00:00Z', '2300-03-01T00:00:00Z']))
    assert (gap[1] - gap[0]).days == 59                              # 2300 is not a leap year, and neither is 1900


def test_tabular_preprocessor_accepts_missing_text_categories():
    import pytest
    pytest.importorskip('torch')
    from src.mimic_multimodal import tabular_preprocessor
    d = pd.DataFrame({'age': [40, 50, 60], 'gender': ['F', np.nan, 'M'], 'acuity': [3.0, np.nan, 1.0]})
    x = tabular_preprocessor(['age'], ['gender', 'acuity']).fit_transform(d)
    assert x.shape == (3, 1 + 3 + 3)                                # F/M/missing and 1.0/3.0/missing
    assert np.isfinite(x).all()
