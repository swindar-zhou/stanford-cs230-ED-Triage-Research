"""Charlson comorbidity flags and index from ICD-9-CM / ICD-10 codes (Quan et al., Med Care 2005).

Implemented from the published coding algorithms (Quan 2005, Table 1: "enhanced ICD-9-CM" and ICD-10),
not from any third-party code. MIMIC stores codes without dots ('4280', 'I509'); every rule below is a
dot-free prefix. Weights are the original Charlson weights as used by Quan 2005, with the usual
hierarchy (complicated diabetes, severe liver disease and metastatic tumour replace their milder form).

Only diagnoses of admissions *discharged before* the ED arrival are used, within a 5-year look-back
(the same rule as the Xie et al. 2022 benchmark). Discharge diagnoses of the current visit are never used.
"""
import numpy as np
import pandas as pd


def _rng(lo, hi):
    """Prefixes lo..hi that share a letter/number stem, e.g. _rng('C00', 'C26'), _rng('4254', '4259')."""
    head = len(lo) - len(lo.lstrip('VEABCDEFGHIJKLMNOPQRSTUWXYZ'))
    stem, a, b = lo[:head], int(lo[head:]), int(hi[head:])
    width = len(lo) - head
    return [f'{stem}{i:0{width}d}' for i in range(a, b + 1)]


ICD10 = {
    'mi': ['I21', 'I22', 'I252'],
    'chf': ['I099', 'I110', 'I130', 'I132', 'I255', 'I420', *_rng('I425', 'I429'), 'I43', 'I50', 'P290'],
    'pvd': ['I70', 'I71', 'I731', 'I738', 'I739', 'I771', 'I790', 'I792', 'K551', 'K558', 'K559', 'Z958', 'Z959'],
    'cerebrovascular': ['G45', 'G46', 'H340', *_rng('I60', 'I69')],
    'dementia': [*_rng('F00', 'F03'), 'F051', 'G30', 'G311'],
    'chronic_pulmonary': ['I278', 'I279', *_rng('J40', 'J47'), *_rng('J60', 'J67'), 'J684', 'J701', 'J703'],
    'rheumatic': ['M05', 'M06', 'M315', *_rng('M32', 'M34'), 'M351', 'M353', 'M360'],
    'peptic_ulcer': _rng('K25', 'K28'),
    'mild_liver': ['B18', *_rng('K700', 'K703'), 'K709', *_rng('K713', 'K715'), 'K717', 'K73', 'K74', 'K760',
                   *_rng('K762', 'K764'), 'K768', 'K769', 'Z944'],
    'diabetes': [f'{e}{d}' for e in ('E10', 'E11', 'E12', 'E13', 'E14') for d in '01689'],
    'diabetes_complicated': [f'{e}{d}' for e in ('E10', 'E11', 'E12', 'E13', 'E14') for d in '23457'],
    'hemiplegia': ['G041', 'G114', 'G801', 'G802', 'G81', 'G82', *_rng('G830', 'G834'), 'G839'],
    'renal': ['I120', 'I131', *_rng('N032', 'N037'), *_rng('N052', 'N057'), 'N18', 'N19', 'N250',
              *_rng('Z490', 'Z492'), 'Z940', 'Z992'],
    'malignancy': [*_rng('C00', 'C26'), *_rng('C30', 'C34'), *_rng('C37', 'C41'), 'C43', *_rng('C45', 'C58'),
                   *_rng('C60', 'C76'), *_rng('C81', 'C85'), 'C88', *_rng('C90', 'C97')],
    'severe_liver': ['I850', 'I859', 'I864', 'I982', 'K704', 'K711', 'K721', 'K729', 'K765', 'K766', 'K767'],
    'metastatic': _rng('C77', 'C80'),
    'hiv': ['B20', 'B21', 'B22', 'B24'],
}
ICD9 = {
    'mi': ['410', '412'],
    'chf': ['39891', '40201', '40211', '40291', '40401', '40403', '40411', '40413', '40491', '40493',
            *_rng('4254', '4259'), '428'],
    'pvd': ['0930', '4373', '440', '441', *_rng('4431', '4439'), '4471', '5571', '5579', 'V434'],
    'cerebrovascular': ['36234', *_rng('430', '438')],
    'dementia': ['290', '2941', '3312'],
    'chronic_pulmonary': ['4168', '4169', *_rng('490', '505'), '5064', '5081', '5088'],
    'rheumatic': ['4465', *_rng('7100', '7104'), *_rng('7140', '7142'), '7148', '725'],
    'peptic_ulcer': _rng('531', '534'),
    'mild_liver': ['07022', '07023', '07032', '07033', '07044', '07054', '0706', '0709', '570', '571',
                   '5733', '5734', '5738', '5739', 'V427'],
    'diabetes': [*_rng('2500', '2503'), '2508', '2509'],
    'diabetes_complicated': _rng('2504', '2507'),
    'hemiplegia': ['3341', '342', '343', *_rng('3440', '3446'), '3449'],
    'renal': ['40301', '40311', '40391', '40402', '40403', '40412', '40413', '40492', '40493', '582',
              *_rng('5830', '5837'), '585', '586', '5880', 'V420', 'V451', 'V56'],
    'malignancy': [*_rng('140', '172'), *_rng('174', '194'), *_rng('1950', '1958'), *_rng('200', '208'), '2386'],
    'severe_liver': [*_rng('4560', '4562'), *_rng('5722', '5728')],
    'metastatic': _rng('196', '199'),
    'hiv': _rng('042', '044'),
}
WEIGHTS = {'mi': 1, 'chf': 1, 'pvd': 1, 'cerebrovascular': 1, 'dementia': 1, 'chronic_pulmonary': 1, 'rheumatic': 1,
           'peptic_ulcer': 1, 'mild_liver': 1, 'diabetes': 1, 'diabetes_complicated': 2, 'hemiplegia': 2, 'renal': 2,
           'malignancy': 2, 'severe_liver': 3, 'metastatic': 6, 'hiv': 6}
CATEGORIES = list(WEIGHTS)
FEATURES = [f'cci_{c}' for c in CATEGORIES] + ['cci_score', 'n_hosp_5y_discharged']
HIERARCHY = {'diabetes_complicated': 'diabetes', 'severe_liver': 'mild_liver', 'metastatic': 'malignancy'}


def flag_codes(codes, versions):
    """Boolean frame (rows = codes) of Charlson categories."""
    codes = pd.Series(codes, dtype=str).str.replace('.', '', regex=False).str.strip().str.upper()
    versions = pd.Series(versions).astype(int).to_numpy()
    out = {}
    for c in CATEGORIES:
        hit9 = codes.str.startswith(tuple(ICD9[c])).to_numpy() & (versions == 9)
        hit10 = codes.str.startswith(tuple(ICD10[c])).to_numpy() & (versions == 10)
        out[c] = hit9 | hit10
    return pd.DataFrame(out, index=codes.index)


def admission_flags(diagnoses):
    """One row per hadm_id with the Charlson categories coded on that admission."""
    f = flag_codes(diagnoses.icd_code, diagnoses.icd_version)
    return f.groupby(diagnoses.hadm_id.to_numpy()).any()


def score(flags):
    f = flags.astype(bool).copy()
    for severe, mild in HIERARCHY.items():
        f[mild] &= ~f[severe]
    return sum(f[c].astype(int) * w for c, w in WEIGHTS.items())


def prior_comorbidity(subject, arrival, admissions, diagnoses, lookback_days=5 * 365):
    """Charlson flags from admissions discharged in [arrival - lookback, arrival). Returns FEATURES columns."""
    per_adm = admission_flags(diagnoses)
    adm = admissions[['subject_id', 'hadm_id', 'dischtime']].assign(dischtime=lambda a: pd.to_datetime(a.dischtime))
    adm = adm.dropna().join(per_adm, on='hadm_id').fillna({c: False for c in CATEGORIES})
    adm = adm.sort_values(['subject_id', 'dischtime'])
    groups = {}
    for s, g in adm.groupby('subject_id'):
        cum = np.vstack([np.zeros(len(CATEGORIES), int), g[CATEGORIES].to_numpy(int).cumsum(0)])
        groups[s] = (g.dischtime.to_numpy(), cum)
    arrival = pd.to_datetime(pd.Series(arrival)).to_numpy()
    flags = np.zeros((len(arrival), len(CATEGORIES)), bool)
    n_adm = np.zeros(len(arrival), int)
    window = np.timedelta64(lookback_days, 'D')
    for i, (s, t) in enumerate(zip(subject, arrival)):
        g = groups.get(s)
        if g is None:
            continue
        times, cum = g
        hi = np.searchsorted(times, t, side='left')           # discharged strictly before arrival
        lo = np.searchsorted(times, t - window, side='left')
        flags[i] = (cum[hi] - cum[lo]) > 0
        n_adm[i] = hi - lo
    out = pd.DataFrame(flags, columns=CATEGORIES)
    result = out.add_prefix('cci_').astype(int)
    result['cci_score'] = score(out).to_numpy()
    result['n_hosp_5y_discharged'] = n_adm
    return result
