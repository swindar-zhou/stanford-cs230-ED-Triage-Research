"""Conservative, pre-specified four-way disposition labels for NHAMCS 2020-22."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['community_discharge', 'critical_care', 'other_inpatient', 'hospital_transfer']
FLAGS = ['NODISP', 'NOFU', 'RETRNED', 'RETREFFU', 'LWBS', 'LBTC', 'LEFTAMA',
         'DOA', 'DIEDED', 'TRANNH', 'TRANPSYC', 'TRANOTH', 'ADMITHOS', 'OBSHOS', 'OBSDIS', 'OTHDISP']
VITALS = ['TEMPF', 'PULSE', 'RESPR', 'BPSYS', 'BPDIAS', 'POPCT']
NUMERIC = ['AGE'] + VITALS
CATEGORICAL = ['SEX', 'IMMEDR', 'RFV1']
FEATURES = NUMERIC + CATEGORICAL

def label_row(row):
    """Return (class index, exclusion reason); ambiguous records never become negatives."""
    if not np.isfinite(row['AGE']) or row['AGE'] < 18:
        return -1, 'under18_or_unknown_age'
    if any(row[k] not in (0, 1) for k in FLAGS):
        return -1, 'invalid_disposition_flag'
    if any(row[k] == 1 for k in ['NODISP', 'LWBS', 'LBTC', 'LEFTAMA', 'DOA', 'DIEDED', 'TRANNH', 'OTHDISP']):
        return -1, 'excluded_disposition'
    transfer = row['TRANPSYC'] == 1 or row['TRANOTH'] == 1
    inpatient = row['ADMITHOS'] == 1 or row['OBSHOS'] == 1
    # A follow-up flag alone can coexist with an admission and is not sufficient
    # to override an explicit destination. OBSDIS is an explicit competing destination.
    if (transfer and inpatient) or (row['OBSDIS'] == 1 and (transfer or inpatient)):
        return -1, 'conflicting_destinations'
    if transfer:
        return 3, ''
    if inpatient:
        if row['ADMIT'] == 1:
            return 1, ''
        if row['ADMIT'] in (2, 3, 4, 5, 6):
            return 2, ''
        return -1, 'unknown_admission_unit'
    if row['ADMIT'] in (1, 2, 3, 4, 5, 6):
        return -1, 'admission_unit_without_admission'
    if any(row[k] == 1 for k in ['NOFU', 'RETRNED', 'RETREFFU', 'OBSDIS']):
        return 0, ''
    return -1, 'no_positive_destination'

def clean_features(df):
    x = df[FEATURES].apply(pd.to_numeric, errors='coerce').copy()
    x = x.mask(x < 0)
    # Distributed Stata files may store either Fahrenheit or implied tenths.
    t = x['TEMPF'].dropna()
    if len(t) and t.median() > 200:
        x['TEMPF'] /= 10
    bounds = {'AGE': (18, 120), 'TEMPF': (70, 115), 'PULSE': (1, 300),
              'RESPR': (1, 150), 'BPSYS': (1, 350), 'BPDIAS': (1, 250), 'POPCT': (1, 100)}
    for column, (low, high) in bounds.items():
        x[column] = x[column].where(x[column].between(low, high))
    x['SEX'] = x['SEX'].where(x['SEX'].isin([1, 2]))
    # NHAMCS urgency is not asserted to be a uniformly measured ESI score.
    x['IMMEDR'] = x['IMMEDR'].where(x['IMMEDR'].isin([1, 2, 3, 4, 5]))
    # Main presenting-reason code only: a retrospective proxy, not free text.
    x['RFV1'] = x['RFV1'].where(x['RFV1'].between(10050, 89990))
    return x

def load_year(year):
    paths = list((ROOT / 'data' / 'raw' / str(year)).glob('*.dta'))
    if len(paths) != 1:
        raise FileNotFoundError(f'Run python -m src.download_data first: {year}')
    df = pd.read_stata(paths[0], convert_categoricals=False)
    df.columns = df.columns.str.upper()
    required = set(FLAGS + FEATURES + ['ADMIT', 'HOSPCODE', 'PATCODE'])
    if required - set(df):
        raise ValueError(f'{year} missing columns: {required - set(df)}')
    labels = df.apply(label_row, axis=1)
    y = labels.map(lambda p: p[0])
    reasons = labels.map(lambda p: p[1])
    keep = y >= 0
    x = clean_features(df.loc[keep]).reset_index(drop=True)
    x['label'] = y[keep].to_numpy(dtype=int)
    x['year'] = year
    x['hospital'] = df.loc[keep, 'HOSPCODE'].to_numpy()
    x['record_id'] = (str(year) + ':' + df.loc[keep, 'HOSPCODE'].astype(str)
                      + ':' + df.loc[keep, 'PATCODE'].astype(str)).to_numpy()
    if x['record_id'].duplicated().any():
        raise ValueError('Duplicate visit identifiers')
    # Public identifiers do not establish longitudinal patient identity across years.
    audit = {'year': year, 'raw_n': len(df), 'included_n': int(keep.sum()),
             'excluded': {k: int(v) for k, v in reasons[~keep].value_counts().items()},
             'classes': {name: int((x.label == i).sum()) for i, name in enumerate(CLASSES)},
             'missing_fraction': x[FEATURES].isna().mean().to_dict(),
             'hospital_codes': int(x.hospital.nunique()),
             'raw_admit_counts': {str(k): int(v) for k, v in df.ADMIT.value_counts(dropna=False).items()}}
    return x, audit

def main():
    out = ROOT / 'data' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    audits = []
    for year in (2020, 2021, 2022):
        data, audit = load_year(year)
        data.to_csv(out / f'{year}.csv', index=False)
        audits.append(audit)
        print(json.dumps({k: audit[k] for k in ['year', 'raw_n', 'included_n', 'classes']}), flush=True)
    (ROOT / 'results' / 'cohort_audit.json').write_text(json.dumps(audits, indent=2))

if __name__ == '__main__':
    main()
