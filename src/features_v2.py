"""Extended triage-time features for 2020 (train) and 2021 (validation) only; never reads 2022.

Adds groups on top of the frozen baseline features, keyed by the same record_id and labels:
  arrival  - how and when the patient arrived, prior ED use, injury flag, pain
  reasons  - multi-hot broad (3-digit) reason-for-visit codes from slots 1-3
  history  - chronic conditions recorded for the visit
  hospital - ED/hospital characteristics from the NHAMCS facility survey
Excluded by design: diagnoses, tests, treatments, wait/visit length, disposition, payer, race,
survey weights and hospital IDs.
"""
import json
import numpy as np
import pandas as pd
from .build_cohort import ROOT, label_row, FLAGS, FEATURES

YEARS = (2020, 2021)
OUT = ROOT / 'data' / 'processed_v2'

ARRIVAL_CAT = ['ARREMS', 'AMBTRANSFER', 'RESIDNCE', 'SEEN72', 'EPISODE', 'INJURY', 'ARRHOUR', 'VDAYR']
ARRIVAL_NUM = ['PAINSCALE']
REASON_SLOTS = ['RFV13D', 'RFV23D', 'RFV33D']
RFV_FULL = ['RFV2', 'RFV3', 'RFV4', 'RFV5']  # 5-digit codes for embedding models (RFV1 is in base)
HISTORY = ['ETOHAB', 'ALZHD', 'ASTHMA', 'CANCER', 'CEBVD', 'CKD', 'COPD', 'CHF', 'CAD', 'DEPRN',
           'DIABTYP1', 'DIABTYP2', 'DIABTYP0', 'ESRD', 'HPE', 'EDHIV', 'HYPLIPID', 'HTN', 'OBESITY',
           'OSA', 'OSTPRSIS', 'SUBSTAB', 'NOCHRON']
HISTORY_NUM = ['TOTCHRON']
HOSPITAL_CAT = ['REGION', 'MSA', 'EMEDRES', 'HLIST', 'OBSCLIN', 'BOARD', 'BOARDHOS', 'AMBDIV',
                'BEDCZAR', 'FASTTRAK', 'EDPTOR', 'ADVTRIAG', 'PHYSPRACTRIA']
FORBIDDEN_PREFIXES = ('DIAG', 'PRDIAG', 'HDDIAG', 'DRUGID', 'CAUSE')
FORBIDDEN = {'WAITTIME', 'LOV', 'LOS', 'ADMIT', 'ADISP', 'HDSTAT', 'OBSSTAY', 'BOARDED', 'PATWT', 'EDWT',
             'CSTRATM', 'CPSUM', 'HOSPCODE', 'PATCODE', 'PAYTYPER', 'RACER', 'RACEUN', 'RACERETH',
             'ETHUN', 'ETHIM', 'DIAGSCRN', 'TOTDIAG', 'PROC', 'MED', *FLAGS}


def arrival_hour_block(arrtime):
    """Military time string -> 6-hour block (0: 00-05, 1: 06-11, 2: 12-17, 3: 18-23); missing -> -1."""
    t = pd.to_numeric(arrtime, errors='coerce')
    hour = (t // 100).where((t >= 0) & (t <= 2359))
    return (hour // 6).fillna(-1).astype(int)


def extract(df):
    x = pd.DataFrame(index=df.index)
    for c in ARRIVAL_CAT[:-2] + ['VDAYR'] + HOSPITAL_CAT:
        x[c] = pd.to_numeric(df[c], errors='coerce').fillna(-9).astype(int)  # negative codes kept as categories
    x['ARRHOUR'] = arrival_hour_block(df['ARRTIME'])
    pain = pd.to_numeric(df['PAINSCALE'], errors='coerce')
    x['PAINSCALE'] = pain.where(pain.between(0, 10))
    for c in HISTORY:
        v = pd.to_numeric(df[c], errors='coerce')
        x[c] = v.where(v.isin([0, 1]))
    tot = pd.to_numeric(df['TOTCHRON'], errors='coerce')
    x['TOTCHRON'] = tot.where(tot >= 0)
    for c in REASON_SLOTS:
        v = pd.to_numeric(df[c], errors='coerce')
        x[c] = v.where(v > 0).fillna(0).astype(int)
    for c in RFV_FULL:
        v = pd.to_numeric(df[c], errors='coerce')
        x[c] = v.where(v.between(10050, 89990)).fillna(0).astype(int)
    return x


def load_year(year):
    path = next((ROOT / 'data' / 'raw' / str(year)).glob('*.dta'))
    df = pd.read_stata(path, convert_categoricals=False)
    df.columns = df.columns.str.upper()
    labels = df.apply(label_row, axis=1).map(lambda p: p[0])
    keep = labels >= 0
    record_id = (str(year) + ':' + df['HOSPCODE'].astype(str) + ':' + df['PATCODE'].astype(str))
    extra = extract(df.loc[keep]).reset_index(drop=True)
    extra.insert(0, 'record_id', record_id[keep].to_numpy())
    base = pd.read_csv(ROOT / 'data' / 'processed' / f'{year}.csv')
    merged = base.merge(extra, on='record_id', how='left', validate='one_to_one')
    assert len(merged) == len(base) and merged['REGION'].notna().all()
    assert (merged.label.to_numpy() == labels[keep].to_numpy()).all()
    return merged


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for year in YEARS:
        data = load_year(year)
        data.to_csv(OUT / f'{year}.csv', index=False)
        summary[year] = {'n': len(data), 'missing_pain': float(data.PAINSCALE.isna().mean()),
                         'missing_history': float(data[HISTORY].isna().any(axis=1).mean()),
                         'arrival_ambulance': float((data.ARREMS == 1).mean())}
        print(year, json.dumps(summary[year]), flush=True)


if __name__ == '__main__':
    main()
