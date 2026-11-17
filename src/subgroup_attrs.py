"""Race/ethnicity and payer per ED stay, for subgroup analysis only (never a model input).

Writes data/mimic_processed/subgroup_attrs_{mcmed,full}.csv (stay_id, race_ethnicity, payer) on the
server; these files stay there with the rest of the visit-level data. Mapping: configs/locked_test_amendment_1.json.

  python -m src.subgroup_attrs --mcmed ~/data/mc-med/1.0.1/data/visits.csv --edstays ~/data/mimic/mimic-iv-ed/2.2/ed/edstays.csv.gz
"""
import argparse
import pandas as pd
from .mimic_cohort import ROOT

UNKNOWN = 'Unknown or declined'


def mcmed_race_ethnicity(race, ethnicity):
    if ethnicity == 'Hispanic/Latino':
        return 'Hispanic/Latino'
    return {'White': 'White', 'Black or African American': 'Black', 'Asian': 'Asian', 'Other': 'Other',
            'Native Hawaiian or Other Pacific Islander': 'Other', 'American Indian or Alaska Native': 'Other'}.get(race, UNKNOWN)


def mimic_race_ethnicity(race):
    r = str(race).upper()
    if r.startswith('HISPANIC') or r == 'SOUTH AMERICAN':
        return 'Hispanic/Latino'
    if r.startswith('WHITE') or r == 'PORTUGUESE':
        return 'White'
    if r.startswith('BLACK'):
        return 'Black'
    if r.startswith('ASIAN'):
        return 'Asian'
    if r in ('OTHER', 'AMERICAN INDIAN/ALASKA NATIVE', 'NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER', 'MULTIPLE RACE/ETHNICITY'):
        return 'Other'
    return UNKNOWN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mcmed', required=True, help='MC-MED visits.csv')
    ap.add_argument('--edstays', required=True, help='MIMIC-IV-ED edstays.csv(.gz)')
    a = ap.parse_args()
    out = ROOT / 'data' / 'mimic_processed'
    v = pd.read_csv(a.mcmed, usecols=['CSN', 'Race', 'Ethnicity', 'Payor_class'])
    pd.DataFrame({'stay_id': v.CSN,
                  'race_ethnicity': [mcmed_race_ethnicity(r, e) for r, e in zip(v.Race, v.Ethnicity)],
                  'payer': v.Payor_class.where(v.Payor_class.isin(['Medicare', 'Medicaid']), 'Other or not recorded')}
                 ).to_csv(out / 'subgroup_attrs_mcmed.csv', index=False)
    e = pd.read_csv(a.edstays, usecols=['stay_id', 'race'])
    pd.DataFrame({'stay_id': e.stay_id, 'race_ethnicity': e.race.map(mimic_race_ethnicity), 'payer': None}
                 ).to_csv(out / 'subgroup_attrs_full.csv', index=False)
    print('wrote subgroup attribute files')


if __name__ == '__main__':
    main()
