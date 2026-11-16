"""MC-MED (Stanford Health Care ED, PhysioNet) cohort in the same format as src/mimic_cohort.py.

    python -m src.mcmed_cohort --root PATH/mc-med/1.0.1 --name mcmed
    python -m src.mimic_multimodal --data mcmed                          # train and validate on Stanford
    python -m src.mimic_multimodal --data full --external mcmed          # MIMIC-trained, scored on Stanford

MC-MED: 118,385 adult visits to monitored ED beds, Sep 2020 - Sep 2022 (Kansal et al., Sci Data 2025).
Credentialed PhysioNet access (same credential and CITI course as MIMIC), no IRB.

Label alignment (visits.ED_dispo has four values; there is no transfer disposition):
  Discharge   -> community_discharge
  ICU         -> critical_care
  Inpatient   -> other_inpatient
  Observation -> --observation inpatient (default) | discharge | exclude
     Observation status is a hospital bed decision made in the ED; NHAMCS counts observation that ends in
     admission as inpatient and observation that ends in discharge as discharge, but MC-MED does not
     record which. Report the three choices as a sensitivity analysis.
  hospital_transfer is absent, so transfer metrics are undefined on MC-MED.

Differences from MIMIC-IV-ED that matter for cross-site use:
  * Triage_Temp is in Celsius (converted to Fahrenheit here, as in MIMIC).
  * No triage pain score: pain is missing for every visit and pain_status is 'missing'. A model trained on
    MIMIC, where missing pain marks sicker patients, must not see pain in external validation
    (src.mimic_multimodal --external drops it).
  * Age is perturbed by up to +-2 years and clipped to 18-90.
  * Prior utilisation is counted from MC-MED ED visits only (2 years of data, ED-origin admissions only);
    Charlson comes from pmh.csv (problem-list diagnoses noted on an earlier day), not from discharge
    diagnoses. Both differ in definition from MIMIC and are dropped in external validation.
  * Splits: the dataset's own split_random_* (patient-level) and split_chrono_* files are used when present.

Leakage guard: ED_dispo, ED_LOS, Hosp_LOS, DC_dispo, Admit_service, Dx_*, Roomed/Dispo/Admit/Departure
times, Hours_to_next_visit and Dispo_class_next_visit are post-triage and never become features.
Race, Ethnicity and Payor_class are excluded, as in the NHAMCS and MIMIC pipelines.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import comorbidity
from .mimic_cohort import (ROOT, CLASSES, VITALS, HISTORY_WINDOWS, NUMERIC, CATEGORICAL, TEXT, KEYWORDS,
                           FORBIDDEN, prior_counts, subject_split)

DISPO = {'Discharge': 0, 'ICU': 1, 'Inpatient': 2}
OBSERVATION = {'inpatient': 2, 'discharge': 0, 'exclude': -1}
MCMED_FORBIDDEN = {'ED_dispo', 'ED_LOS', 'Hosp_LOS', 'DC_dispo', 'Admit_service', 'Dx_ICD9', 'Dx_ICD10', 'Dx_name',
                   'Roomed_time', 'Dispo_time', 'Admit_time', 'Departure_time', 'Hours_to_next_visit',
                   'Dispo_class_next_visit', 'Race', 'Ethnicity', 'Payor_class'}
VITAL_COLUMNS = {'temperature': 'Triage_Temp', 'heartrate': 'Triage_HR', 'resprate': 'Triage_RR',
                 'o2sat': 'Triage_SpO2', 'sbp': 'Triage_SBP', 'dbp': 'Triage_DBP'}


def rebase_years(times):
    """MC-MED shifts each patient's dates into 2150-2350, past pandas' nanosecond limit (2262-04-11).
    Move every timestamp back exactly 400 years: the Gregorian calendar repeats every 400 years, so weekday,
    leap days, time of day, season and all within-patient intervals are unchanged. Only the year label moves."""
    s = times.astype('string').str.strip()
    year = s.str.extract(r'^(\d{4})', expand=False).astype('Float64')
    shifted = (year - 400).astype('Int64').astype('string').str.zfill(4) + s.str.slice(4)
    return pd.to_datetime(shifted.where(year.notna()), utc=True, format='ISO8601').dt.tz_localize(None)


def read(root, table):
    for suffix in ('.csv.gz', '.csv'):
        path = Path(root) / f'{table}{suffix}'
        if path.exists():
            return pd.read_csv(path, low_memory=False)
    return None


def arrival_mode(raw):
    """Map Means_of_arrival to the MIMIC arrival_transport categories."""
    s = raw.fillna('').astype(str).str.lower()
    return pd.Series(np.select([s == '', s.str.contains('heli|air|flight'), s.str.contains('ambul|ems|medic|als|bls'),
                                s.str.contains('self|walk|car|private|wheel|family|friend|taxi|ride')],
                               ['UNKNOWN', 'HELICOPTER', 'AMBULANCE', 'WALK IN'], 'OTHER'), index=raw.index)


def celsius_to_f(t):
    t = pd.to_numeric(t, errors='coerce')
    return t * 9 / 5 + 32 if t.median() < 50 else t                 # tolerate a Fahrenheit release


def label_visits(dispo, observation='inpatient'):
    lab = dispo.map({**DISPO, 'Observation': OBSERVATION[observation]})
    why = np.where(lab.isna(), 'unknown_disposition:' + dispo.astype(str),
                   np.where(lab == -1, 'observation_excluded', ''))
    return lab.fillna(-1).astype(int), pd.Series(why, index=dispo.index)


def pmh_comorbidity(subject, arrival, pmh):
    """Charlson flags from problem-list diagnoses noted on a day before the arrival day (5-year look-back)."""
    version = pmh.CodeType.astype(str).str.extract(r'(\d+)')[0].astype(float)
    p = pmh.assign(icd_version=version, icd_code=pmh.Code.astype(str)).dropna(subset=['icd_version'])
    p = p.reset_index(drop=True).assign(hadm_id=lambda f: f.index, subject_id=lambda f: f.MRN,
                                        # treat each entry as known from the end of its noted day
                                        dischtime=lambda f: rebase_years(f.Noted_date).dt.normalize() + pd.Timedelta(days=1))
    out = comorbidity.prior_comorbidity(subject, arrival, p[['subject_id', 'hadm_id', 'dischtime']],
                                        p[['hadm_id', 'icd_code', 'icd_version']])
    return out.drop(columns='n_hosp_5y_discharged')


def read_splits(root, kind):
    """Map CSN -> train/validation/test from MC-MED's split_{kind}_*.csv files, if present."""
    out = {}
    for name, split in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
        f = read(root, f'split_{kind}_{name}')
        if f is None:
            return None
        col = next((c for c in f.columns if c.lower() == 'csn'), f.columns[0])
        out.update({int(c): split for c in f[col].dropna()})
    return out


def build(visits, pmh=None, random_split=None, chrono_split=None, observation='inpatient'):
    v = visits.copy()
    arrival = rebase_years(v.Arrival_time)                     # see rebase_years: years shifted by -400
    x = pd.DataFrame({'stay_id': v.CSN, 'subject_id': v.MRN, 'intime': arrival.astype(str)})
    x['age'] = pd.to_numeric(v.Age, errors='coerce')
    for c, src in VITAL_COLUMNS.items():
        val = celsius_to_f(v[src]) if c == 'temperature' else pd.to_numeric(v[src], errors='coerce')
        lo, hi = VITALS[c]
        x[c] = val.where(val.between(lo, hi))
    x['pain'] = np.nan
    x['pain_status'] = 'missing'
    x['gender'] = v.Gender.where(v.Gender.isin(['F', 'M']))
    x['arrival_transport'] = arrival_mode(v.Means_of_arrival)
    x['acuity'] = pd.to_numeric(v.Triage_acuity.astype(str).str[0], errors='coerce').where(lambda a: a.isin([1, 2, 3, 4, 5]))
    x['arrival_hour_block'] = arrival.dt.hour // 6
    x[TEXT] = v.CC.fillna('').astype(str).str.strip().str.lower()
    for name, pattern in KEYWORDS.items():
        x[name] = x[TEXT].str.contains(pattern, regex=True).astype(int)
    # Prior utilisation from earlier MC-MED ED visits (arrival strictly before this one).
    admitted = v.ED_dispo.isin(['Inpatient', 'ICU', 'Observation'])
    for kind, mask in {'ed': slice(None), 'hosp': admitted, 'icu': v.ED_dispo == 'ICU'}.items():
        for d, cnt in prior_counts(v.MRN.to_numpy(), arrival, v.MRN[mask], arrival[mask]).items():
            x[f'n_{kind}_{d}d'] = cnt
    x['n_hosp_5y_discharged'] = prior_counts(v.MRN.to_numpy(), arrival, v.MRN[admitted], arrival[admitted],
                                             windows=(5 * 365,))[5 * 365]
    if pmh is not None:
        cci = pmh_comorbidity(v.MRN.to_numpy(), arrival, pmh)
    else:
        cci = pd.DataFrame(0, index=range(len(v)), columns=[c for c in comorbidity.FEATURES if c != 'n_hosp_5y_discharged'])
    x = pd.concat([x, cci.set_index(x.index)], axis=1)
    x['label'], x['exclusion'] = label_visits(v.ED_dispo, observation)
    x['ed_dispo'] = v.ED_dispo.to_numpy()                        # kept for the audit only, never a feature
    x['split'] = x.stay_id.map(random_split) if random_split else x.subject_id.map(subject_split)
    x['temporal_split'] = x.stay_id.map(chrono_split) if chrono_split else 'unavailable'
    x['temporal_split'] = x.temporal_split.fillna('excluded_by_mcmed_chrono_split')
    x['split'] = x.split.fillna('unassigned')
    features = set(NUMERIC + CATEGORICAL + [TEXT])
    assert not (FORBIDDEN | MCMED_FORBIDDEN) & features, 'post-triage or excluded column leaked into features'
    assert set(NUMERIC + CATEGORICAL) <= set(x.columns)
    kept = x[x.label >= 0].reset_index(drop=True)
    by_class = kept.label.map(dict(enumerate(CLASSES)))
    audit = {'raw_visits': len(x), 'included': len(kept), 'patients': int(kept.subject_id.nunique()),
             'observation_mapping': observation,
             'ed_dispo': x.ed_dispo.value_counts().to_dict(),
             'excluded': x.loc[x.label < 0, 'exclusion'].value_counts().to_dict(),
             'classes': {n: int((kept.label == i).sum()) for i, n in enumerate(CLASSES)},
             'classes_by_split': {s: {n: int(((kept.split == s) & (kept.label == i)).sum()) for i, n in enumerate(CLASSES)}
                                  for s in ('train', 'validation', 'test')},
             'classes_by_temporal_split': {s: {n: int(((kept.temporal_split == s) & (kept.label == i)).sum())
                                               for i, n in enumerate(CLASSES)} for s in ('train', 'validation', 'test')},
             'arrival_mapping': visits.assign(m=arrival_mode(visits.Means_of_arrival))
                 .groupby(['Means_of_arrival', 'm'], dropna=False).size().sort_values(ascending=False).head(30)
                 .pipe(lambda c: {f'{a} -> {b}': int(n) for (a, b), n in c.items()}),
             'temperature_median_raw': float(pd.to_numeric(v.Triage_Temp, errors='coerce').median()),
             'informative_missingness': {
                 'any_vital_missing': kept[list(VITAL_COLUMNS)].isna().any(axis=1).groupby(by_class).mean().round(3).to_dict(),
                 'acuity_missing': kept.acuity.isna().groupby(by_class).mean().round(3).to_dict()},
             'missing_fraction': kept[NUMERIC + CATEGORICAL].isna().mean().round(3).to_dict(),
             'keyword_coverage': float((kept[list(KEYWORDS)].sum(axis=1) > 0).mean()),
             'empty_chief_complaint': float((kept[TEXT] == '').mean()),
             'unique_chief_complaints': int(kept[TEXT].nunique()),
             'top_chief_complaints': kept[TEXT].value_counts().head(25).to_dict(),
             'comorbidity': {'mean_cci_by_class': kept.cci_score.groupby(by_class).mean().round(2).to_dict(),
                             'any_pmh_flag': float((kept[[f'cci_{c}' for c in comorbidity.CATEGORIES]].sum(axis=1) > 0).mean())}}
    return kept.drop(columns='ed_dispo'), audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, type=Path, help='MC-MED directory with visits.csv, pmh.csv, split_*.csv')
    ap.add_argument('--name', default='mcmed')
    ap.add_argument('--observation', default='inpatient', choices=list(OBSERVATION))
    a = ap.parse_args()
    visits = read(a.root, 'visits')
    if visits is None:
        raise FileNotFoundError(f'visits.csv not found in {a.root}')
    kept, audit = build(visits, read(a.root, 'pmh'), read_splits(a.root, 'random'), read_splits(a.root, 'chrono'),
                        a.observation)
    out = ROOT / 'data' / 'mimic_processed'; out.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out / f'{a.name}.csv', index=False)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / f'mcmed_cohort_{a.name}.json').write_text(json.dumps(audit, indent=2, default=str))
    print(json.dumps({k: audit[k] for k in ('raw_visits', 'included', 'ed_dispo', 'classes', 'excluded',
                                            'informative_missingness', 'keyword_coverage')}, indent=2, default=str))


if __name__ == '__main__':
    main()
