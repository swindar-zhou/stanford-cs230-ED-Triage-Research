"""MIMIC-IV-ED cohort with the same four destination classes as the NHAMCS study.

Works unchanged on the open demo (100 patients) and the credentialed release: only the paths differ.

    python -m src.mimic_cohort                              # demo under data/mimic_demo
    python -m src.mimic_cohort --ed DIR/mimic-iv-ed/2.2/ed --hosp DIR/mimic-iv/3.1 --name full

Label alignment with NHAMCS (src/build_cohort.py):
  HOME                                  -> community_discharge
  ADMITTED, first inpatient unit is ICU -> critical_care      (NHAMCS ADMIT == 1: critical care unit)
  ADMITTED, any other first unit        -> other_inpatient    (NHAMCS ADMIT 2-6: stepdown, OR, psych, ward)
  TRANSFER                              -> hospital_transfer  (NHAMCS TRANPSYC / TRANOTH)
  LEFT WITHOUT BEING SEEN, ELOPED, LEFT AGAINST MEDICAL ADVICE, EXPIRED, OTHER -> excluded
      (NHAMCS LWBS, LBTC, LEFTAMA, DIEDED, OTHDISP are excluded the same way)
The first inpatient unit is the earliest hosp.transfers row of the admission that is not an ED,
ED-observation or discharge-lounge row.

Destination comes from edstays.disposition, not from hadm_id. A stay can carry an hadm_id without
an inpatient admission: ED-observation encounters (admission_type 'EU OBSERVATION') discharged home
get one. The Xie et al. (2022) benchmark defines hospitalization as hadm_id present, which counts
those as hospitalised; its outcomes are exported as bench_* columns for comparison only.

Leakage guard: features come only from what exists at triage - edstays arrival fields, the triage
table, age, counts of ED visits / admissions / ICU stays that *started before* this ED arrival, and
Charlson comorbidities coded on admissions *discharged before* it (src/comorbidity.py).

Splits: `split` is patient-level (primary); `temporal_split` is by approximate real calendar year
(train <= 2016, validation 2017, test >= 2018 by default) for temporal validation.
Excluded by design: race (also excluded in NHAMCS), disposition, ED out-time / length of stay,
hadm_id, ed.diagnosis, ed.medrecon, ed.pyxis and ed.vitalsign (recorded after triage).
"""
import argparse, json, re, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from . import comorbidity

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'data' / 'mimic_demo'
CLASSES = ['community_discharge', 'critical_care', 'other_inpatient', 'hospital_transfer']
EXCLUDED = {'LEFT WITHOUT BEING SEEN', 'ELOPED', 'LEFT AGAINST MEDICAL ADVICE', 'EXPIRED', 'OTHER'}
ICU = re.compile(r'Intensive Care|\bICU\b|\(CCU\)|Coronary Care|\bSICU\b|\bMICU\b|\bCVICU\b', re.I)
NOT_INPATIENT = re.compile(r'Emergency Department|Discharge Lounge|Unknown', re.I)
VITALS = {'temperature': (90, 110), 'heartrate': (20, 250), 'resprate': (4, 60), 'o2sat': (50, 100),
          'sbp': (40, 300), 'dbp': (20, 200), 'pain': (0, 10)}
HISTORY_WINDOWS = (30, 90, 365)
HISTORY = [f'n_{kind}_{d}d' for kind in ('ed', 'hosp', 'icu') for d in HISTORY_WINDOWS]
COMORBIDITY = comorbidity.FEATURES
NUMERIC = ['age'] + list(VITALS) + HISTORY + COMORBIDITY
CATEGORICAL = ['gender', 'arrival_transport', 'acuity', 'arrival_hour_block', 'pain_status']
TEXT = 'chiefcomplaint'
# The ten keyword flags of the Xie et al. benchmark (regex on the chief complaint), kept as a baseline.
KEYWORDS = {'chiefcom_chest_pain': 'chest pain', 'chiefcom_abdominal_pain': 'abdominal pain|abd pain',
            'chiefcom_headache': 'headache|lightheaded', 'chiefcom_shortness_of_breath': 'breath',
            'chiefcom_back_pain': 'back pain', 'chiefcom_cough': 'cough', 'chiefcom_nausea_vomiting': 'nausea|vomit',
            'chiefcom_fever_chills': 'fever|chill', 'chiefcom_syncope': 'syncope', 'chiefcom_dizziness': 'dizz'}
FORBIDDEN = {'race', 'disposition', 'outtime', 'hadm_id', 'icd_code', 'icd_title', 'name', 'gsn', 'ndc',
             'charttime', 'rhythm'}


def read(directory, table):
    for suffix in ('.csv.gz', '.csv'):
        path = Path(directory) / f'{table}{suffix}'
        if path.exists():
            return pd.read_csv(path, low_memory=False)
    raise FileNotFoundError(f'{table} not found in {directory}')


def first_inpatient_unit(transfers):
    t = transfers.dropna(subset=['hadm_id', 'careunit'])
    t = t[(t.eventtype != 'ED') & ~t.careunit.str.contains(NOT_INPATIENT)]
    t = t.assign(intime=pd.to_datetime(t.intime)).sort_values(['hadm_id', 'intime'])
    return t.groupby('hadm_id').careunit.first()


def label_stays(stays, transfers, icustays):
    unit = first_inpatient_unit(transfers)
    icu_in = icustays.assign(intime=pd.to_datetime(icustays.intime)).groupby('hadm_id').intime.min()
    out = []
    for s in stays.itertuples():
        first = None
        t = icu_in.get(s.hadm_id) if pd.notna(s.hadm_id) else None
        hours_to_icu = (t - pd.to_datetime(s.outtime)) / pd.Timedelta(hours=1) if t is not None else np.inf
        if s.disposition == 'HOME':
            label, why = 0, ''
        elif s.disposition == 'TRANSFER':
            label, why = 3, ''
        elif s.disposition == 'ADMITTED':
            first = unit.get(s.hadm_id) if pd.notna(s.hadm_id) else None
            if first is None:
                label, why = -1, 'admitted_without_inpatient_unit'
            else:
                label, why = (1 if ICU.search(first) else 2), ''
        elif s.disposition in EXCLUDED:
            label, why = -1, f'excluded_disposition:{s.disposition}'
        else:
            label, why = -1, f'unknown_disposition:{s.disposition}'
        out.append((label, why, first, s.disposition == 'ADMITTED' and hours_to_icu <= 24, hours_to_icu <= 12))
    return pd.DataFrame(out, columns=['label', 'exclusion', 'first_unit', 'icu_within_24h', 'bench_icu_12h'],
                        index=stays.index)


def prior_counts(subject, time, event_subject, event_time, windows=HISTORY_WINDOWS):
    """For each (subject, time) count events of the same subject with event_time in [time - d, time)."""
    ev = pd.DataFrame({'s': event_subject, 't': pd.to_datetime(event_time)}).dropna().sort_values(['s', 't'])
    groups = {s: g.t.to_numpy() for s, g in ev.groupby('s')}
    time = pd.to_datetime(time).to_numpy()
    out = {d: np.zeros(len(time), dtype=int) for d in windows}
    for i, (s, t) in enumerate(zip(subject, time)):
        g = groups.get(s)
        if g is None:
            continue
        hi = np.searchsorted(g, t, side='left')                  # strictly before this arrival
        for d in windows:
            out[d][i] = hi - np.searchsorted(g, t - np.timedelta64(d, 'D'), side='left')
    return out


def pain_status(raw):
    """Non-numeric pain entries ('unable', 'UA', 'ett', 'Critical') mark patients who cannot self-report."""
    s = raw.astype(str).str.strip().str.lower()
    numeric = pd.to_numeric(s, errors='coerce')
    status = np.where(raw.isna() | (s == '') | (s == 'nan'), 'missing',
                      np.where(numeric.notna(), np.where(numeric.between(0, 10), 'numeric', 'out_of_range'), 'not_reportable'))
    return pd.Series(status, index=raw.index)


def subject_split(subject_id, fractions=(0.8, 0.1)):
    """Deterministic patient-level split: every stay of a patient lands in the same split."""
    u = (zlib.crc32(str(int(subject_id)).encode()) % 10_000) / 10_000
    return 'train' if u < fractions[0] else 'validation' if u < sum(fractions) else 'test'


TEMPORAL_CUTS = (2016, 2017)          # train <= 2016, validation 2017, test >= 2018 (MIMIC-IV-ED spans 2011-2019)


def approx_year(stay_year, anchor_year, anchor_year_group):
    """Real calendar year of a stay, to +-1 year.

    MIMIC shifts each patient's dates by a constant; anchor_year (shifted) falls in the real 3-year
    anchor_year_group ('2014 - 2016'). The middle year of that group plus the shifted offset from
    anchor_year gives the real year with at most one year of error."""
    start = pd.to_numeric(pd.Series(anchor_year_group).astype(str).str[:4], errors='coerce').to_numpy()
    return start + 1 + (np.asarray(stay_year) - np.asarray(anchor_year))


def temporal_split(year, cuts=TEMPORAL_CUTS):
    """Stay-level split by approximate calendar year. A returning patient can appear in a later split,
    as in prospective deployment; prior-visit information enters only through triage-time features."""
    year = np.asarray(year)
    return np.where(year <= cuts[0], 'train', np.where(year <= cuts[1], 'validation', 'test'))


def build(ed_dir, hosp_dir, icu_dir, temporal_cuts=TEMPORAL_CUTS):
    stays = read(ed_dir, 'edstays'); triage = read(ed_dir, 'triage')
    patients = read(hosp_dir, 'patients'); admissions = read(hosp_dir, 'admissions')
    transfers = read(hosp_dir, 'transfers'); icustays = read(icu_dir, 'icustays')
    diagnoses = read(hosp_dir, 'diagnoses_icd')
    df = stays.merge(triage.drop(columns='subject_id'), on='stay_id', how='left', validate='one_to_one')
    df = df.merge(patients[['subject_id', 'anchor_age', 'anchor_year', 'anchor_year_group']], on='subject_id', how='left')
    df = df.merge(admissions[['hadm_id', 'admission_type', 'hospital_expire_flag']], on='hadm_id', how='left')
    intime = pd.to_datetime(df.intime)
    labels = label_stays(df, transfers, icustays)
    x = pd.DataFrame({'stay_id': df.stay_id, 'subject_id': df.subject_id, 'intime': df.intime})
    x['age'] = df.anchor_age + (intime.dt.year - df.anchor_year)
    for c, (lo, hi) in VITALS.items():
        v = pd.to_numeric(df[c], errors='coerce')
        x[c] = v.where(v.between(lo, hi))
    x['pain_status'] = pain_status(df.pain)
    x['gender'] = df.gender.where(df.gender.isin(['F', 'M']))
    x['arrival_transport'] = df.arrival_transport.fillna('UNKNOWN')
    x['acuity'] = pd.to_numeric(df.acuity, errors='coerce').where(lambda a: a.isin([1, 2, 3, 4, 5]))
    x['arrival_hour_block'] = intime.dt.hour // 6
    x[TEXT] = df[TEXT].fillna('').astype(str).str.strip().str.lower()
    for name, pattern in KEYWORDS.items():
        x[name] = x[TEXT].str.contains(pattern, regex=True).astype(int)
    # Prior utilisation, counted only from events that began before this ED arrival.
    for kind, (s, t) in {'ed': (stays.subject_id, stays.intime), 'hosp': (admissions.subject_id, admissions.admittime),
                         'icu': (icustays.subject_id, icustays.intime)}.items():
        for d, v in prior_counts(df.subject_id.to_numpy(), df.intime, s, t).items():
            x[f'n_{kind}_{d}d'] = v
    # Charlson comorbidities from admissions discharged before this arrival (5-year look-back).
    cci = comorbidity.prior_comorbidity(df.subject_id.to_numpy(), df.intime, admissions, diagnoses)
    x = pd.concat([x, cci.set_index(x.index), labels], axis=1)
    # Benchmark-comparable outcomes (Xie et al. 2022), for side-by-side reporting only.
    x['bench_hospitalization'] = df.hadm_id.notna().to_numpy()
    x['bench_critical'] = (x.bench_icu_12h | (df.hospital_expire_flag == 1)).to_numpy()
    x['admission_type'] = df.admission_type.fillna('').to_numpy()
    adult = x.age >= 18
    x.loc[~adult & (x.label >= 0), ['label', 'exclusion']] = [-1, 'under18_or_unknown_age']
    x['split'] = x.subject_id.map(subject_split)
    x['approx_year'] = approx_year(intime.dt.year, df.anchor_year, df.anchor_year_group)
    x['temporal_split'] = temporal_split(x.approx_year, temporal_cuts)
    assert not FORBIDDEN & set(x.columns), 'post-triage or excluded column leaked into features'
    kept = x[x.label >= 0].reset_index(drop=True)
    audit = {'raw_stays': len(x), 'included': len(kept), 'patients': int(kept.subject_id.nunique()),
             'excluded': x.loc[x.label < 0, 'exclusion'].value_counts().to_dict(),
             'classes': {n: int((kept.label == i).sum()) for i, n in enumerate(CLASSES)},
             'classes_by_split': {s: {n: int(((kept.split == s) & (kept.label == i)).sum()) for i, n in enumerate(CLASSES)}
                                  for s in ('train', 'validation', 'test')},
             'classes_by_temporal_split': {s: {n: int(((kept.temporal_split == s) & (kept.label == i)).sum())
                                               for i, n in enumerate(CLASSES)} for s in ('train', 'validation', 'test')},
             'temporal_cuts': list(temporal_cuts),
             'stays_by_approx_year': kept.approx_year.value_counts().sort_index().astype(int).to_dict(),
             'comorbidity': {'any_prior_admission_5y': float((kept.n_hosp_5y_discharged > 0).mean()),
                             'mean_cci_by_class': kept.cci_score.groupby(kept.label.map(dict(enumerate(CLASSES))))
                                 .mean().round(2).to_dict(),
                             'prevalence': kept[[f'cci_{c}' for c in comorbidity.CATEGORIES]].mean().round(3).to_dict()},
             'first_units': kept.first_unit.value_counts().head(25).to_dict(),
             'critical_vs_icu24_agreement': float(((kept.label == 1) == kept.icu_within_24h)[kept.label.isin([1, 2])].mean())
             if kept.label.isin([1, 2]).any() else None,
             'hadm_id_without_admission': {
                 'by_disposition': x[x.bench_hospitalization & (x.label != -1) & ~x.label.isin([1, 2])]
                     .assign(d=lambda f: f.label.map(dict(enumerate(CLASSES)))).groupby(['d', 'admission_type']).size()
                     .pipe(lambda c: {f'{a} / {b}': int(n) for (a, b), n in c.items()}),
                 'share_of_bench_hospitalised': float((kept.bench_hospitalization & ~kept.label.isin([1, 2])).sum()
                                                      / max(kept.bench_hospitalization.sum(), 1))},
             'label_vs_bench_critical': pd.crosstab(kept.label.map(dict(enumerate(CLASSES))), kept.bench_critical)
                 .rename(columns=str).to_dict(orient='index'),
             'informative_missingness': {
                 'any_vital_missing': kept.assign(m=kept[list(VITALS)[:-1]].isna().any(axis=1))
                     .groupby(kept.label.map(dict(enumerate(CLASSES)))).m.mean().round(3).to_dict(),
                 'acuity_missing': kept.acuity.isna().groupby(kept.label.map(dict(enumerate(CLASSES)))).mean().round(3).to_dict(),
                 'pain_status': pd.crosstab(kept.pain_status, kept.label.map(dict(enumerate(CLASSES)))).to_dict(orient='index')},
             'missing_fraction': kept[NUMERIC + CATEGORICAL].isna().mean().round(3).to_dict(),
             'keyword_coverage': float((kept[list(KEYWORDS)].sum(axis=1) > 0).mean()),
             'empty_chief_complaint': float((kept[TEXT] == '').mean()),
             'unique_chief_complaints': int(kept[TEXT].nunique())}
    return kept, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ed', default=DEMO / 'mimic-iv-ed-demo/2.2/ed', type=Path, help='directory with edstays/triage')
    ap.add_argument('--hosp', default=DEMO / 'mimic-iv-demo/2.2', type=Path, help='MIMIC-IV root with hosp/ and icu/')
    ap.add_argument('--name', default='demo')
    ap.add_argument('--temporal-cuts', nargs=2, type=int, default=list(TEMPORAL_CUTS),
                    help='last train year, last validation year (approximate real years)')
    a = ap.parse_args()
    kept, audit = build(a.ed, a.hosp / 'hosp', a.hosp / 'icu', tuple(a.temporal_cuts))
    out = ROOT / 'data' / 'mimic_processed'; out.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out / f'{a.name}.csv', index=False)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / f'mimic_cohort_{a.name}.json').write_text(json.dumps(audit, indent=2, default=str))
    print(json.dumps({k: audit[k] for k in ('raw_stays', 'included', 'classes', 'excluded', 'hadm_id_without_admission',
                                            'informative_missingness', 'keyword_coverage',
                                            'classes_by_temporal_split', 'comorbidity')}, indent=2, default=str))


if __name__ == '__main__':
    main()
