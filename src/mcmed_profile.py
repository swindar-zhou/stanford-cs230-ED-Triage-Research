"""Descriptive profile of the Stanford ED (MC-MED) data, before any model.

    python -m src.mcmed_profile --root PATH/mc-med/1.0.1         # writes results/mcmed_profile.{json,md}
    python -m src.mcmed_profile --sanitize results/mcmed_cohort_mcmed.json   # small-cell suppression in place

Questions it answers, each next to NHAMCS (this repo, 2020-2021 only) or published numbers:
  1. Destination mix: how rare is critical care at an academic ED vs the national sample?
  2. ESI vs destination: under-triage (ICU patients triaged ESI 3-5) and over-triage (ESI 1-2 sent home);
     ESI-only AUROC in two populations, matching Xie et al. 2022 (all visits) and Nguyen et al. 2021 (admitted).
  3. Informative missingness by destination (Rose et al., "Missingness in Action").
  4. Bounce-backs: discharged visits that return within 72 h and are admitted. MC-MED is the only one of our
     datasets with a linked next visit, so it can show how often "discharge" was a missed admission.
  5. Observation stays: how they look against inpatient and discharge, to justify the label mapping.
  6. Chief complaints and admitting services: where the "other inpatient" class hides heterogeneity.

Outcome columns (ED_dispo, next-visit fields, Hosp_LOS, Admit_service) are used here only to describe
outcomes. They never become model features (see MCMED_FORBIDDEN in src/mcmed_cohort.py).
Dates are shifted per patient in MC-MED, so no calendar-time analysis is done here.
Every count below MIN_CELL visits is suppressed, and so is any rate computed from it.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .mcmed_cohort import read, VITAL_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MIN_CELL = 11
DISPO_ORDER = ['Discharge', 'Observation', 'Inpatient', 'ICU']
ADMITTED = {'Observation', 'Inpatient', 'ICU'}
# Published ESI-only AUROCs, as quoted in the cited papers (see reports/related_work.md).
PUBLISHED = {'xie_2022_all_visits_critical': 0.80, 'nguyen_2021_admitted_icu': 0.67}


def n_ok(n):
    return int(n) if n >= MIN_CELL else None


def rate(num, den):
    return round(float(num) / den, 4) if den >= MIN_CELL and num >= MIN_CELL else None


def suppress(obj):
    """Replace integer counts under MIN_CELL with None anywhere in a nested dict/list."""
    if isinstance(obj, dict):
        return {k: suppress(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [suppress(v) for v in obj]
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool) and 0 < obj < MIN_CELL:
        return None
    return obj


def esi_auroc(acuity, positive):
    ok = acuity.notna()
    y, s = positive[ok].astype(int), -acuity[ok]                 # ESI 1 = most urgent
    return round(float(roc_auc_score(y, s)), 4) if y.sum() >= MIN_CELL and (1 - y).sum() >= MIN_CELL else None


def profile(v):
    v = v.copy()
    v['acuity'] = pd.to_numeric(v.Triage_acuity.astype(str).str[0], errors='coerce').where(lambda a: a.isin([1, 2, 3, 4, 5]))
    v['dispo'] = v.ED_dispo.where(v.ED_dispo.isin(DISPO_ORDER), 'Other/unknown')
    n = len(v)
    out = {'visits': n, 'patients': int(v.MRN.nunique())}

    counts = v.dispo.value_counts()
    out['destination_mix'] = {d: {'n': n_ok(counts.get(d, 0)), 'share': rate(counts.get(d, 0), n)}
                              for d in DISPO_ORDER + ['Other/unknown']}

    # ESI x destination, row = ESI level.
    ct = pd.crosstab(v.acuity.fillna(0).astype(int), v.dispo)
    out['esi_by_destination'] = {('unknown' if e == 0 else f'ESI {e}'): {d: n_ok(ct.loc[e].get(d, 0)) for d in ct.columns}
                                 for e in ct.index}
    icu, home = v.dispo == 'ICU', v.dispo == 'Discharge'
    out['triage_mismatch'] = {
        'icu_triaged_esi_3_to_5': rate((icu & v.acuity.ge(3)).sum(), icu.sum()),
        'esi_1_2_discharged': rate((home & v.acuity.le(2)).sum(), v.acuity.le(2).sum()),
        'esi_3_admitted_or_icu': rate((v.dispo.isin(ADMITTED) & v.acuity.eq(3)).sum(), v.acuity.eq(3).sum())}
    admitted = v.dispo.isin(ADMITTED)
    out['esi_only_auroc'] = {
        'icu_vs_rest_all_visits': esi_auroc(v.acuity, icu),
        'admitted_or_icu_vs_discharge': esi_auroc(v.acuity[v.dispo.isin(DISPO_ORDER)], admitted[v.dispo.isin(DISPO_ORDER)]),
        'icu_among_admitted': esi_auroc(v.acuity[admitted], icu[admitted]),
        'published_for_comparison': PUBLISHED}

    # Informative missingness.
    vit = [VITAL_COLUMNS[k] for k in VITAL_COLUMNS]
    miss = pd.DataFrame({'any_triage_vital_missing': v[vit].apply(pd.to_numeric, errors='coerce').isna().any(axis=1),
                         'esi_unknown': v.acuity.isna(),
                         'chief_complaint_empty': v.CC.fillna('').astype(str).str.strip().eq('')})
    out['missingness_by_destination'] = {d: {c: rate(miss.loc[v.dispo == d, c].sum(), (v.dispo == d).sum()) for c in miss}
                                         for d in DISPO_ORDER}

    # Bounce-backs after discharge.
    hours = pd.to_numeric(v.get('Hours_to_next_visit'), errors='coerce')
    nxt = v.get('Dispo_class_next_visit', pd.Series('', index=v.index)).fillna('').astype(str)
    next_admit = nxt.str.contains('icu|inpatient|observation|admit', case=False)
    back72 = home & hours.le(72)
    out['bounce_back_after_discharge'] = {
        'returned_within_72h': rate(back72.sum(), home.sum()),
        'returned_within_72h_and_admitted': rate((back72 & next_admit).sum(), home.sum()),
        'returned_within_72h_and_icu': rate((back72 & nxt.str.contains('icu', case=False)).sum(), home.sum()),
        'by_esi_returned_72h_admitted': {f'ESI {e}': rate((back72 & next_admit & v.acuity.eq(e)).sum(), (home & v.acuity.eq(e)).sum())
                                         for e in range(1, 6)},
        'next_visit_class_values': {k: n_ok(c) for k, c in nxt[back72].value_counts().items()}}

    # Observation vs inpatient vs discharge.
    los = pd.to_numeric(v.get('Hosp_LOS'), errors='coerce')
    out['observation'] = {d: {'n': n_ok((v.dispo == d).sum()),
                              'esi_1_2_share': rate((v.acuity.le(2) & (v.dispo == d)).sum(), (v.dispo == d).sum()),
                              'median_hosp_los_days': (round(float(los[v.dispo == d].median()), 2)
                                                       if los[v.dispo == d].notna().sum() >= MIN_CELL else None)}
                          for d in DISPO_ORDER}

    # Chief complaints (free text, aggregated, n >= 100) and admitting services.
    cc = v.CC.fillna('').astype(str).str.strip().str.lower()
    g = pd.DataFrame({'cc': cc, 'icu': icu, 'adm': admitted}).query("cc != ''").groupby('cc')
    tab = g.agg(n=('icu', 'size'), icu_rate=('icu', 'mean'), admit_rate=('adm', 'mean')).query('n >= 100')
    out['chief_complaints'] = {
        'unique': int(cc[cc != ''].nunique()),
        'most_common': tab.sort_values('n', ascending=False).head(20).round(4).reset_index().to_dict('records'),
        'highest_icu_rate': tab.sort_values('icu_rate', ascending=False).head(15).round(4).reset_index().to_dict('records')}
    svc = v.get('Admit_service')
    if svc is not None:
        out['admit_service_top'] = {d: {k: n_ok(c) for k, c in svc[v.dispo == d].fillna('Unknown').value_counts().head(12).items()}
                                    for d in ['Inpatient', 'Observation', 'ICU']}
    return suppress(out)


def nhamcs_reference():
    path = ROOT / 'results' / 'cohort_audit.json'
    if not path.exists():
        return None
    years = [y for y in json.loads(path.read_text()) if y['year'] in (2020, 2021)]   # 2022 is the locked test year
    tot = {k: sum(y['classes'][k] for y in years) for k in years[0]['classes']}
    n = sum(tot.values())
    return {'years': [y['year'] for y in years], 'included': n, 'share': {k: round(c / n, 4) for k, c in tot.items()}}


def report(p, nh):
    pct = lambda x: '—' if x is None else f'{100 * x:.1f}%'
    num = lambda x: '—' if x is None else f'{x:,}'
    L = ['# MC-MED (Stanford ED) profile', '',
         f"{num(p['visits'])} visits, {num(p['patients'])} patients. Counts under {MIN_CELL} are suppressed (—).", '',
         '## 1. Destination mix', '', '| destination | MC-MED | NHAMCS 2020-21 (closest class) |', '|---|---|---|']
    nh_map = {'Discharge': 'community_discharge', 'ICU': 'critical_care', 'Inpatient': 'other_inpatient', 'Observation': None}
    for d in DISPO_ORDER:
        ref = nh['share'].get(nh_map[d]) if nh and nh_map[d] else None
        L.append(f"| {d} | {pct(p['destination_mix'][d]['share'])} | {pct(ref) if ref is not None else 'n/a'} |")
    if nh:
        L.append(f"| Hospital transfer | not recorded | {pct(nh['share']['hospital_transfer'])} |")
    a, t = p['esi_only_auroc'], p['triage_mismatch']
    L += ['', '## 2. Triage level (ESI) against destination', '',
          f"- ICU patients triaged ESI 3-5 (possible under-triage): {pct(t['icu_triaged_esi_3_to_5'])}",
          f"- ESI 1-2 patients discharged home: {pct(t['esi_1_2_discharged'])}",
          f"- ESI 3 patients admitted, observed or sent to ICU: {pct(t['esi_3_admitted_or_icu'])}", '',
          '| ESI-only AUROC | MC-MED | published |', '|---|---|---|',
          f"| ICU vs everyone else, all visits | {a['icu_vs_rest_all_visits']} | Xie 2022 (MIMIC, critical outcome): {PUBLISHED['xie_2022_all_visits_critical']} |",
          f"| ICU among admitted patients | {a['icu_among_admitted']} | Nguyen 2021 (Stanford, ICU within 24 h): {PUBLISHED['nguyen_2021_admitted_icu']} |",
          f"| admitted/observation/ICU vs discharge | {a['admitted_or_icu_vs_discharge']} | |", '',
          'Populations and outcome definitions differ; compare within a row as a direction, not as equal numbers.', '',
          '## 3. Missing information by destination', '', '| destination | any triage vital missing | ESI unknown | empty chief complaint |', '|---|---|---|---|']
    for d in DISPO_ORDER:
        m = p['missingness_by_destination'][d]
        L.append(f"| {d} | {pct(m['any_triage_vital_missing'])} | {pct(m['esi_unknown'])} | {pct(m['chief_complaint_empty'])} |")
    b = p['bounce_back_after_discharge']
    L += ['', '## 4. Discharged, then back within 72 hours', '',
          f"- Returned within 72 h: {pct(b['returned_within_72h'])} of discharges",
          f"- Returned within 72 h and admitted/observed/ICU: {pct(b['returned_within_72h_and_admitted'])}",
          f"- Returned within 72 h to the ICU: {pct(b['returned_within_72h_and_icu'])}",
          '- By triage level (returned and admitted, share of discharges at that level): ' +
          ', '.join(f"{k} {pct(x)}" for k, x in b['by_esi_returned_72h_admitted'].items()), '',
          'These visits carry a "discharge" label in every model in this repo. They bound how much of the',
          'discharge class is a delayed admission rather than a correct prediction target.', '',
          '## 5. Observation stays', '', '| destination | n | ESI 1-2 | median hospital LOS (days) |', '|---|---|---|---|']
    for d in DISPO_ORDER:
        o = p['observation'][d]
        L.append(f"| {d} | {o['n'] if o['n'] is not None else '—'} | {pct(o['esi_1_2_share'])} | {o['median_hosp_los_days'] if o['median_hosp_los_days'] is not None else '—'} |")
    c = p['chief_complaints']
    L += ['', '## 6. Chief complaints', '', f"{num(c['unique'])} distinct complaint strings. Highest ICU rate among complaints with at least 100 visits:", '',
          '| complaint | visits | ICU | admitted/obs/ICU |', '|---|---|---|---|']
    L += [f"| {r['cc']} | {r['n']} | {pct(r['icu_rate'])} | {pct(r['admit_rate'])} |" for r in c['highest_icu_rate']]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, help='directory containing visits.csv')
    ap.add_argument('--sanitize', nargs='*', type=Path, default=[], help='apply small-cell suppression to these JSON files in place')
    a = ap.parse_args()
    for f in a.sanitize:
        f.write_text(json.dumps(suppress(json.loads(f.read_text())), indent=2, default=str))
    if a.root is None:
        return
    visits = read(a.root, 'visits')
    if visits is None:
        raise FileNotFoundError(f'visits.csv not found in {a.root}')
    p, nh = profile(visits), nhamcs_reference()
    p['nhamcs_reference'] = nh
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'mcmed_profile.json').write_text(json.dumps(p, indent=2, default=str))
    (ROOT / 'results' / 'mcmed_profile.md').write_text(report(p, nh))
    print((ROOT / 'results' / 'mcmed_profile.md').read_text())


if __name__ == '__main__':
    main()
