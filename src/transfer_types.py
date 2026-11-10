"""Psychiatric vs non-psychiatric (medical) hospital transfer. Train 2020 / validate 2021; never reads 2022.

The four-class label merges TRANPSYC (transfer to psychiatric hospital) and TRANOTH (transfer to a
non-psychiatric hospital). This module splits them to ask whether they are different problems.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from .build_cohort import ROOT
from .feature_eval import preprocessor, columns_for, GROUP_COLUMNS
from .budget_eval import budget_metrics

OUT = ROOT / 'results' / 'transfer_types_v1'
YEARS = (2020, 2021)
SEEDS = [230, 231, 232, 233, 234]
BUDGET = 0.05
# Mental-health reason-for-visit codes (NHAMCS RFV labels): psychological symptoms, psychoses,
# substance use, psychiatric evaluation/therapy, detox, suicide attempt, drug/alcohol adverse effects.
MH_RANGES = [(11000, 11305), (11450, 11550), (11650, 11650), (23000, 23210), (31300, 31300),
             (44100, 44100), (45181, 45182), (58200, 58200), (59100, 59160)]
GROUPS = {0: 'Discharged', 2: 'Other inpatient', 1: 'Critical care', 'psych': 'Psychiatric transfer',
          'medical': 'Medical transfer'}


def is_mh(code):
    return any(lo <= code <= hi for lo, hi in MH_RANGES)


def load(year):
    path = next((ROOT / 'data' / 'raw' / str(year)).glob('*.dta'))
    raw = pd.read_stata(path, convert_categoricals=False, columns=['HOSPCODE', 'PATCODE', 'TRANPSYC', 'TRANOTH'])
    raw['record_id'] = str(year) + ':' + raw.HOSPCODE.astype(str) + ':' + raw.PATCODE.astype(str)
    df = pd.read_csv(ROOT / 'data' / 'processed_v2' / f'{year}.csv').merge(
        raw[['record_id', 'TRANPSYC', 'TRANOTH']], on='record_id', how='left', validate='one_to_one')
    df['group'] = df.label.map({0: 0, 1: 1, 2: 2, 3: None}).astype(object)
    df.loc[(df.label == 3) & (df.TRANPSYC == 1), 'group'] = 'psych'
    df.loc[(df.label == 3) & (df.TRANOTH == 1), 'group'] = 'medical'
    assert df.group.notna().all()
    codes = df[['RFV1', 'RFV2', 'RFV3', 'RFV4', 'RFV5']].fillna(0).astype(int).to_numpy()
    df['mh_reason'] = [any(is_mh(c) for c in row if c > 0) for row in codes]
    return df


def profile(df):
    rows = {
        'Median age (years)': lambda d: d.AGE.median(),
        'Mental-health reason for visit (%)': lambda d: 100 * d.mh_reason.mean(),
        'Arrived by ambulance (%)': lambda d: 100 * (d.ARREMS == 1).mean(),
        'Transferred in from another facility (%)': lambda d: 100 * (d.AMBTRANSFER == 1).mean(),
        'Triage immediate / emergent (%)': lambda d: 100 * d.IMMEDR.isin([1, 2]).mean(),
        'Triage level missing (%)': lambda d: 100 * d.IMMEDR.isna().mean(),
        'Non-metro hospital (%)': lambda d: 100 * (d.MSA == 2).mean(),
        'Hospital has EM residency (%)': lambda d: 100 * (d.EMEDRES == 1).mean(),
        'Lives in nursing home / institution (%)': lambda d: 100 * (d.RESIDNCE == 2).mean(),
        'Homeless (%)': lambda d: 100 * (d.RESIDNCE == 3).mean(),
        'Substance abuse history (%)': lambda d: 100 * (d.SUBSTAB == 1).mean(),
        'Depression history (%)': lambda d: 100 * (d.DEPRN == 1).mean(),
        'Mean chronic conditions': lambda d: d.TOTCHRON.mean(),
        'Abnormal pulse ox < 92% (%)': lambda d: 100 * (d.POPCT < 92).mean(),
        'Arrived 18:00-05:59 (%)': lambda d: 100 * d.ARRHOUR.isin([3, 0]).mean(),
    }
    out = []
    for g, name in GROUPS.items():
        d = df[df.group == g]
        out.append({'group': name, 'n': len(d), **{k: float(f(d)) for k, f in rows.items()}})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va = load(2020), load(2021)
    yv = va.group.to_numpy()
    k = int(round(BUDGET * len(va)))
    # 1. Who are they? Profiles per destination (both years pooled for stability, and per year).
    prof = pd.concat([profile(tr).assign(year=2020), profile(va).assign(year=2021)])
    # Rates by hospital type.
    rates = []
    for year, d in ((2020, tr), (2021, va)):
        for col, labels in (('MSA', {1: 'Metro', 2: 'Non-metro'}), ('EMEDRES', {1: 'EM residency', 2: 'No EM residency'})):
            for code, name in labels.items():
                s = d[d[col] == code]
                rates.append({'year': year, 'hospital_type': name, 'visits': len(s),
                              'psych_transfer_pct': 100 * (s.group == 'psych').mean(),
                              'medical_transfer_pct': 100 * (s.group == 'medical').mean(),
                              'critical_care_pct': 100 * (s.group == 1).mean()})
    # 2. How well does the current 4-class model's P(transfer) find each subtype?
    current = []
    for name, file in (('XGBoost patient+hospital', 'patient+hospital__xgboost.npz'),
                       ('LR base', 'base__logistic.npz')):
        d = np.load(ROOT / 'data' / 'features_v1' / file)
        assert (d['y'] == va.label.to_numpy()).all()
        for sub in ('psych', 'medical'):
            keep = (yv == sub) | (va.label.to_numpy() != 3)          # subtype vs all non-transfers
            truth_all = (yv == sub).astype(int)
            vals = {'auroc': [], 'recall_at_5pct': []}
            for p in d['p']:
                vals['auroc'].append(roc_auc_score(truth_all[keep], p[keep, 3]))
                vals['recall_at_5pct'].append(budget_metrics(truth_all, p[:, 3], k)['recall'])
            current.append({'model': name, 'subtype': sub, 'cases': int(truth_all.sum()),
                            'auroc_vs_non_transfers': float(np.mean(vals['auroc'])),
                            'share_caught_at_5pct': float(np.mean(vals['recall_at_5pct']))})
    # 3. Separate binary models per subtype: which information predicts each?
    sets = {'patient': ['base', 'arrival', 'reasons', 'history'], 'hospital_only': ['hospital'],
            'patient+hospital': ['base', 'arrival', 'reasons', 'history', 'hospital']}
    sep, imp = [], []
    rng = np.random.default_rng(2021)
    for sub in ('psych', 'medical'):
        y_tr = (tr.group == sub).astype(int).to_numpy(); y_va = (va.group == sub).astype(int).to_numpy()
        for set_name, groups in sets.items():
            cols = columns_for(groups); prep = preprocessor(groups)
            x = prep.fit_transform(tr[cols]).astype(np.float32); xv = prep.transform(va[cols]).astype(np.float32)
            scores = []
            for seed in SEEDS:
                m = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                  eval_metric='logloss', n_jobs=2, random_state=seed, tree_method='hist').fit(x, y_tr)
                p = m.predict_proba(xv)[:, 1]; scores.append(p)
                if set_name == 'patient+hospital' and seed == SEEDS[0]:
                    base_ap = average_precision_score(y_va, p)
                    for g in groups:
                        drops = []
                        for _ in range(5):
                            sh = va[cols].copy(); order = rng.permutation(len(va))
                            sh[GROUP_COLUMNS[g]] = va[GROUP_COLUMNS[g]].to_numpy()[order]
                            drops.append(base_ap - average_precision_score(
                                y_va, m.predict_proba(prep.transform(sh).astype(np.float32))[:, 1]))
                        imp.append({'subtype': sub, 'group': g, 'auprc_drop': float(np.mean(drops)),
                                    'relative_drop': float(np.mean(drops) / base_ap)})
            sep.append({'subtype': sub, 'feature_set': set_name, 'cases_train': int(y_tr.sum()), 'cases_val': int(y_va.sum()),
                        'prevalence_val': float(y_va.mean()),
                        'auroc': float(np.mean([roc_auc_score(y_va, s) for s in scores])),
                        'auprc': float(np.mean([average_precision_score(y_va, s) for s in scores])),
                        'recall_at_5pct': float(np.mean([budget_metrics(y_va, s, k)['recall'] for s in scores])),
                        'seed_sd_auprc': float(np.std([average_precision_score(y_va, s) for s in scores]))})
            print(sub, set_name, 'done', flush=True)
    # Top first reasons per subtype (validation + training pooled counts).
    from .deep_eval import rfv_labels
    labels = rfv_labels(); both = pd.concat([tr, va])
    top = []
    for sub in ('psych', 'medical'):
        c = both[both.group == sub].RFV1.dropna().astype(int).value_counts().head(10)
        top += [{'subtype': sub, 'code': int(code), 'label': labels.get(int(code), str(code)), 'visits': int(n),
                 'share': float(n / (both.group == sub).sum())} for code, n in c.items()]
    prof.to_csv(OUT / 'profiles.csv', index=False)
    pd.DataFrame(rates).to_csv(OUT / 'rates_by_hospital_type.csv', index=False)
    pd.DataFrame(current).to_csv(OUT / 'current_model_by_subtype.csv', index=False)
    pd.DataFrame(sep).to_csv(OUT / 'separate_models.csv', index=False)
    pd.DataFrame(imp).to_csv(OUT / 'separate_models_importance.csv', index=False)
    pd.DataFrame(top).to_csv(OUT / 'top_reasons.csv', index=False)
    (OUT / 'run_metadata.json').write_text(json.dumps({'years': YEARS, 'seeds': SEEDS, 'budget': BUDGET,
        'alerts_at_budget': k, 'mh_ranges': MH_RANGES, 'test_evaluated': False}, indent=2))


if __name__ == '__main__':
    main()
