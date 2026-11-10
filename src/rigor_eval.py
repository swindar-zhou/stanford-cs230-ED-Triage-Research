"""Section 4: evaluation rigor. Train 2020 / validate 2021 only; never reads 2022.

Uses a five-class label that splits hospital transfer into psychiatric and medical transfer.
  A. Hospital-grouped vs visit-random 5-fold CV within each year (does hospital-feature gain survive
     unseen hospitals?).
  B. 2020 -> 2021 models: hospital-cluster bootstrap vs visit bootstrap CIs; survey-weighted metrics.
  C. Temperature scaling for miscalibrated models, cross-fitted over halves of 2021 hospitals.
  D. Decision curve analysis (net benefit) for each target.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBClassifier
from .build_cohort import ROOT
from .feature_eval import preprocessor, columns_for
from .transfer_types import load as load_subtypes

OUT = ROOT / 'results' / 'rigor_v1'
PRIVATE = ROOT / 'data' / 'rigor_v1'
CONFIG = ROOT / 'configs' / 'rigor_v1.json'
CLASSES5 = ['discharge', 'critical_care', 'other_inpatient', 'psych_transfer', 'medical_transfer']
TARGETS = {'critical_care': [1], 'medical_transfer': [4], 'psych_transfer': [3], 'admission_or_transfer': [1, 2, 3, 4]}


def load(year):
    df = load_subtypes(year)
    df['label5'] = df.group.map({0: 0, 1: 1, 2: 2, 'psych': 3, 'medical': 4}).astype(int)
    path = next((ROOT / 'data' / 'raw' / str(year)).glob('*.dta'))
    raw = pd.read_stata(path, convert_categoricals=False, columns=['HOSPCODE', 'PATCODE', 'PATWT'])
    raw['record_id'] = str(year) + ':' + raw.HOSPCODE.astype(str) + ':' + raw.PATCODE.astype(str)
    return df.merge(raw[['record_id', 'PATWT']], on='record_id', how='left', validate='one_to_one')


def score(p, t):
    return p[:, TARGETS[t]].sum(1)


def truth(y, t):
    return np.isin(y, TARGETS[t]).astype(int)


def recall_at(y01, s, frac, w=None):
    """Top fraction of visits (by count, or by survey weight when w is given) receive alerts."""
    order = np.argsort(-s, kind='stable')
    if w is None:
        k = max(1, int(round(frac * len(s))))
        return y01[order[:k]].sum() / y01.sum()
    cw = np.cumsum(w[order]); chosen = order[cw <= frac * w.sum()]
    return (w[chosen] * y01[chosen]).sum() / (w * y01).sum()


def metrics(y, p, frac, w=None):
    out = {}
    for t in TARGETS:
        y01, s = truth(y, t), score(p, t)
        out[(t, 'auroc')] = roc_auc_score(y01, s, sample_weight=w)
        out[(t, 'auprc')] = average_precision_score(y01, s, sample_weight=w)
        out[(t, 'recall_at_budget')] = recall_at(y01, s, frac, w)
    return out


def fit(kind, x, y, seed):
    if kind == 'logistic':
        return LogisticRegression(C=1.0, max_iter=5000, random_state=seed).fit(x, y)
    return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         objective='multi:softprob', num_class=5, eval_metric='mlogloss', n_jobs=2,
                         random_state=seed, tree_method='hist').fit(x, y)


def cross_validation(df, year, protocol):
    rows = []
    y = df.label5.to_numpy()
    for scheme in ('visit_random', 'hospital_grouped'):
        splitter = (KFold(5, shuffle=True, random_state=230) if scheme == 'visit_random' else GroupKFold(5))
        splits = list(splitter.split(df, y, groups=df.hospital if scheme == 'hospital_grouped' else None))
        for set_name in protocol['cv_feature_sets']:
            groups = protocol['feature_sets'][set_name]
            cols = columns_for(groups)
            for kind in protocol['cv_models']:
                oof = np.zeros((len(df), 5))
                for tr_idx, te_idx in splits:
                    prep = preprocessor(groups)
                    x = prep.fit_transform(df.iloc[tr_idx][cols]).astype(np.float32)
                    xt = prep.transform(df.iloc[te_idx][cols]).astype(np.float32)
                    m = fit(kind, x, y[tr_idx], 230)
                    oof[te_idx] = m.predict_proba(xt)
                for (t, metric), v in metrics(y, oof, protocol['budget']).items():
                    rows.append({'year': year, 'scheme': scheme, 'feature_set': set_name, 'model': kind,
                                 'target': t, 'metric': metric, 'value': float(v)})
                print(f'CV {year} {scheme} {set_name} {kind}', flush=True)
    return rows


def temperature(logp, y):
    """Fit a single temperature T on log-probabilities by minimising NLL."""
    def nll(logT):
        z = logp / np.exp(logT); z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method='bounded').x))


def apply_t(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T; z = z - z.max(1, keepdims=True)
    e = np.exp(z); return e / e.sum(1, keepdims=True)


def ece(y01, s, bins=10):
    edges = np.linspace(0, 1, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & ((s < hi) if hi < 1 else (s <= hi))
        if m.any():
            total += m.mean() * abs(y01[m].mean() - s[m].mean())
    return float(total)


def net_benefit(y01, s, thresholds):
    n = len(y01); out = []
    for pt in thresholds:
        alert = s >= pt
        tp, fp = (alert & (y01 == 1)).sum(), (alert & (y01 == 0)).sum()
        out.append(tp / n - fp / n * pt / (1 - pt))
    return np.array(out)


def main():
    protocol = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True); PRIVATE.mkdir(parents=True, exist_ok=True)
    tr, va = load(2020), load(2021)
    y, yv, w = tr.label5.to_numpy(), va.label5.to_numpy(), va.PATWT.to_numpy(float)
    frac = protocol['budget']
    # A. Cross-validation within each year.
    cv = cross_validation(tr, 2020, protocol) + cross_validation(va, 2021, protocol)
    pd.DataFrame(cv).to_csv(OUT / 'cv_grouped_vs_random.csv', index=False)
    # B. 2020 -> 2021 main models with the five-class label.
    probs = {}
    for spec in protocol['main_models']:
        groups = protocol['feature_sets'][spec['feature_set']]; cols = columns_for(groups)
        prep = preprocessor(groups)
        x = prep.fit_transform(tr[cols]).astype(np.float32); xv = prep.transform(va[cols]).astype(np.float32)
        seeds = protocol['seeds'] if spec['model'] == 'xgboost' else protocol['seeds'][:1]
        probs[spec['name']] = [fit(spec['model'], x, y, s).predict_proba(xv) for s in seeds]
        np.savez_compressed(PRIVATE / f'{spec["name"]}.npz', y=yv, p=np.stack(probs[spec['name']]))
        print('main', spec['name'], flush=True)
    main_rows, ci_rows = [], []
    hospitals = va.hospital.to_numpy(); uniq = np.unique(hospitals)
    members = {h: np.flatnonzero(hospitals == h) for h in uniq}
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    visit_boot = [rng.integers(0, len(yv), len(yv)) for _ in range(protocol['bootstrap_replicates'])]
    cluster_boot = [np.concatenate([members[h] for h in rng.choice(uniq, len(uniq))])
                    for _ in range(protocol['bootstrap_replicates'])]
    for name, ps in probs.items():
        unweighted = [metrics(yv, p, frac) for p in ps]
        weighted = [metrics(yv, p, frac, w) for p in ps]
        for key in unweighted[0]:
            main_rows.append({'model': name, 'target': key[0], 'metric': key[1],
                              'unweighted': float(np.mean([m[key] for m in unweighted])),
                              'survey_weighted': float(np.mean([m[key] for m in weighted]))})
        if name == protocol['ci_model']:
            for boot_name, boots in (('visit', visit_boot), ('hospital_cluster', cluster_boot)):
                samples = {}
                for idx in boots:
                    vals = [metrics(yv[idx], p[idx], frac) for p in ps]
                    for key in vals[0]:
                        samples.setdefault(key, []).append(np.mean([v[key] for v in vals]))
                for key, s in samples.items():
                    ci_rows.append({'model': name, 'bootstrap': boot_name, 'target': key[0], 'metric': key[1],
                                    'ci_low': float(np.percentile(s, 2.5)), 'ci_high': float(np.percentile(s, 97.5))})
            print('bootstrap done', flush=True)
    pd.DataFrame(main_rows).to_csv(OUT / 'main_unweighted_vs_survey.csv', index=False)
    pd.DataFrame(ci_rows).to_csv(OUT / 'bootstrap_visit_vs_cluster.csv', index=False)
    # C. Temperature scaling, cross-fitted over two halves of 2021 hospitals (4-class section 1/3 models).
    half = np.isin(hospitals, rng.permutation(uniq)[: len(uniq) // 2])
    y4 = va.label.to_numpy()
    temp_rows = []
    for name, path in protocol['calibration_models'].items():
        d = np.load(ROOT / path); assert (d['y'] == y4).all()
        for seed_i, p in enumerate(d['p']):
            cal = np.zeros_like(p); Ts = []
            for fit_mask in (half, ~half):
                T = temperature(np.log(np.clip(p[fit_mask], 1e-12, 1)), y4[fit_mask]); Ts.append(T)
                cal[~fit_mask] = apply_t(p[~fit_mask], T)
            for t, c in (('critical_care', 1), ('hospital_transfer', 3), ('admission_or_transfer', None)):
                y01 = (y4 != 0).astype(int) if c is None else (y4 == c).astype(int)
                before = 1 - p[:, 0] if c is None else p[:, c]
                after = 1 - cal[:, 0] if c is None else cal[:, c]
                k = int(round(frac * len(y4)))
                temp_rows.append({'model': name, 'seed_index': seed_i, 'target': t, 'T_half_a': Ts[0], 'T_half_b': Ts[1],
                                  'ece_before': ece(y01, before), 'ece_after': ece(y01, after),
                                  'recall_before': y01[np.argsort(-before, kind='stable')[:k]].sum() / y01.sum(),
                                  'recall_after': y01[np.argsort(-after, kind='stable')[:k]].sum() / y01.sum()})
    pd.DataFrame(temp_rows).to_csv(OUT / 'temperature_scaling.csv', index=False)
    # D. Decision curves on the main models (first seed for XGBoost; averaged seeds give the same picture).
    thresholds = np.round(np.arange(0.01, 0.51, 0.01), 2)
    dca = []
    for t in TARGETS:
        y01 = truth(yv, t)
        prev = y01.mean()
        treat_all = prev - (1 - prev) * thresholds / (1 - thresholds)
        for th, nb in zip(thresholds, treat_all):
            dca.append({'target': t, 'strategy': 'alert everyone', 'threshold': th, 'net_benefit': float(nb)})
        for name, ps in probs.items():
            nb = np.mean([net_benefit(y01, score(p, t), thresholds) for p in ps], axis=0)
            dca += [{'target': t, 'strategy': name, 'threshold': th, 'net_benefit': float(v)} for th, v in zip(thresholds, nb)]
    pd.DataFrame(dca).to_csv(OUT / 'decision_curves.csv', index=False)
    counts = {c: [int((y == i).sum()), int((yv == i).sum())] for i, c in enumerate(CLASSES5)}
    (OUT / 'run_metadata.json').write_text(json.dumps({'protocol': protocol, 'class_counts_2020_2021': counts,
        'hospitals_2021': int(len(uniq)), 'test_evaluated': False}, indent=2))


if __name__ == '__main__':
    main()
