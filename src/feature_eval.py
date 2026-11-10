"""Section 2: does more triage-time information help, and is transfer patient- or hospital-driven?

Train 2020 / validate 2021 only; never loads 2022. Same LR / XGBoost / MLP recipes as budget_v1
(unweighted cross-entropy), fitted on nested feature sets built from src/features_v2.py groups.
"""
import hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from .build_cohort import ROOT, NUMERIC, CATEGORICAL
from .budget_eval import fit_mlp, budget_metrics
from .features_v2 import ARRIVAL_CAT, ARRIVAL_NUM, REASON_SLOTS, HISTORY, HISTORY_NUM, HOSPITAL_CAT

OUT = ROOT / 'results' / 'features_v1'
PRIVATE = ROOT / 'data' / 'features_v1'
CONFIG = ROOT / 'configs' / 'features_v1.json'
GROUP_COLUMNS = {'base': NUMERIC + CATEGORICAL, 'arrival': ARRIVAL_CAT + ARRIVAL_NUM, 'reasons': REASON_SLOTS,
                 'history': HISTORY + HISTORY_NUM, 'hospital': HOSPITAL_CAT}
# target -> (truth function, score function)
TARGETS = {'critical_care': (lambda y: y == 1, lambda p: p[:, 1]),
           'hospital_transfer': (lambda y: y == 3, lambda p: p[:, 3]),
           'admission_or_transfer': (lambda y: y != 0, lambda p: 1 - p[:, 0])}


class MultiHot(BaseEstimator, TransformerMixin):
    """Multi-hot over codes appearing in any slot; vocabulary = codes seen >= min_count times in training."""
    def __init__(self, min_count=20):
        self.min_count = min_count

    def fit(self, X, y=None):
        values = pd.Series(np.asarray(X).ravel())
        counts = values[values > 0].value_counts()
        self.vocab_ = np.sort(counts[counts >= self.min_count].index.to_numpy())
        return self

    def transform(self, X):
        X = np.asarray(X)
        out = np.zeros((len(X), len(self.vocab_) + 1), dtype=np.float32)
        index = {c: i for i, c in enumerate(self.vocab_)}
        for r, row in enumerate(X):
            for v in row:
                if v > 0:
                    out[r, index.get(v, len(self.vocab_))] = 1  # last column: rare code present
        return out


def numeric_pipe():
    return Pipeline([('fill', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
                     ('scale', StandardScaler())])


def onehot_pipe(min_frequency=None):
    kwargs = {'min_frequency': min_frequency, 'handle_unknown': 'infrequent_if_exist'} if min_frequency else \
             {'handle_unknown': 'ignore'}
    return Pipeline([('fill', SimpleImputer(strategy='constant', fill_value=-1)),
                     ('encode', OneHotEncoder(sparse_output=False, **kwargs))])


def preprocessor(groups):
    parts = []
    if 'base' in groups:  # identical to the frozen baseline encoding
        parts += [('base_num', numeric_pipe(), NUMERIC), ('base_cat', onehot_pipe(), CATEGORICAL)]
    if 'arrival' in groups:
        parts += [('arr_cat', onehot_pipe(20), ARRIVAL_CAT), ('arr_num', numeric_pipe(), ARRIVAL_NUM)]
    if 'reasons' in groups:
        parts += [('reasons', MultiHot(20), REASON_SLOTS)]
    if 'history' in groups:
        parts += [('hist', Pipeline([('fill', SimpleImputer(strategy='constant', fill_value=0, add_indicator=True))]),
                   HISTORY), ('hist_num', numeric_pipe(), HISTORY_NUM)]
    if 'hospital' in groups:
        parts += [('hosp', onehot_pipe(20), HOSPITAL_CAT)]
    return ColumnTransformer(parts, remainder='drop')


def columns_for(groups):
    return [c for g in groups for c in GROUP_COLUMNS[g]]


def fit_predictors(kind, x, y, xv, yv, seeds):
    """Returns list of (seed, predict_fn) fitted on x."""
    out = []
    for seed in seeds:
        if kind == 'logistic':
            m = LogisticRegression(C=1.0, max_iter=5000, random_state=seed).fit(x, y)
            out.append((seed, m.predict_proba))
        elif kind == 'xgboost':
            m = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              objective='multi:softprob', num_class=4, eval_metric='mlogloss', n_jobs=2,
                              random_state=seed, tree_method='hist').fit(x, y)
            out.append((seed, m.predict_proba))
        else:
            _, _, net = fit_mlp(x, y, xv, yv, np.ones(4), seed, return_model=True)
            def predict(a, net=net):
                with torch.no_grad():
                    return torch.softmax(net(torch.tensor(a, dtype=torch.float32)), dim=1).numpy()
            out.append((seed, predict))
    return out


def metric_fns(k):
    fns = {}
    for t, (truth, score) in TARGETS.items():
        fns[(t, 'auroc')] = lambda y, p, truth=truth, score=score: roc_auc_score(truth(y).astype(int), score(p))
        fns[(t, 'auprc')] = lambda y, p, truth=truth, score=score: average_precision_score(truth(y).astype(int), score(p))
        fns[(t, 'recall_at_budget')] = lambda y, p, truth=truth, score=score: budget_metrics(truth(y).astype(int), score(p), k)['recall']
        fns[(t, 'ppv_at_budget')] = lambda y, p, truth=truth, score=score: budget_metrics(truth(y).astype(int), score(p), k)['ppv']
    return fns


def main():
    protocol = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True); PRIVATE.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / 'data/processed_v2/2020.csv')
    val = pd.read_csv(ROOT / 'data/processed_v2/2021.csv')
    assert set(train.record_id).isdisjoint(val.record_id)
    y, yv = train.label.to_numpy(int), val.label.to_numpy(int)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    k = int(round(protocol['budget'] * len(yv)))
    fns = metric_fns(k)
    probs, dims, fitted = {}, {}, {}
    for name, groups in protocol['feature_sets'].items():
        cols = columns_for(groups)
        prep = preprocessor(groups)
        x = prep.fit_transform(train[cols]).astype(np.float32)
        xv = prep.transform(val[cols]).astype(np.float32)
        dims[name] = int(x.shape[1])
        for kind in protocol['models']:
            seeds = protocol['seeds'] if kind != 'logistic' else protocol['seeds'][:1]
            preds = fit_predictors(kind, x, y, xv, yv, seeds)
            probs[(name, kind)] = [np.asarray(f(xv), float) for _, f in preds]
            np.savez_compressed(PRIVATE / f'{name}__{kind}.npz', y=yv, p=np.stack(probs[(name, kind)]))
            if name == protocol['importance_set']:
                fitted[kind] = (prep, cols, preds[0][1])
            print(f'{name} {kind}: {x.shape[1]} dims, {len(seeds)} seeds', flush=True)
    # Point estimates with seed SD.
    rows = []
    for (name, kind), ps in probs.items():
        for (t, metric), f in fns.items():
            vals = [f(yv, p) for p in ps]
            rows.append({'feature_set': name, 'model': kind, 'target': t, 'metric': metric,
                         'value': float(np.mean(vals)), 'seed_sd': float(np.std(vals)), 'seeds': len(ps),
                         'dims': dims[name]})
    point = pd.DataFrame(rows)
    # Paired bootstrap differences for the pre-specified comparisons.
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    boots = [rng.integers(0, len(yv), len(yv)) for _ in range(protocol['bootstrap_replicates'])]
    diffs = []
    for new, ref in protocol['comparisons']:
        for kind in protocol['models']:
            for t in TARGETS:
                for metric in protocol['bootstrap_metrics']:
                    f = fns[(t, metric)]
                    d = [np.mean([f(yv[i], p[i]) for p in probs[(new, kind)]]) -
                         np.mean([f(yv[i], p[i]) for p in probs[(ref, kind)]]) for i in boots]
                    est = point[(point.feature_set == new) & (point.model == kind) & (point.target == t) &
                                (point.metric == metric)].value.item() - \
                          point[(point.feature_set == ref) & (point.model == kind) & (point.target == t) &
                                (point.metric == metric)].value.item()
                    diffs.append({'feature_set': new, 'reference': ref, 'model': kind, 'target': t, 'metric': metric,
                                  'difference': est, 'ci_low': float(np.percentile(d, 2.5)),
                                  'ci_high': float(np.percentile(d, 97.5))})
        print(f'bootstrap {new} vs {ref} done', flush=True)
    # Group permutation importance on the full set (first seed), AUPRC drop per target.
    imp = []
    prng = np.random.default_rng(protocol['bootstrap_seed'] + 1)
    for kind, (prep, cols, predict) in fitted.items():
        base_p = predict(prep.transform(val[cols]).astype(np.float32))
        for group in protocol['feature_sets'][protocol['importance_set']]:
            drops = {t: [] for t in TARGETS}
            for _ in range(protocol['permutation_repeats']):
                shuffled = val[cols].copy()
                order = prng.permutation(len(val))
                shuffled[GROUP_COLUMNS[group]] = val[GROUP_COLUMNS[group]].to_numpy()[order]
                p = predict(prep.transform(shuffled).astype(np.float32))
                for t in TARGETS:
                    f = fns[(t, 'auprc')]
                    drops[t].append(f(yv, base_p) - f(yv, p))
            for t in TARGETS:
                imp.append({'model': kind, 'group': group, 'target': t, 'auprc_drop': float(np.mean(drops[t])),
                            'sd': float(np.std(drops[t]))})
    # Hospital heterogeneity in validation (codes are not stable across years; anonymised).
    hosp = val.groupby('hospital').agg(visits=('label', 'size'), transfers=('label', lambda s: int((s == 3).sum())),
                                       critical=('label', lambda s: int((s == 1).sum()))).reset_index(drop=True)
    hosp = hosp.sort_values('visits').reset_index(drop=True)
    point.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / 'comparisons.csv', index=False)
    pd.DataFrame(imp).to_csv(OUT / 'group_importance.csv', index=False)
    hosp.to_csv(OUT / 'hospital_rates_validation.csv', index=False)
    meta = {'protocol': protocol, 'dims': dims, 'alerts_at_budget': k,
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'test_evaluated': False, 'validation_is_selection_set': True}
    (OUT / 'run_metadata.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
