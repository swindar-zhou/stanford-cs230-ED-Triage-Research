"""Section 3: reason-code embeddings, factorised head, and loss functions. Train 2020 / validate 2021 only.

All models use the patient+hospital dense features from section 2 with reason codes removed from the
dense block; reasons enter only through the embedding. References are the section 2 one-hot MLP and
XGBoost on patient+hospital (results/features_v1, data/features_v1).
"""
import hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from .build_cohort import ROOT, NUMERIC
from .feature_eval import numeric_pipe, onehot_pipe, metric_fns, TARGETS
from .features_v2 import ARRIVAL_CAT, ARRIVAL_NUM, HISTORY, HISTORY_NUM, HOSPITAL_CAT
from .weighted_experiment import weights
from .deep_models import RFVVocab, TriageNet, loss_fn, train, SLOTS, LEVELS
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

OUT = ROOT / 'results' / 'deep_v1'
PRIVATE = ROOT / 'data' / 'deep_v1'
CONFIG = ROOT / 'configs' / 'deep_v1.json'
REF = ROOT / 'data' / 'features_v1'


def dense_preprocessor():
    return ColumnTransformer([
        ('base_num', numeric_pipe(), NUMERIC), ('base_cat', onehot_pipe(), ['SEX', 'IMMEDR']),
        ('arr_cat', onehot_pipe(20), ARRIVAL_CAT), ('arr_num', numeric_pipe(), ARRIVAL_NUM),
        ('hist', Pipeline([('fill', SimpleImputer(strategy='constant', fill_value=0, add_indicator=True))]), HISTORY),
        ('hist_num', numeric_pipe(), HISTORY_NUM), ('hosp', onehot_pipe(20), HOSPITAL_CAT)], remainder='drop')


def dense_columns():
    return NUMERIC + ['SEX', 'IMMEDR'] + ARRIVAL_CAT + ARRIVAL_NUM + HISTORY + HISTORY_NUM + HOSPITAL_CAT


def rfv_codes(frame):
    return frame[SLOTS].fillna(0).to_numpy().astype(np.int64)


def rfv_labels():
    path = next((ROOT / 'data' / 'raw' / '2020').glob('*.dta'))
    with pd.io.stata.StataReader(path) as reader:
        return {int(k): v for k, v in reader.value_labels()['RFVF'].items()}


def calibration(truth, prob, bins=10):
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & ((prob < hi) if hi < 1 else (prob <= hi))
        if m.any():
            ece += m.mean() * abs(truth[m].mean() - prob[m].mean())
    return {'brier': float(np.mean((prob - truth) ** 2)), 'ece': float(ece)}


def main():
    protocol = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True); PRIVATE.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(ROOT / 'data/processed_v2/2020.csv')
    val_df = pd.read_csv(ROOT / 'data/processed_v2/2021.csv')
    y, yv = train_df.label.to_numpy(int), val_df.label.to_numpy(int)
    prep = dense_preprocessor()
    x = prep.fit_transform(train_df[dense_columns()]).astype(np.float32)
    xv = prep.transform(val_df[dense_columns()]).astype(np.float32)
    vocab = RFVVocab().fit(rfv_codes(train_df))
    r, rv = vocab.transform(rfv_codes(train_df)), vocab.transform(rfv_codes(val_df))
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    probs, histories, keep_model = {}, [], {}
    for spec in protocol['models']:
        name = spec['name']; probs[name] = []
        loss = loss_fn(spec['loss'], weights(y, spec.get('alpha', 0.5)), spec.get('gamma', 2.0))
        rr, rrv = (np.zeros_like(r), np.zeros_like(rv)) if spec.get('no_reasons') else (r, rv)
        for seed in protocol['seeds']:
            torch.manual_seed(seed)
            model = TriageNet(x.shape[1], vocab.sizes(), protocol['emb_dim'], spec['hierarchical'], spec['factorized'])
            epoch, hist = train(model, loss, x, rr, y, xv, rrv, yv, seed)
            with torch.no_grad():
                p = model(torch.tensor(xv), torch.tensor(rrv)).exp().numpy().astype(float)
            probs[name].append(p / p.sum(1, keepdims=True))
            histories += [{'model': name, 'seed': seed, **h} for h in hist]
            if seed == protocol['seeds'][0]:
                keep_model[name] = model
        np.savez_compressed(PRIVATE / f'{name}.npz', y=yv, p=np.stack(probs[name]))
        print(f'{name}: {len(protocol["seeds"])} seeds', flush=True)
    for ref, file in protocol['references'].items():
        probs[ref] = list(np.load(REF / file)['p'])
        assert (np.load(REF / file)['y'] == yv).all()
    k = int(round(protocol['budget'] * len(yv)))
    fns = metric_fns(k)
    rows = []
    for name, ps in probs.items():
        for (t, metric), f in fns.items():
            vals = [f(yv, p) for p in ps]
            rows.append({'model': name, 'target': t, 'metric': metric, 'value': float(np.mean(vals)),
                         'seed_sd': float(np.std(vals)), 'seeds': len(ps)})
        for t, (truth, score) in TARGETS.items():
            cal = [calibration(truth(yv).astype(float), np.clip(score(p), 0, 1)) for p in ps]
            for metric in ('brier', 'ece'):
                rows.append({'model': name, 'target': t, 'metric': metric,
                             'value': float(np.mean([c[metric] for c in cal])),
                             'seed_sd': float(np.std([c[metric] for c in cal])), 'seeds': len(ps)})
    point = pd.DataFrame(rows)
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    boots = [rng.integers(0, len(yv), len(yv)) for _ in range(protocol['bootstrap_replicates'])]
    diffs = []
    for new, ref in protocol['comparisons']:
        for t in TARGETS:
            for metric in protocol['bootstrap_metrics']:
                f = fns[(t, metric)]
                d = [np.mean([f(yv[i], p[i]) for p in probs[new]]) - np.mean([f(yv[i], p[i]) for p in probs[ref]])
                     for i in boots]
                est = (point[(point.model == new) & (point.target == t) & (point.metric == metric)].value.item() -
                       point[(point.model == ref) & (point.target == t) & (point.metric == metric)].value.item())
                diffs.append({'model': new, 'reference': ref, 'target': t, 'metric': metric, 'difference': est,
                              'ci_low': float(np.percentile(d, 2.5)), 'ci_high': float(np.percentile(d, 97.5))})
        print(f'bootstrap {new} vs {ref}', flush=True)
    # Embedding analysis on the first-seed hierarchical model.
    model = keep_model[protocol['embedding_model']]
    labels = rfv_labels()
    train_codes = rfv_codes(train_df)
    counts = pd.Series(train_codes[train_codes > 0]).value_counts()
    frequent = counts[counts >= protocol['embedding_min_count']].index.to_numpy()
    idx = vocab.transform(frequent.reshape(-1, 1))[:, 0, :]
    with torch.no_grad():
        vec = model.code_vectors(torch.tensor(idx).unsqueeze(1)).squeeze(1).numpy()
    xy = PCA(n_components=2, random_state=0).fit_transform(vec)
    emb = pd.DataFrame({'code': frequent, 'count': counts[frequent].to_numpy(), 'pc1': xy[:, 0], 'pc2': xy[:, 1],
                        'module': frequent // 10000, 'group': frequent // 1000,
                        'label': [labels.get(int(c), str(c)) for c in frequent]})
    # Counterfactual reason effect: set every validation visit's first reason to code c.
    first = train_df.RFV1.fillna(0).astype(int)
    top = first[first > 0].value_counts()
    top = top[top >= protocol['effect_min_count']].index.to_numpy()
    effects = []
    base_codes = rfv_codes(val_df)
    with torch.no_grad():
        for c in top:
            codes = base_codes.copy(); codes[:, 0] = c
            p = model(torch.tensor(xv), torch.tensor(vocab.transform(codes))).exp().numpy()
            seen = first == c
            effects.append({'code': int(c), 'label': labels.get(int(c), str(c)), 'train_count': int(seen.sum()),
                            'model_p_critical': float(p[:, 1].mean()), 'model_p_transfer': float(p[:, 3].mean()),
                            'model_p_admit_or_transfer': float(1 - p[:, 0].mean()),
                            'train_rate_critical': float((y[seen] == 1).mean()),
                            'train_rate_transfer': float((y[seen] == 3).mean())})
    point.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / 'comparisons.csv', index=False)
    pd.DataFrame(histories).to_csv(OUT / 'training_curves.csv', index=False)
    emb.to_csv(OUT / 'rfv_embedding_pca.csv', index=False)
    pd.DataFrame(effects).to_csv(OUT / 'rfv_effects.csv', index=False)
    meta = {'protocol': protocol, 'dense_dims': int(x.shape[1]), 'vocab_sizes': vocab.sizes(), 'alerts_at_budget': k,
            'parameters': {n: int(sum(p.numel() for p in m.parameters())) for n, m in keep_model.items()},
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'test_evaluated': False, 'validation_is_selection_set': True}
    (OUT / 'run_metadata.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
