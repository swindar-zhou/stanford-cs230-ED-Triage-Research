"""Section 5: ClinicalBERT representations of reason-for-visit text. Train 2020 / validate 2021 only.

NHAMCS releases reason codes, not free-text complaints, but each code has an official English label
(Stata value labels). We encode every label once with a frozen encoder and test whether those
vectors help (a) the section 3 network, in place of or on top of learned code embeddings, and
(b) XGBoost, as 32 PCA dimensions next to or instead of multi-hot codes. A general-domain BERT with
the same architecture isolates the effect of clinical pretraining. Same dense features, seeds,
early stopping, alert budget and paired bootstrap as section 3.
"""
import hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from .build_cohort import ROOT
from .feature_eval import metric_fns, TARGETS, MultiHot
from .features_v2 import REASON_SLOTS
from .deep_eval import dense_preprocessor, dense_columns, rfv_codes, calibration
from .deep_models import RFVVocab, TriageNet, loss_fn, train, SLOTS
from .text_models import TextTriageNet, build_text_table, text_indices
from . import text_encoder

OUT = ROOT / 'results' / 'text_v1'
PRIVATE = ROOT / 'data' / 'text_v1'
CONFIG = ROOT / 'configs' / 'text_v1.json'


def reason_labels():
    labels = {}
    for year in (2020, 2021):
        path = next((ROOT / 'data' / 'raw' / str(year)).glob('*.dta'))
        with pd.io.stata.StataReader(path) as reader:
            labels.update({int(k): str(v) for k, v in reader.value_labels()['RFVF'].items() if int(k) >= 10050})
    return labels


def slot_text_features(codes, index, table, pca):
    """First-slot text PCA vector and mean over slots 2-5 (zeros when empty)."""
    rows = text_indices(codes, index)
    z = pca.transform(table[rows.ravel()]).reshape(rows.shape + (-1,))
    present = (rows > 0)[..., None]
    first = z[:, 0] * present[:, 0]
    rest = (z[:, 1:] * present[:, 1:]).sum(1) / np.maximum(present[:, 1:].sum(1), 1)
    return np.hstack([first, rest]).astype(np.float32)


def neighbours(index, table, labels, probes, k=5):
    codes = np.array(sorted(index, key=index.get))
    v = table[[index[c] for c in codes]]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    out = []
    for c in probes:
        if c not in index:
            continue
        sim = v @ v[list(codes).index(c)]
        order = [j for j in np.argsort(-sim) if codes[j] != c][:k]
        out.append({'code': int(c), 'label': labels[c],
                    'neighbours': [f'{labels[int(codes[j])]} ({sim[j]:.2f})' for j in order]})
    return out


def main():
    protocol = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True); PRIVATE.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(ROOT / 'data/processed_v2/2020.csv')
    val_df = pd.read_csv(ROOT / 'data/processed_v2/2021.csv')
    y, yv = train_df.label.to_numpy(int), val_df.label.to_numpy(int)
    prep = dense_preprocessor()
    x = prep.fit_transform(train_df[dense_columns()]).astype(np.float32)
    xv = prep.transform(val_df[dense_columns()]).astype(np.float32)
    codes, codes_v = rfv_codes(train_df), rfv_codes(val_df)
    vocab = RFVVocab().fit(codes)
    r, rv = vocab.transform(codes), vocab.transform(codes_v)
    labels = reason_labels()
    used = set(np.unique(np.concatenate([codes.ravel(), codes_v.ravel()]))) - {0}
    tables = {}
    for enc in protocol['encoders']:
        index, table = build_text_table(labels, labels, lambda t, enc=enc: text_encoder.encode(t, enc))
        tables[enc] = (index, table)
    coverage = {'codes_used': len(used), 'codes_with_text': int(sum(c in labels for c in used)),
                'label_count': len(labels)}

    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    probs, histories = {}, []
    for spec in protocol['models']:
        name = spec['name']; probs[name] = []
        for seed in protocol['seeds']:
            if spec['kind'] == 'xgb':
                parts, parts_v = [x], [xv]
                if 'multihot' in spec['reasons']:
                    mh = MultiHot(20).fit(train_df[REASON_SLOTS])
                    parts.append(mh.transform(train_df[REASON_SLOTS])); parts_v.append(mh.transform(val_df[REASON_SLOTS]))
                if 'clinicalbert' in spec['reasons']:
                    index, table = tables['clinicalbert']
                    pca = PCA(spec['pca_dims'], random_state=0).fit(table[2:])   # code book only
                    parts.append(slot_text_features(codes, index, table, pca))
                    parts_v.append(slot_text_features(codes_v, index, table, pca))
                m = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, objective='multi:softprob', num_class=4,
                                  eval_metric='mlogloss', n_jobs=2, random_state=seed, tree_method='hist')
                p = m.fit(np.hstack(parts), y).predict_proba(np.hstack(parts_v))
            else:
                torch.manual_seed(seed)
                if spec['kind'] == 'hier':
                    rr, rrv = (np.zeros_like(r), np.zeros_like(rv)) if spec.get('no_reasons') else (r, rv)
                    model = TriageNet(x.shape[1], vocab.sizes(), protocol['emb_dim'])
                else:
                    index, table = tables[spec['encoder']]
                    rr = np.concatenate([r, text_indices(codes, index)[..., None]], axis=-1)
                    rrv = np.concatenate([rv, text_indices(codes_v, index)[..., None]], axis=-1)
                    model = TextTriageNet(x.shape[1], vocab.sizes(), table, protocol['emb_dim'], spec['mode'])
                _, hist = train(model, loss_fn('ce'), x, rr, y, xv, rrv, yv, seed)
                histories += [{'model': name, 'seed': seed, **h} for h in hist]
                with torch.no_grad():
                    p = model(torch.tensor(xv), torch.tensor(rrv)).exp().numpy().astype(float)
            probs[name].append(p / p.sum(1, keepdims=True))
        np.savez_compressed(PRIVATE / f'{name}.npz', y=yv, p=np.stack(probs[name]))
        print(f'{name}: {len(protocol["seeds"])} seeds', flush=True)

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

    # Rare-complaint slice: validation visits whose first reason was seen < N times in training.
    counts = pd.Series(codes[:, 0][codes[:, 0] > 0]).value_counts()
    first_v = codes_v[:, 0]
    rare = np.array([c > 0 and counts.get(c, 0) < protocol['rare_code_max_train_count'] for c in first_v])
    slice_rows = []
    for name, ps in probs.items():
        for t, (truth, score) in TARGETS.items():
            tv = truth(yv[rare]).astype(int)
            if tv.sum() < 5:
                continue
            slice_rows.append({'model': name, 'target': t, 'n': int(rare.sum()), 'positives': int(tv.sum()),
                               'auroc': float(np.mean([roc_auc_score(tv, score(p[rare])) for p in ps])),
                               'auprc': float(np.mean([average_precision_score(tv, score(p[rare])) for p in ps]))})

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

    probes = {enc: neighbours(*tables[enc], labels, protocol['neighbour_probe_codes']) for enc in tables}
    point.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / 'comparisons.csv', index=False)
    pd.DataFrame(slice_rows).to_csv(OUT / 'rare_code_slice.csv', index=False)
    pd.DataFrame(histories).to_csv(OUT / 'training_curves.csv', index=False)
    (OUT / 'neighbours.json').write_text(json.dumps(probes, indent=2))
    meta = {'protocol': protocol, 'dense_dims': int(x.shape[1]), 'alerts_at_budget': k, 'coverage': coverage,
            'rare_slice_n': int(rare.sum()),
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'test_evaluated': False, 'validation_is_selection_set': True}
    (OUT / 'run_metadata.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
