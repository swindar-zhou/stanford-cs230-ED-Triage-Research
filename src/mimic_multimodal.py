"""ClinicalBERT (chief complaint) + tabular triage network for MIMIC-IV-ED destination prediction.

    python -m src.mimic_multimodal --data demo --smoke              # pipeline check on the open demo
    python -m src.mimic_multimodal --data full                      # frozen ClinicalBERT, all arms
    python -m src.mimic_multimodal --data full --arms fusion_finetune --device cuda

Arms (identical tabular preprocessing, seeds, early stopping and metrics):
  acuity_only       logistic regression on triage acuity (ESI) alone - the nurse-triage reference
  xgb_tabular       XGBoost on triage vitals, pain status, acuity, age, sex, arrival, prior utilisation, Charlson
  xgb_keywords      + the 10 chief-complaint keyword flags of the Xie et al. (2022) benchmark
  xgb_text          + 32 PCA dims of frozen ClinicalBERT complaint vectors
  tabular           MLP on the tabular block only
  text              frozen ClinicalBERT complaint vector -> MLP (no tabular)
  fusion            tabular MLP branch + frozen ClinicalBERT branch, concatenated
  fusion_bert       same as fusion with general-domain bert-base-uncased (domain-pretraining control)
  fusion_finetune   fusion with ClinicalBERT fine-tuned end to end (GPU recommended)
The test split is never scored unless --evaluate-test is passed; select everything on validation.
--split benchmark reproduces the benchmark's visit-level random 80/20 split (seed 10; 1/8 of train held out
for validation). It lets one patient appear in train and test, so the default patient-level split is
the primary analysis and the benchmark split is for comparison with published numbers only.
--external NAME additionally scores every arm, trained and selected on --data, on another site's cohort
(e.g. MC-MED, Stanford): its validation split by default, its test split with --evaluate-test. Only the
shared core features are used in that mode (see EXTERNAL_DROP).
--core-features trains and scores within one site on that same shared feature set, so an external result can be
split into feature loss (internal full vs internal core) and site shift (internal core vs external).
--split temporal trains on stays up to 2016, selects on 2017 and tests on 2018-2019 (approximate real years
from anchor_year_group; cuts set in src.mimic_cohort --temporal-cuts).
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from .feature_eval import numeric_pipe, onehot_pipe, metric_fns, TARGETS
from .mimic_cohort import ROOT, NUMERIC, CATEGORICAL, TEXT, CLASSES, KEYWORDS, HISTORY, COMORBIDITY
from . import text_encoder

ARMS = ['acuity_only', 'xgb_tabular', 'xgb_keywords', 'xgb_text', 'tabular', 'text', 'fusion', 'fusion_bert', 'fusion_finetune']
DEFAULT_ARMS = ARMS[:-1]


# Cross-site validation uses only fields defined the same way in MIMIC-IV-ED and MC-MED: no pain (absent in
# MC-MED), no prior-utilisation or comorbidity counts (different look-back sources and definitions).
DROP_GROUPS = {'history': set(HISTORY), 'comorbidity': set(COMORBIDITY), 'pain': {'pain', 'pain_status'}}
EXTERNAL_DROP = set().union(*DROP_GROUPS.values())


def feature_columns(external=False, drop=()):
    """external=True drops every site-specific group; drop names a subset of DROP_GROUPS (within-site ablation)."""
    dropped = EXTERNAL_DROP if external else set().union(set(), *(DROP_GROUPS[g] for g in drop))
    return [c for c in NUMERIC if c not in dropped], [c for c in CATEGORICAL if c not in dropped]


def categories_as_text(X):
    """One text type per column, missing as 'missing'. A text column with gaps (e.g. MC-MED gender outside F/M)
    would otherwise be filled with the number -1 and mix types, which the one-hot encoder rejects."""
    X = pd.DataFrame(X)
    return X.astype(object).where(X.notna(), 'missing').astype(str)


def tabular_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    cat = Pipeline([('text', FunctionTransformer(categories_as_text, feature_names_out='one-to-one')),
                    ('encode', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))])
    return ColumnTransformer([('num', numeric_pipe(), numeric), ('cat', cat, categorical)])


def complaint_vectors(texts, encoder):
    """Encode unique complaint strings once, then index back to rows."""
    unique, inverse = np.unique(np.asarray(texts, dtype=str), return_inverse=True)
    return text_encoder.encode(list(unique), encoder)[inverse]


class FusionNet(nn.Module):
    def __init__(self, d_tab, d_text, use_tab=True, use_text=True, dropout=.15, bert=None):
        super().__init__()
        self.use_tab, self.use_text, self.bert = use_tab, use_text, bert
        self.tab = nn.Sequential(nn.Linear(d_tab, 64), nn.ReLU(), nn.Dropout(dropout)) if use_tab else None
        self.txt = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_text, 64), nn.ReLU(), nn.Dropout(dropout)) if use_text else None
        self.head = nn.Sequential(nn.Linear(64 * (use_tab + use_text), 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 4))

    def text_features(self, text):
        if self.bert is None:
            return text                                      # precomputed frozen vectors
        hidden = self.bert(input_ids=text[:, 0], attention_mask=text[:, 1]).last_hidden_state
        mask = text[:, 1].unsqueeze(-1).float()
        return (hidden * mask).sum(1) / mask.sum(1)

    def forward(self, tab, text):
        parts = []
        if self.use_tab:
            parts.append(self.tab(tab))
        if self.use_text:
            parts.append(self.txt(self.text_features(text)))
        return F.log_softmax(self.head(torch.cat(parts, 1)), dim=1)


def fit_net(model, tab, text, y, tab_v, text_v, y_v, seed, dev, max_epochs, patience, lr=1e-3, bert_lr=2e-5, batch=256):
    torch.manual_seed(seed)
    groups = [{'params': [p for n, p in model.named_parameters() if not n.startswith('bert.')], 'lr': lr}]
    if model.bert is not None:
        groups.append({'params': model.bert.parameters(), 'lr': bert_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    model.to(dev)
    data = torch.utils.data.TensorDataset(torch.tensor(tab), torch.tensor(text), torch.tensor(y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))

    def predict(t, x):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(t), 1024):
                out.append(model(torch.tensor(t[i:i + 1024]).to(dev), torch.tensor(x[i:i + 1024]).to(dev)).cpu())
        return torch.cat(out)

    best, stale, state, history = float('inf'), 0, None, []
    for epoch in range(max_epochs):
        model.train(); total = 0.0
        for tb, xb, yb in loader:
            tb, xb, yb = tb.to(dev), xb.to(dev), yb.to(dev)
            opt.zero_grad(); loss = F.nll_loss(model(tb, xb), yb); loss.backward(); opt.step()
            total += loss.item() * len(yb)
        val = F.nll_loss(predict(tab_v, text_v), torch.tensor(y_v, dtype=torch.long)).item()
        history.append({'epoch': epoch + 1, 'train_loss': total / len(y), 'validation_nll': val})
        if val < best - 1e-5:
            best, stale, state = val, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(state)
    return (lambda t, x: predict(t, x).exp().numpy().astype(float)), history


def tokenize(texts, max_length=32):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(text_encoder.ENCODERS['clinicalbert'])
    enc = tok(list(texts), padding='max_length', truncation=True, max_length=max_length, return_tensors='np')
    return np.stack([enc['input_ids'], enc['attention_mask']], axis=1).astype(np.int64)


def score(y, probs, k):
    rows = []
    for (t, metric), f in metric_fns(k).items():
        vals = []
        for p in probs:
            try:
                vals.append(f(y, p))
            except ValueError:                               # class absent in a tiny split
                vals.append(np.nan)
        rows.append({'target': t, 'metric': metric, 'value': float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else None,
                     'seed_sd': float(np.nanstd(vals)) if not np.all(np.isnan(vals)) else None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='demo', help='name used by src.mimic_cohort / src.mcmed_cohort --name')
    ap.add_argument('--external', default=None, help='cohort name of another site to score (external validation)')
    ap.add_argument('--arms', nargs='+', default=DEFAULT_ARMS, choices=ARMS)
    ap.add_argument('--seeds', nargs='+', type=int, default=[230, 231, 232, 233, 234])
    ap.add_argument('--budget', type=float, default=0.05)
    ap.add_argument('--device', default=text_encoder.device())
    ap.add_argument('--split', default='patient', choices=['patient', 'temporal', 'benchmark'])
    ap.add_argument('--core-features', action='store_true',
                    help='use only the features both sites share (as in --external), without scoring another site; '
                         'the within-site control for external validation')
    ap.add_argument('--drop-groups', nargs='+', default=[], choices=sorted(DROP_GROUPS),
                    help='drop these site-specific feature groups (within-site ablation for the feature-loss Shapley split)')
    ap.add_argument('--smoke', action='store_true', help='few epochs, one seed: checks the code path only')
    ap.add_argument('--evaluate-test', action='store_true', help='score the locked test split (do once, at the end)')
    a = ap.parse_args()
    if a.smoke:
        a.seeds = a.seeds[:1]
    max_epochs, patience = (3, 2) if a.smoke else (60, 6)

    def load(name):
        d = pd.read_csv(ROOT / 'data' / 'mimic_processed' / f'{name}.csv', keep_default_na=False, na_values=[''])
        d[TEXT] = d[TEXT].fillna('').astype(str)
        return d

    df = load(a.data)
    eval_split = 'test' if a.evaluate_test else 'validation'
    if a.split == 'benchmark':
        test_idx = df.sample(frac=0.2, random_state=10).index
        rest = df.index.difference(test_idx)
        val_idx = df.loc[rest].sample(frac=0.125, random_state=10).index
        df['split'] = 'train'; df.loc[val_idx, 'split'] = 'validation'; df.loc[test_idx, 'split'] = 'test'
    elif a.split == 'temporal':
        df['split'] = df.temporal_split
    tr, va, ev = (df[df.split == s].reset_index(drop=True) for s in ('train', 'validation', eval_split))
    targets = {'internal': ev}
    if a.external:
        ext = load(a.external)
        targets['external'] = ext[ext.split == eval_split].reset_index(drop=True)
    num_cols, cat_cols = feature_columns(external=bool(a.external) or a.core_features, drop=a.drop_groups)
    y, yv = tr.label.to_numpy(int), va.label.to_numpy(int)
    prep = tabular_preprocessor(num_cols, cat_cols)
    x = prep.fit_transform(tr[num_cols + cat_cols]).astype(np.float32)
    xv = prep.transform(va[num_cols + cat_cols]).astype(np.float32)
    xs = {k: prep.transform(d[num_cols + cat_cols]).astype(np.float32) for k, d in targets.items()}
    ys = {k: d.label.to_numpy(int) for k, d in targets.items()}
    text_cache = {}

    def frozen(encoder):
        if encoder not in text_cache:
            text_cache[encoder] = (complaint_vectors(tr[TEXT], encoder), complaint_vectors(va[TEXT], encoder),
                                   {k: complaint_vectors(d[TEXT], encoder) for k, d in targets.items()})
        return text_cache[encoder]

    suffix = '' if a.split == 'patient' else f'_{a.split}_split'
    suffix += f'_external_{a.external}' if a.external else ''
    suffix += '_core_features' if a.core_features and not a.external else ''
    suffix += f'_drop_{"_".join(sorted(a.drop_groups))}' if a.drop_groups and not (a.external or a.core_features) else ''
    out_dir = ROOT / 'results' / f'mimic_{a.data}{suffix}'; out_dir.mkdir(parents=True, exist_ok=True)
    rows, histories = [], []
    for arm in a.arms:
        probs = {k: [] for k in targets}
        for seed in a.seeds:
            if arm == 'acuity_only':
                enc = onehot_pipe().fit(tr[['acuity']])
                m = LogisticRegression(max_iter=2000).fit(enc.transform(tr[['acuity']]), y)
                preds = {}
                for k, d in targets.items():
                    preds[k] = np.zeros((len(d), 4)); preds[k][:, m.classes_] = m.predict_proba(enc.transform(d[['acuity']]))
            elif arm.startswith('xgb'):
                parts, parts_t = [x], {k: [xs[k]] for k in targets}
                if arm == 'xgb_keywords':
                    parts.append(tr[list(KEYWORDS)].to_numpy(float))
                    for k, d in targets.items():
                        parts_t[k].append(d[list(KEYWORDS)].to_numpy(float))
                if arm == 'xgb_text':
                    t, _, tt = frozen('clinicalbert')
                    pca = PCA(32, random_state=0).fit(t)
                    parts.append(pca.transform(t))
                    for k in targets:
                        parts_t[k].append(pca.transform(tt[k]))
                m = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                  objective='multi:softprob', num_class=4, eval_metric='mlogloss', n_jobs=4,
                                  random_state=seed, tree_method='hist')
                present = np.unique(y)                       # XGBoost needs contiguous labels
                m.fit(np.hstack(parts), np.searchsorted(present, y))
                preds = {}
                for k, d in targets.items():
                    preds[k] = np.zeros((len(d), 4)); preds[k][:, present] = m.predict_proba(np.hstack(parts_t[k]))
            else:
                bert = None
                if arm == 'fusion_finetune':
                    from transformers import AutoModel
                    bert = AutoModel.from_pretrained(text_encoder.ENCODERS['clinicalbert'])
                    t, tv = tokenize(tr[TEXT]), tokenize(va[TEXT])
                    tt = {k: tokenize(d[TEXT]) for k, d in targets.items()}
                    d_text = bert.config.hidden_size
                else:
                    t, tv, tt = frozen('bert' if arm == 'fusion_bert' else 'clinicalbert')
                    d_text = t.shape[1]
                model = FusionNet(x.shape[1], d_text, use_tab=arm != 'text', use_text=arm != 'tabular', bert=bert)
                predict, hist = fit_net(model, x, t, y, xv, tv, yv, seed, a.device, max_epochs, patience,
                                        batch=32 if bert is not None else 256)
                histories += [{'arm': arm, 'seed': seed, **h} for h in hist]
                preds = {k: predict(xs[k], tt[k]) for k in targets}
            for k, p in preds.items():
                probs[k].append(p / p.sum(1, keepdims=True))
        for k, d in targets.items():
            ye = ys[k]
            site = a.data if k == 'internal' else a.external
            rows += [{'arm': arm, 'site': site, 'split': eval_split, 'subset': 'all', **r}
                     for r in score(ye, probs[k], max(1, int(round(a.budget * len(ye)))))]
            if k == 'internal' and a.split == 'temporal':    # as Nguyen et al. 2021: also report patients unseen in training
                new = ~d.subject_id.isin(tr.subject_id).to_numpy()
                rows += [{'arm': arm, 'site': site, 'split': eval_split, 'subset': 'unseen_patients', **r}
                         for r in score(ye[new], [q[new] for q in probs[k]], max(1, int(round(a.budget * new.sum()))))]
            np.savez_compressed(ROOT / 'data' / 'mimic_processed' / f'{a.data}{suffix}_{site}_{arm}_{eval_split}.npz',
                                y=ye, p=np.stack(probs[k]))
        print(f'{arm}: done ({len(a.seeds)} seeds)', flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / f'metrics_{eval_split}.csv', index=False)
    tag = '' if eval_split == 'validation' else f'_{eval_split}'          # keep the validation files when scoring test
    pd.DataFrame(histories).to_csv(out_dir / f'training_curves{tag}.csv', index=False)
    meta = {'data': a.data, 'external': a.external, 'split_scheme': a.split, 'arms': a.arms, 'seeds': a.seeds,
            'smoke': a.smoke, 'core_features': a.core_features, 'drop_groups': a.drop_groups, 'split_scored': eval_split, 'features': {'numeric': num_cols, 'categorical': cat_cols},
            'n': {'train': len(tr), 'validation': len(va), **{f'{k}_{eval_split}': len(d) for k, d in targets.items()}},
            'classes_scored': {k: {c: int((ys[k] == i).sum()) for i, c in enumerate(CLASSES)} for k in targets}}
    (out_dir / f'run_metadata{tag}.json').write_text(json.dumps(meta, indent=2))
    view = metrics[metrics.metric.isin(['auroc', 'recall_at_budget']) & (metrics.subset == 'all')]
    print(view.pivot_table(index=['site', 'arm'], columns=['target', 'metric'], values='value').round(3).to_string())
    if 'demo' in (a.data, a.external) or 'fake' in str(a.external):
        print('\nDemo / synthetic data: these numbers check the code path and are not results.')


if __name__ == '__main__':
    main()
