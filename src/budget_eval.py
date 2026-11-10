"""Alert-budget evaluation on train (2020) / validation (2021) only; never loads 2022.

Question: is minority-class "zero recall" an argmax decision artifact rather than a ranking
failure, and does class weighting improve ranking or only move the operating point?
Each model ranks validation visits by P(class); the top b% of visits receive an alert.
"""
import copy, hashlib, json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from .build_cohort import ROOT, CLASSES, FEATURES
from .experiment import preprocessor
from .weighted_experiment import weights

OUT = ROOT / 'results' / 'budget_v1'
PRIVATE = ROOT / 'data' / 'budget_v1'
CONFIG = ROOT / 'configs' / 'budget_v1.json'
TARGETS = {'critical_care': 1, 'hospital_transfer': 3}


def alert_counts(n, budgets):
    return {b: max(1, int(round(b * n))) for b in budgets}


def top_k_hits(truth, score, k):
    """True positives among the k highest scores (stable order breaks ties)."""
    order = np.argsort(-score, kind='stable')[:k]
    return int(truth[order].sum())


def budget_metrics(truth, score, k):
    hits = top_k_hits(truth, score, k)
    positives = int(truth.sum())
    return {'recall': hits / positives if positives else np.nan, 'ppv': hits / k, 'tp': hits}


def fit_mlp(x, y, xv, yv, class_weights, seed, return_model=False):
    """Same architecture/early stopping as weighted_experiment.fit_mlp, with a seed argument."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, 32),
                        nn.ReLU(), nn.Dropout(.15), nn.Linear(32, 4))
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    vt, vy = torch.tensor(xv), torch.tensor(yv, dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt, yt), batch_size=256, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    best, stale, chosen = float('inf'), 0, 0
    for epoch in range(80):
        net.train()
        for xb, yb in loader:
            opt.zero_grad(); criterion(net(xb), yb).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            value = criterion(net(vt), vy).item()
        if value < best - 1e-5:
            best, state, chosen, stale = value, copy.deepcopy(net.state_dict()), epoch + 1, 0
        else:
            stale += 1
        if stale >= 10:
            break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        prob = torch.softmax(net(vt), dim=1).numpy()
    return (prob, chosen, net) if return_model else (prob, chosen)


def train_all(protocol, x, y, xv, yv):
    """Returns {model: [validation probability matrix per seed]}."""
    runs, epochs = {}, {}
    for spec in protocol['models']:
        name, kind, alpha = spec['name'], spec['kind'], spec['alpha']
        w = weights(y, alpha)
        seeds = protocol['seeds'] if kind in ('mlp', 'xgboost') else protocol['seeds'][:1]
        runs[name] = []
        for seed in seeds:
            if kind == 'logistic':
                model = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
                model.fit(x, y, sample_weight=w[y]); prob = model.predict_proba(xv)
            elif kind == 'xgboost':
                model = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, objective='multi:softprob', num_class=4,
                                      eval_metric='mlogloss', n_jobs=2, random_state=seed, tree_method='hist')
                model.fit(x, y, sample_weight=w[y]); prob = model.predict_proba(xv)
            else:
                prob, epoch = fit_mlp(x, y, xv, yv, w, seed)
                epochs.setdefault(name, []).append(epoch)
            prob = np.asarray(prob, dtype=float)
            runs[name].append(prob / prob.sum(axis=1, keepdims=True))
        print(f'trained {name} x{len(seeds)}', flush=True)
    return runs, epochs


def argmax_table(runs, yv):
    """Argmax operating point per model, averaged over seeds; PPV averages only seeds that alert."""
    rows = []
    for label, c in TARGETS.items():
        positives = int((yv == c).sum())
        for name, probs in runs.items():
            alerts = np.array([(p.argmax(1) == c).sum() for p in probs])
            tps = np.array([((p.argmax(1) == c) & (yv == c)).sum() for p in probs])
            alerting = alerts > 0
            rows.append({'target': label, 'model': name, 'alerts': float(alerts.mean()),
                         'alert_rate': float(alerts.mean()) / len(yv), 'recall': float(tps.mean()) / positives,
                         'ppv': float((tps[alerting] / alerts[alerting]).mean()) if alerting.any() else np.nan,
                         'seeds_with_alerts': int(alerting.sum()), 'seeds': len(probs)})
    return pd.DataFrame(rows)


def evaluate(runs, yv, protocol):
    n = len(yv)
    ks = alert_counts(n, protocol['budgets'])
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    boots = [rng.integers(0, n, n) for _ in range(protocol['bootstrap_replicates'])]
    reference = protocol['reference_model']
    budget_rows, disc_rows, matched_rows = [], [], []

    def seed_mean(name, fn, idx=None):
        vals = [fn(yv if idx is None else yv[idx], p if idx is None else p[idx]) for p in runs[name]]
        return float(np.mean(vals)), float(np.std(vals))

    def ci(samples):
        return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))

    for label, c in TARGETS.items():
        # Discrimination: threshold-free ranking quality.
        for name in runs:
            for metric, f in [('auroc', roc_auc_score), ('auprc', average_precision_score)]:
                fn = lambda yy, p, f=f: f((yy == c).astype(int), p[:, c])
                point, sd = seed_mean(name, fn)
                lo, hi = ci([seed_mean(name, fn, i)[0] for i in boots])
                disc_rows.append({'target': label, 'model': name, 'metric': metric, 'value': point,
                                  'seed_sd': sd, 'ci_low': lo, 'ci_high': hi, 'seeds': len(runs[name]),
                                  'prevalence': float((yv == c).mean())})
        # Fixed alert budgets, with paired bootstrap difference against the reference model.
        for b, k in ks.items():
            for name in runs:
                rows = {}
                for metric in ('recall', 'ppv'):
                    fn = lambda yy, p, m=metric: budget_metrics((yy == c).astype(int), p[:, c], k)[m]
                    point, sd = seed_mean(name, fn)
                    samples = [seed_mean(name, fn, i)[0] for i in boots]
                    ref = [seed_mean(reference, fn, i)[0] for i in boots]
                    diff = np.array(samples) - np.array(ref)
                    rows[metric] = (point, sd, *ci(samples), *ci(diff))
                r, p = rows['recall'], rows['ppv']
                budget_rows.append({'target': label, 'model': name, 'budget': b, 'alerts': k,
                    'positives': int((yv == c).sum()), 'recall': r[0], 'recall_seed_sd': r[1],
                    'recall_ci_low': r[2], 'recall_ci_high': r[3],
                    'recall_diff_vs_ref_ci_low': r[4], 'recall_diff_vs_ref_ci_high': r[5],
                    'ppv': p[0], 'ppv_seed_sd': p[1], 'ppv_ci_low': p[2], 'ppv_ci_high': p[3]})
        # Matched operating point: weighted model at argmax vs its unweighted twin at the same alert count.
        for spec in protocol['models']:
            twin = spec.get('unweighted_twin')
            if not twin:
                continue
            name = spec['name']
            per_seed = []
            for pw, pu in zip(runs[name], runs[twin] if len(runs[twin]) == len(runs[name])
                              else runs[twin] * len(runs[name])):
                k = int((pw.argmax(1) == c).sum())
                if k == 0:
                    continue
                per_seed.append((k, ((pw.argmax(1) == c) & (yv == c)).sum(), top_k_hits((yv == c).astype(int), pu[:, c], k)))
            if not per_seed:
                matched_rows.append({'target': label, 'weighted_model': name, 'unweighted_model': twin,
                                     'alerts': 0, 'note': 'weighted model raises no argmax alerts'})
                continue
            def diff_on(idx):
                yy = yv[idx]; out = []
                pairs = zip(runs[name], runs[twin] if len(runs[twin]) == len(runs[name]) else runs[twin] * len(runs[name]))
                for pw, pu in pairs:
                    pw, pu = pw[idx], pu[idx]
                    k = int((pw.argmax(1) == c).sum())
                    if k == 0:
                        continue
                    pos = max(1, int((yy == c).sum()))
                    wt = ((pw.argmax(1) == c) & (yy == c)).sum() / pos
                    ut = top_k_hits((yy == c).astype(int), pu[:, c], k) / pos
                    out.append(wt - ut)
                return float(np.mean(out))
            positives = int((yv == c).sum())
            lo, hi = ci([diff_on(i) for i in boots])
            matched_rows.append({'target': label, 'weighted_model': name, 'unweighted_model': twin,
                'alerts': float(np.mean([s[0] for s in per_seed])),
                'weighted_recall': float(np.mean([s[1] for s in per_seed])) / positives,
                'unweighted_recall_same_alerts': float(np.mean([s[2] for s in per_seed])) / positives,
                'diff_ci_low': lo, 'diff_ci_high': hi})
    return (pd.DataFrame(budget_rows), pd.DataFrame(disc_rows), pd.DataFrame(matched_rows),
            argmax_table(runs, yv))


def pr_figure(runs, yv, models, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (label, c) in zip(axes, TARGETS.items()):
        truth = (yv == c).astype(int)
        for name in models:
            precision, recall, _ = precision_recall_curve(truth, runs[name][0][:, c])
            ax.plot(recall, precision, lw=1.4, label=name)
        ax.axhline(truth.mean(), color='grey', ls=':', lw=1, label='prevalence')
        ax.set_title(label.replace('_', ' ') + ' (validation 2021)')
        ax.set_xlabel('recall'); ax.set_ylabel('precision (PPV)'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    protocol = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True); PRIVATE.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / 'data/processed/2020.csv')
    val = pd.read_csv(ROOT / 'data/processed/2021.csv')
    assert set(train.record_id).isdisjoint(val.record_id)
    y, yv = train.label.to_numpy(dtype=int), val.label.to_numpy(dtype=int)
    prep = preprocessor(FEATURES)
    x = prep.fit_transform(train[FEATURES]).astype(np.float32)
    xv = prep.transform(val[FEATURES]).astype(np.float32)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    runs, epochs = train_all(protocol, x, y, xv, yv)
    for name, probs in runs.items():
        np.savez_compressed(PRIVATE / f'{name}_validation.npz', y=yv, p=np.stack(probs))
    budget, disc, matched, argmax = evaluate(runs, yv, protocol)
    budget.to_csv(OUT / 'budget_metrics.csv', index=False)
    disc.to_csv(OUT / 'discrimination.csv', index=False)
    matched.to_csv(OUT / 'matched_operating_point.csv', index=False)
    argmax.to_csv(OUT / 'argmax_operating_point.csv', index=False)
    pr_figure(runs, yv, protocol['figure_models'], OUT / 'pr_curves.png')
    # Reproduction check: seed-230 unweighted MLP must match the frozen baseline AUROCs.
    base = pd.read_csv(ROOT / 'results/baseline_v1/per_class_metrics.csv')
    check = {}
    for label, c in TARGETS.items():
        frozen = base[(base.model == 'mlp') & (base.split == 'validation') & (base['class'] == label)].auroc.item()
        rerun = roc_auc_score((yv == c).astype(int), runs['mlp_ce'][0][:, c])
        check[label] = {'baseline_v1_auroc': frozen, 'rerun_seed230_auroc': rerun}
    meta = {'protocol': protocol, 'mlp_best_epochs': epochs, 'baseline_reproduction': check,
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'validation_is_selection_set': True, 'test_evaluated': False,
            'note': 'Validation early-stops MLPs, so validation estimates are optimistic for MLPs.'}
    (OUT / 'run_metadata.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(check, indent=2))


if __name__ == '__main__':
    main()
