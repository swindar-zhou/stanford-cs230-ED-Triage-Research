"""Patient-level (cluster) bootstrap confidence intervals for the MC-MED / MIMIC runs.

Reads the per-visit probability files that src.mimic_multimodal leaves on the server
(data/mimic_processed/*_{split}.npz, never exported) and the cohort CSVs for patient IDs, and writes
aggregate tables only:

  results/bootstrap_{split}/ci.csv         estimate and 95% CI per run, arm, target, metric
  results/bootstrap_{split}/contrasts.csv  paired differences between arms or runs scored on the same visits

Each replicate resamples patients with replacement; every visit of a drawn patient enters with the patient's
multiplicity. All runs scored on the same visits share the same replicate weights, so differences between
them are paired. The estimate is the mean over seeds of the per-seed metric (as in metrics_*.csv); the CI is
the 2.5-97.5 percentile of that seed-mean across replicates.

  python -m src.bootstrap_ci --split validation
  python -m src.bootstrap_ci --split test --replicates 1000
"""
import argparse, json
import numpy as np
import pandas as pd
from .mimic_cohort import ROOT

PROC = ROOT / 'data' / 'mimic_processed'
ARMS = ['acuity_only', 'text', 'xgb_tabular', 'xgb_keywords', 'tabular', 'xgb_text', 'fusion_bert', 'fusion']
TARGETS = {'admission_or_transfer': (lambda y: y != 0, lambda p: 1 - p[:, 0]),
           'critical_care': (lambda y: y == 1, lambda p: p[:, 1])}
# run name -> (npz prefix, cohort CSV, split column). Runs with the same (cohort, split column) score the same visits.
RUNS = {
    'stanford_patient': ('mcmed_mcmed', 'mcmed', 'split'),
    'stanford_temporal': ('mcmed_temporal_split_mcmed', 'mcmed', 'temporal_split'),
    'stanford_obs_discharge': ('mcmed_obs_discharge_mcmed_obs_discharge', 'mcmed_obs_discharge', 'split'),
    'stanford_obs_exclude': ('mcmed_obs_exclude_mcmed_obs_exclude', 'mcmed_obs_exclude', 'split'),
    'stanford_core_features': ('mcmed_core_features_mcmed', 'mcmed', 'split'),
    'mimic_internal': ('full_external_mcmed_full', 'full', 'split'),
    'mimic_to_stanford': ('full_external_mcmed_mcmed', 'mcmed', 'split'),
}


def contrasts():
    """(label, run A, arm A, run B, arm B): reported as A - B."""
    out = []
    for run in ('stanford_patient', 'stanford_temporal', 'mimic_internal', 'mimic_to_stanford'):
        out += [(f'{run}: fusion - ESI only', run, 'fusion', run, 'acuity_only'),
                (f'{run}: fusion - XGBoost tabular', run, 'fusion', run, 'xgb_tabular'),
                (f'{run}: fusion ClinicalBERT - fusion general BERT', run, 'fusion', run, 'fusion_bert'),
                (f'{run}: XGBoost tabular - ESI only', run, 'xgb_tabular', run, 'acuity_only')]
    for arm in ('acuity_only', 'text', 'xgb_tabular', 'tabular', 'xgb_text', 'fusion'):
        out += [(f'feature loss: {arm}', 'stanford_patient', arm, 'stanford_core_features', arm),
                (f'site shift: {arm}', 'stanford_core_features', arm, 'mimic_to_stanford', arm),
                (f'full gap: {arm}', 'stanford_patient', arm, 'mimic_to_stanford', arm)]
    return out


class Scorer:
    """Weighted AUROC, average precision and recall at a budget, vectorised over replicate weights.

    Scores are sorted once; each replicate only re-weights visits, so ties are handled exactly as in
    sklearn (tied scores form one threshold group)."""

    def __init__(self, truth, score, budget):
        order = np.argsort(-score, kind='stable')
        self.y = truth[order].astype(float)
        s = score[order]
        self.starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]          # descending threshold groups
        self.order, self.budget = order, budget

    def __call__(self, w):                                                   # w: (R, n) weights in visit order
        w = w[:, self.order]
        pos, neg = w * self.y, w * (1 - self.y)
        P, N = pos.sum(1), neg.sum(1)
        pg, ng = np.add.reduceat(pos, self.starts, axis=1), np.add.reduceat(neg, self.starts, axis=1)
        tp, fp = np.cumsum(pg, 1), np.cumsum(ng, 1)
        neg_below = N[:, None] - fp                                         # negatives scored strictly lower
        auroc = (pg * (neg_below + 0.5 * ng)).sum(1) / (P * N)
        with np.errstate(invalid='ignore', divide='ignore'):
            prec = np.where(tp + fp > 0, tp / (tp + fp), 0)
        ap = (pg * prec).sum(1) / P
        cw = np.cumsum(w, 1)
        k = np.round(self.budget * w.sum(1))[:, None]
        frac = np.clip((k - (cw - w)) / np.where(w > 0, w, 1), 0, 1)         # share of each visit inside the budget
        recall = (pos * frac).sum(1) / P
        return {'auroc': auroc, 'auprc': ap, 'recall_at_budget': recall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    ap.add_argument('--replicates', type=int, default=1000)
    ap.add_argument('--budget', type=float, default=0.05)
    ap.add_argument('--chunk', type=int, default=50)
    a = ap.parse_args()
    out_dir = ROOT / 'results' / f'bootstrap_{a.split}'; out_dir.mkdir(parents=True, exist_ok=True)

    visits, draws = {}, {}       # (cohort, split column) -> patient index per visit; replicate patient counts
    cohorts = {}
    reps = {}                    # (run, arm, target, metric) -> (estimate, replicate seed-means)
    for run, (prefix, cohort, col) in RUNS.items():
        files = {arm: PROC / f'{prefix}_{arm}_{a.split}.npz' for arm in ARMS}
        files = {arm: f for arm, f in files.items() if f.exists()}
        if not files:
            print(f'{run}: no {a.split} predictions, skipped'); continue
        key = (cohort, col)
        if key not in visits:
            if cohort not in cohorts:
                cohorts[cohort] = pd.read_csv(PROC / f'{cohort}.csv', usecols=['subject_id', 'label', 'split', 'temporal_split'],
                                              keep_default_na=False, na_values=[''])
            d = cohorts[cohort]
            d = d[d[col] == a.split].reset_index(drop=True)
            pid = pd.factorize(d.subject_id)[0]
            rng = np.random.default_rng(230 + len(visits))                   # fixed per visit set, in RUNS order
            counts = np.stack([np.bincount(rng.integers(0, pid.max() + 1, pid.max() + 1), minlength=pid.max() + 1).astype(np.uint8)
                               for _ in range(a.replicates)])
            visits[key], draws[key] = (pid, d.label.to_numpy(int)), counts
        pid, labels = visits[key]
        for arm, f in files.items():
            z = np.load(f)
            y, p = z['y'], z['p']                                            # p: (seeds, n, 4)
            assert len(y) == len(labels) and (y == labels).all(), f'{f.name}: visit order does not match {cohort}.csv'
            for t, (truth, score) in TARGETS.items():
                tt = truth(y)
                if tt.sum() == 0:
                    continue
                per_seed_est, per_seed_rep = [], []
                for s in range(p.shape[0]):
                    sc = Scorer(tt, score(p[s]), a.budget)
                    full = sc(np.ones((1, len(y))))
                    per_seed_est.append({m: v[0] for m, v in full.items()})
                    chunks = [sc(draws[key][i:i + a.chunk][:, pid].astype(float)) for i in range(0, a.replicates, a.chunk)]
                    per_seed_rep.append({m: np.concatenate([c[m] for c in chunks]) for m in full})
                for m in per_seed_est[0]:
                    reps[(run, arm, t, m)] = (np.mean([e[m] for e in per_seed_est]),
                                              np.mean([r[m] for r in per_seed_rep], axis=0))
            print(f'{run} / {arm}: done', flush=True)

    rows = [{'run': r, 'arm': arm, 'target': t, 'metric': m, 'estimate': est,
             'ci_low': np.nanpercentile(rep, 2.5), 'ci_high': np.nanpercentile(rep, 97.5)}
            for (r, arm, t, m), (est, rep) in reps.items()]
    pd.DataFrame(rows).to_csv(out_dir / 'ci.csv', index=False)
    crows = []
    for label, ra, aa, rb, ab in contrasts():
        for t in TARGETS:
            for m in ('auroc', 'auprc', 'recall_at_budget'):
                if (ra, aa, t, m) in reps and (rb, ab, t, m) in reps:
                    (ea, xa), (eb, xb) = reps[(ra, aa, t, m)], reps[(rb, ab, t, m)]
                    diff = xa - xb
                    crows.append({'contrast': label, 'target': t, 'metric': m, 'difference': ea - eb,
                                  'ci_low': np.nanpercentile(diff, 2.5), 'ci_high': np.nanpercentile(diff, 97.5)})
    pd.DataFrame(crows).to_csv(out_dir / 'contrasts.csv', index=False)
    meta = {'split': a.split, 'replicates': a.replicates, 'budget': a.budget, 'resampling_unit': 'patient (subject_id)',
            'visit_sets': {f'{c}/{col}': {'visits': int(len(v[0])), 'patients': int(v[0].max() + 1)} for (c, col), v in visits.items()}}
    (out_dir / 'bootstrap_metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    main()
