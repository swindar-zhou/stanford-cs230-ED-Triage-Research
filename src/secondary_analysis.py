"""Secondary analyses of the locked predictions (configs/locked_test_amendment_1.json): subgroups,
calibration, recalibration with a little local data, and decision curves.

Reads the per-visit prediction files and cohort CSVs on the server; writes aggregate tables only to
results/secondary_{split}/. Predictions are the 5-seed mean probability. Subgroup rows with fewer than
11 visits, positives or negatives are withheld.

  python -m src.secondary_analysis --split validation   # dry run (recalibration: fit on half the patients)
  python -m src.secondary_analysis --split test
"""
import argparse, json
import numpy as np
import pandas as pd
from .mimic_cohort import ROOT
from .bootstrap_ci import PROC, RUNS, TARGETS, Scorer

USE_RUNS = ['stanford_patient', 'stanford_temporal', 'mimic_internal', 'mimic_to_stanford']
ARMS = ['acuity_only', 'xgb_tabular', 'fusion']
MIN_CELL = 11
DCA_T = {'admission_or_transfer': np.round(np.arange(0.05, 0.801, 0.05), 3),
         'critical_care': np.r_[0.005, 0.01, np.round(np.arange(0.02, 0.301, 0.02), 3)]}
NB_T = {'admission_or_transfer': 0.30, 'critical_care': 0.10}
SIZES = [100, 250, 500, 1000, 2500, 5000, None]          # None = all fitting visits
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def fit_logistic(x, y, offset_only=False, iters=50):
    """Logistic regression of y on x by Newton's method: returns (a, b) for a + b*x, or (a, 1) with x as offset."""
    a, b = 0.0, 1.0
    for _ in range(iters):
        p = sigmoid(a + b * x)
        w = np.maximum(p * (1 - p), 1e-12)
        if offset_only:
            step = np.clip(np.sum(y - p) / np.sum(w), -5, 5)
            a += step
            if abs(step) < 1e-10:
                break
        else:
            g = np.array([np.sum(y - p), np.sum((y - p) * x)])
            H = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]])
            d = np.clip(np.linalg.solve(H + 1e-9 * np.eye(2), g), -5, 5)
            a, b = a + d[0], b + d[1]
            if np.abs(d).max() < 1e-10:
                break
    return a, b


def calibration(t, s):
    order = np.argsort(s, kind='stable')
    bins = np.array_split(order, 10)
    ece = sum(len(b) / len(s) * abs(t[b].mean() - s[b].mean()) for b in bins)
    citl, _ = fit_logistic(logit(s), t, offset_only=True)
    a, slope = fit_logistic(logit(s), t)
    return {'observed': t.mean(), 'mean_predicted': s.mean(), 'calibration_intercept': citl,
            'calibration_slope': slope, 'ece': ece, 'brier': np.mean((s - t) ** 2)}, \
           [{'bin': i + 1, 'n': len(b), 'mean_predicted': s[b].mean(), 'observed': t[b].mean()} for i, b in enumerate(bins)]


def net_benefit(t, s, thr, w=None):
    """Net benefit at threshold thr; w: (R, n) replicate weights or None."""
    w = np.ones((1, len(t))) if w is None else w
    alert = s >= thr
    W = w.sum(1)
    return ((w * (alert & (t == 1))).sum(1) - (w * (alert & (t == 0))).sum(1) * thr / (1 - thr)) / W


def subgroup_masks(d):
    age = pd.cut(d.age, [0, 45, 65, 80, 200], right=False, labels=['18-44', '45-64', '65-79', '80+']).astype(str)
    esi = d.acuity.map(lambda v: str(int(v)) if pd.notna(v) else 'unknown')
    arrival = np.where(d.arrival_transport.astype(str).str.upper().isin(['AMBULANCE', 'HELICOPTER']), 'ambulance or helicopter', 'other')
    time = np.where(d.arrival_hour_block.astype(float) == 0, 'night 00:00-05:59', 'day 06:00-23:59')
    groups = {'age': age, 'sex': d.gender.fillna('unknown').astype(str), 'esi': esi, 'arrival': arrival, 'time': time,
              'race_ethnicity': d.race_ethnicity.fillna('Unknown or declined')}
    if d.payer.notna().any():
        groups['payer'] = d.payer.fillna('Other or not recorded')
    return {(g, str(v)): np.asarray(vals == v) for g, vals in groups.items() for v in pd.unique(np.asarray(vals))}


def load_visits(cohort, col, split):
    d = pd.read_csv(PROC / f'{cohort}.csv', usecols=['stay_id', 'subject_id', 'label', 'split', 'temporal_split', 'age',
                                                     'gender', 'arrival_transport', 'acuity', 'arrival_hour_block'],
                    keep_default_na=False, na_values=[''])
    d = d[d[col] == split].reset_index(drop=True)
    attrs = pd.read_csv(PROC / f'subgroup_attrs_{"mcmed" if cohort.startswith("mcmed") else "full"}.csv')
    n = len(d)
    d = d.merge(attrs, on='stay_id', how='left', validate='many_to_one')
    assert len(d) == n
    return d


def preds(run, arm, split):
    z = np.load(PROC / f'{RUNS[run][0]}_{arm}_{split}.npz')
    return z['y'], z['p'].mean(0)


def draws(pid, reps, seed):
    rng = np.random.default_rng(seed)
    P = pid.max() + 1
    return np.stack([np.bincount(rng.integers(0, P, P), minlength=P).astype(np.uint8) for _ in range(reps)])


def pct(x):
    return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    ap.add_argument('--replicates', type=int, default=1000)
    ap.add_argument('--repeats', type=int, default=50, help='recalibration subsamples per size')
    ap.add_argument('--chunk', type=int, default=50)
    a = ap.parse_args()
    out = ROOT / 'results' / f'secondary_{a.split}'; out.mkdir(parents=True, exist_ok=True)
    sub_rows, cal_rows, rel_rows, dca_rows, recal_rows = [], [], [], [], []
    cache = {}

    for ri, run in enumerate(USE_RUNS):
        _, cohort, col = RUNS[run]
        if not (PROC / f'{RUNS[run][0]}_fusion_{a.split}.npz').exists():
            print(f'{run}: no {a.split} predictions, skipped'); continue
        key = (cohort, col)
        if key not in cache:
            d = load_visits(cohort, col, a.split)
            pid = pd.factorize(d.subject_id)[0]
            cache[key] = (d, pid, draws(pid, a.replicates, 2026 + ri), subgroup_masks(d))
        d, pid, D, masks = cache[key]
        esi_reps = {}
        for arm in ARMS:
            y, p = preds(run, arm, a.split)
            assert len(y) == len(d) and (y == d.label.to_numpy(int)).all(), f'{run}/{arm}: visit order mismatch'
            for tname, (truth, score) in TARGETS.items():
                t, s = truth(y).astype(int), score(p)
                # calibration and reliability
                c, rel = calibration(t, s)
                cal_rows.append({'run': run, 'arm': arm, 'target': tname, **c})
                rel_rows += [{'run': run, 'arm': arm, 'target': tname, **r} for r in rel]
                # decision curves (point estimate and bootstrap CI)
                for thr in DCA_T[tname]:
                    reps = np.concatenate([net_benefit(t, s, thr, D[i:i + a.chunk][:, pid].astype(float))
                                           for i in range(0, a.replicates, a.chunk)])
                    lo, hi = pct(reps)
                    dca_rows.append({'run': run, 'strategy': arm, 'target': tname, 'threshold': thr,
                                     'net_benefit': net_benefit(t, s, thr)[0], 'ci_low': lo, 'ci_high': hi})
                # subgroups: one overall 5% alert threshold for everyone
                k = max(1, int(round(0.05 * len(t))))
                alert = np.zeros(len(t), bool); alert[np.argsort(-s, kind='stable')[:k]] = True
                for (g, v), m in masks.items():
                    n, pos = int(m.sum()), int(t[m].sum())
                    row = {'run': run, 'arm': arm, 'target': tname, 'group': g, 'value': v}
                    if min(n, pos, n - pos) < MIN_CELL:
                        sub_rows.append({**row, 'withheld': True}); continue
                    sc = Scorer(t[m], s[m], 0.05)
                    full = sc(np.ones((1, n)))
                    ch = [sc(D[i:i + a.chunk][:, pid[m]].astype(float)) for i in range(0, a.replicates, a.chunk)]
                    au = np.concatenate([c_['auroc'] for c_ in ch]); ap_ = np.concatenate([c_['auprc'] for c_ in ch])
                    W = D[:, pid[m]].astype(float)
                    rec = (W * (alert[m] & (t[m] == 1))).sum(1) / np.maximum((W * t[m]).sum(1), 1e-12)
                    row.update({'withheld': False, 'visits': n, 'positives': pos, 'prevalence': pos / n,
                                'auroc': full['auroc'][0], 'auroc_low': pct(au)[0], 'auroc_high': pct(au)[1],
                                'auprc': full['auprc'][0], 'auprc_low': pct(ap_)[0], 'auprc_high': pct(ap_)[1],
                                'alert_rate': alert[m].mean(), 'recall_overall_threshold': alert[m & (t == 1)].sum() / pos,
                                'recall_low': pct(rec)[0], 'recall_high': pct(rec)[1]})
                    if arm == 'acuity_only':
                        esi_reps[(tname, g, v)] = (full['auroc'][0], au)
                    elif (tname, g, v) in esi_reps:
                        e0, er = esi_reps[(tname, g, v)]
                        diff = au - er
                        row.update({'auroc_minus_esi': full['auroc'][0] - e0, 'diff_low': pct(diff)[0], 'diff_high': pct(diff)[1]})
                    sub_rows.append(row)
            print(f'{run} / {arm}: done', flush=True)

        # Stanford visits: MIMIC model, raw and Platt-recalibrated on Stanford validation, in the decision curves
        if run == 'mimic_to_stanford':
            for arm in ('xgb_tabular', 'fusion'):
                y_e, p_e = preds(run, arm, a.split)
                y_f, p_f = preds(run, arm, 'validation')
                fit_vis = load_visits('mcmed', 'split', 'validation')
                fpid = pd.factorize(fit_vis.subject_id)[0]
                if a.split == 'validation':          # dry run: fit on half the patients, evaluate on the other half
                    half = np.random.default_rng(7).permutation(fpid.max() + 1) < (fpid.max() + 1) // 2
                    fit_idx, ev_idx = np.flatnonzero(half[fpid]), np.flatnonzero(~half[fpid])
                else:
                    fit_idx, ev_idx = np.arange(len(y_f)), np.arange(len(y_e))
                for tname, (truth, score) in TARGETS.items():
                    tf, sf = truth(y_f).astype(int)[fit_idx], score(p_f)[fit_idx]
                    te, se = truth(y_e).astype(int)[ev_idx], score(p_e)[ev_idx]
                    native = score(preds('stanford_patient', arm, a.split)[1])[ev_idx]
                    for name, s_ in (('native Stanford model', native), ('MIMIC model, no recalibration', se)):
                        c, _ = calibration(te, s_)
                        recal_rows.append({'arm': arm, 'target': tname, 'method': name, 'fit_visits': 0, 'repeats': 1,
                                           **{f'{k}_median': v for k, v in c.items()},
                                           'net_benefit_median': net_benefit(te, s_, NB_T[tname])[0]})
                    fpat = fpid[fit_idx]
                    rng = np.random.default_rng(11)
                    for size in SIZES:
                        for method in ('intercept', 'platt'):
                            res, skipped = [], 0
                            for r in range(a.repeats if size else 1):
                                if size:
                                    order = rng.permutation(np.unique(fpat))
                                    cum = np.cumsum(np.bincount(fpat)[order])
                                    chosen = order[:np.searchsorted(cum, size) + 1]
                                    sel = np.isin(fpat, chosen)
                                else:
                                    sel = np.ones(len(fpat), bool)
                                if tf[sel].min() == tf[sel].max():
                                    skipped += 1; continue
                                aa, bb = fit_logistic(logit(sf[sel]), tf[sel], offset_only=(method == 'intercept'))
                                s_new = sigmoid(aa + bb * logit(se))
                                c, _ = calibration(te, s_new)
                                res.append({**c, 'net_benefit': net_benefit(te, s_new, NB_T[tname])[0]})
                            if not res:
                                continue
                            r_ = pd.DataFrame(res)
                            row = {'arm': arm, 'target': tname, 'method': method, 'fit_visits': size or int(len(fpat)),
                                   'repeats': len(res), 'skipped_no_positives': skipped}
                            for k in r_.columns:
                                row[f'{k}_median'] = r_[k].median()
                                row[f'{k}_p25'], row[f'{k}_p75'] = r_[k].quantile(.25), r_[k].quantile(.75)
                            recal_rows.append(row)
                    # decision-curve strategy: Platt on all fitting visits (only on the evaluated Stanford set)
                    if a.split == 'test':
                        aa, bb = fit_logistic(logit(sf), tf)
                        s_new = sigmoid(aa + bb * logit(se))
                        t_all = te
                        for thr in DCA_T[tname]:
                            reps = np.concatenate([net_benefit(t_all, s_new, thr, D[i:i + a.chunk][:, pid].astype(float))
                                                   for i in range(0, a.replicates, a.chunk)])
                            lo, hi = pct(reps)
                            dca_rows.append({'run': run, 'strategy': f'{arm}_platt_recalibrated', 'target': tname,
                                             'threshold': thr, 'net_benefit': net_benefit(t_all, s_new, thr)[0],
                                             'ci_low': lo, 'ci_high': hi})
                print(f'recalibration / {arm}: done', flush=True)

        # treat-all reference
        y0 = d.label.to_numpy(int)
        for tname, (truth, _) in TARGETS.items():
            prev = truth(y0).mean()
            for thr in DCA_T[tname]:
                dca_rows.append({'run': run, 'strategy': 'treat_all', 'target': tname, 'threshold': thr,
                                 'net_benefit': prev - (1 - prev) * thr / (1 - thr)})

    for name, rows in [('subgroups', sub_rows), ('calibration', cal_rows), ('reliability', rel_rows),
                       ('decision_curves', dca_rows), ('recalibration', recal_rows)]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
    (out / 'metadata.json').write_text(json.dumps({'split': a.split, 'replicates': a.replicates, 'repeats': a.repeats,
                                                   'protocol': 'configs/locked_test_amendment_1.json',
                                                   'min_cell': MIN_CELL}, indent=2))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
