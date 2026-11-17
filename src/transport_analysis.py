"""Why does a MIMIC-trained model lose accuracy at Stanford? (configs/locked_test_amendment_2.json)

A. Site shift, split further (MIMIC -> Stanford, shared-feature models):
     A = metric on MIMIC visits
     B = metric on MIMIC visits re-weighted to Stanford's case mix (domain classifier on shared triage fields)
     C_adj = metric on Stanford visits with the outcome rate re-weighted to B's (only changes AUPRC)
     C = metric on Stanford visits
   case mix = A - B; outcome rate = C_adj - C; same-patient-different-outcome (concept) = B - C_adj.
B. Feature loss, split by feature group (Stanford validation only): Shapley values of prior utilisation and
   comorbidity, from the all-feature, shared-feature and two leave-one-group-out Stanford models.
C. Outcome-rate (label) shift correction without Stanford labels: EM (Saerens et al. 2002) and soft BBSE
   (Lipton et al. 2018) re-estimate class priors from the MIMIC model's Stanford predictions; calibration and
   net benefit before and after.

Aggregate tables only, to results/transport_{split}/. Patient-level bootstrap (MIMIC and Stanford resampled
independently; the domain classifier and priors are fitted once).

  python -m src.transport_analysis --split validation
  python -m src.transport_analysis --split test
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from .mimic_cohort import ROOT
from .bootstrap_ci import PROC, RUNS, TARGETS, Scorer
from .secondary_analysis import calibration, net_benefit, NB_T, pct

SHARED_NUM = ['age', 'temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp']
SHARED_CAT = ['gender', 'arrival_transport', 'acuity', 'arrival_hour_block']
DECOMP_ARMS = ['acuity_only', 'xgb_tabular', 'text', 'fusion']
SHAPLEY_ARMS = ['xgb_tabular', 'tabular', 'xgb_text', 'fusion']
# Stanford feature-group models: which site-specific groups each keeps (pain is absent in MC-MED; dropped with each)
SHAPLEY_RUNS = {('history', 'comorbidity'): 'mcmed_mcmed', (): 'mcmed_core_features_mcmed',
                ('comorbidity',): 'mcmed_drop_history_pain_mcmed', ('history',): 'mcmed_drop_comorbidity_pain_mcmed'}


def visits(cohort, split):
    d = pd.read_csv(PROC / f'{cohort}.csv', usecols=['subject_id', 'label', 'split'] + SHARED_NUM + SHARED_CAT,
                    keep_default_na=False, na_values=[''])
    return d[d.split == split].reset_index(drop=True)


def design(frames):
    x = pd.concat(frames, keys=range(len(frames)))
    cat = pd.get_dummies(x[SHARED_CAT].astype(str), dtype=float)
    m = pd.concat([x[SHARED_NUM].astype(float), cat], axis=1)
    return [m.xs(i) for i in range(len(frames))]


def draws(n_patients, reps, seed):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients).astype(np.uint8)
                     for _ in range(reps)])


def seed_mean(prefix, arm, split):
    z = np.load(PROC / f'{prefix}_{arm}_{split}.npz')
    return z['y'], z['p']


def reps_metric(t, s, w_visit, D, pid, chunk=50):
    """Metric replicates with fixed visit weights w_visit times bootstrap patient counts."""
    sc = Scorer(t, s, 0.05)
    full = sc(w_visit[None])
    out = [sc(D[i:i + chunk][:, pid].astype(float) * w_visit) for i in range(0, len(D), chunk)]
    return {m: (full[m][0], np.concatenate([o[m] for o in out])) for m in ('auroc', 'auprc')}


def em_priors(p, src, iters=1000, tol=1e-9):
    pt = src.copy()
    for _ in range(iters):
        q = p * (pt / src); q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pt).max() < tol:
            pt = new; break
        pt = new
    return pt


def adjust(p, src, tgt):
    q = p * (tgt / np.maximum(src, 1e-12)); return q / q.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    ap.add_argument('--replicates', type=int, default=1000)
    ap.add_argument('--parts', nargs='+', default=['A', 'B', 'C'], choices=['A', 'B', 'C'])
    a = ap.parse_args()
    out = ROOT / 'results' / f'transport_{a.split}'; out.mkdir(parents=True, exist_ok=True)
    meta = {'split': a.split, 'replicates': a.replicates, 'protocol': 'configs/locked_test_amendment_2.json'}

    # ---------- A. case mix / outcome rate / concept ----------
    if 'A' in a.parts:
        decompose(a, out, meta)
    if 'B' in a.parts and a.split == 'validation':
        shapley(a, out)
    if 'C' in a.parts:
        label_shift(a, out)
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2, default=float))
    print(f'wrote {out}')


def decompose(a, out, meta):
    mim, stan = visits('full', a.split), visits('mcmed', a.split)
    mim_v, stan_v = visits('full', 'validation'), visits('mcmed', 'validation')
    xm, xs, xmv, xsv = design([mim, stan, mim_v, stan_v])
    if a.split == 'validation':        # cross-fit: two patient folds, each scored by a classifier fitted on the other
        pm = np.zeros(len(xm)); fm = pd.factorize(mim.subject_id)[0] % 2; fs = pd.factorize(stan.subject_id)[0] % 2
        for f in (0, 1):
            clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, n_jobs=2, random_state=0)
            clf.fit(pd.concat([xm[fm != f], xs[fs != f]]), np.r_[np.zeros((fm != f).sum()), np.ones((fs != f).sum())])
            pm[fm == f] = clf.predict_proba(xm[fm == f])[:, 1]
        dom_auc = None
        prior_ratio = (fs != 0).sum() / max((fm != 0).sum(), 1)
    else:                              # fit on validation sets, apply to test
        clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, n_jobs=2, random_state=0)
        clf.fit(pd.concat([xmv, xsv]), np.r_[np.zeros(len(xmv)), np.ones(len(xsv))])
        pm = clf.predict_proba(xm)[:, 1]; ps_ = clf.predict_proba(xs)[:, 1]
        dom_auc = roc_auc_score(np.r_[np.zeros(len(xm)), np.ones(len(xs))], np.r_[pm, ps_])
        prior_ratio = len(xsv) / len(xmv)
    w = (pm / np.clip(1 - pm, 1e-6, None)) / prior_ratio            # density ratio p_Stanford(x) / p_MIMIC(x)
    w = np.minimum(w, np.quantile(w, 0.99)); w = w / w.mean()
    meta['domain_classifier_auroc_test'] = dom_auc
    meta['importance_weights'] = {'effective_sample_size': float(w.sum() ** 2 / (w ** 2).sum()), 'visits': int(len(w)),
                                  'clipped_at_quantile': 0.99}
    mpid, spid = pd.factorize(mim.subject_id)[0], pd.factorize(stan.subject_id)[0]
    Dm, Ds = draws(mpid.max() + 1, a.replicates, 31), draws(spid.max() + 1, a.replicates, 32)
    rows = []
    for arm in DECOMP_ARMS:
        ym, pmod = seed_mean(RUNS['mimic_internal'][0], arm, a.split)
        ys, psod = seed_mean(RUNS['mimic_to_stanford'][0], arm, a.split)
        assert (ym == mim.label.to_numpy(int)).all() and (ys == stan.label.to_numpy(int)).all()
        pmod, psod = pmod.mean(0), psod.mean(0)
        for tname, (truth, score) in TARGETS.items():
            tm, ts = truth(ym).astype(int), truth(ys).astype(int)
            A = reps_metric(tm, score(pmod), np.ones(len(tm)), Dm, mpid)
            B = reps_metric(tm, score(pmod), w, Dm, mpid)
            prev_B = (w * tm).sum() / w.sum(); prev_C = ts.mean()
            wpos = np.where(ts == 1, prev_B / prev_C, (1 - prev_B) / (1 - prev_C))
            Cadj = reps_metric(ts, score(psod), wpos, Ds, spid)
            C = reps_metric(ts, score(psod), np.ones(len(ts)), Ds, spid)
            for m in ('auroc', 'auprc'):
                parts = {'case_mix': (A[m], B[m]), 'outcome_rate': (Cadj[m], C[m]), 'concept': (B[m], Cadj[m]),
                         'total': (A[m], C[m])}
                row = {'arm': arm, 'target': tname, 'metric': m, 'mimic': A[m][0], 'mimic_reweighted': B[m][0],
                       'stanford_rate_adjusted': Cadj[m][0], 'stanford': C[m][0],
                       'prevalence_mimic': tm.mean(), 'prevalence_mimic_reweighted': prev_B, 'prevalence_stanford': prev_C}
                for k, (x1, x2) in parts.items():   # paired where both sides share a resample, independent otherwise
                    row[k] = x1[0] - x2[0]
                    row[f'{k}_low'], row[f'{k}_high'] = pct(x1[1] - x2[1])
                rows.append(row)
        print(f'A / {arm}: done', flush=True)
    pd.DataFrame(rows).to_csv(out / 'site_shift_decomposition.csv', index=False)

def shapley(a, out):
    if all((PROC / f'{p}_fusion_validation.npz').exists() for p in SHAPLEY_RUNS.values()):
        sv = visits('mcmed', 'validation'); vpid = pd.factorize(sv.subject_id)[0]
        Dv = draws(vpid.max() + 1, a.replicates, 33)
        srows = []
        for arm in SHAPLEY_ARMS:
            vals = {}
            for keep, prefix in SHAPLEY_RUNS.items():
                y, p = seed_mean(prefix, arm, 'validation')
                vals[keep] = (y, p)
            for tname, (truth, score) in TARGETS.items():
                v = {}
                for keep, (y, p) in vals.items():
                    t = truth(y).astype(int)
                    per = [reps_metric(t, score(p[s]), np.ones(len(t)), Dv, vpid) for s in range(p.shape[0])]
                    v[keep] = {m: (np.mean([q[m][0] for q in per]), np.mean([q[m][1] for q in per], 0)) for m in ('auroc', 'auprc')}
                for m in ('auroc', 'auprc'):
                    full, none_ = v[('history', 'comorbidity')][m], v[()][m]
                    h_only, c_only = v[('history',)][m], v[('comorbidity',)][m]
                    for g, alone, other in (('prior utilisation', h_only, c_only), ('comorbidity', c_only, h_only)):
                        est = 0.5 * ((full[0] - other[0]) + (alone[0] - none_[0]))
                        rep = 0.5 * ((full[1] - other[1]) + (alone[1] - none_[1]))
                        lo, hi = pct(rep)
                        srows.append({'arm': arm, 'target': tname, 'metric': m, 'group': g, 'shapley': est,
                                      'ci_low': lo, 'ci_high': hi, 'total_feature_loss': full[0] - none_[0]})
                    inter = full[0] - h_only[0] - c_only[0] + none_[0]
                    srows.append({'arm': arm, 'target': tname, 'metric': m, 'group': 'interaction (not part of Shapley)',
                                  'shapley': inter, 'total_feature_loss': full[0] - none_[0]})
            print(f'B / {arm}: done', flush=True)
        pd.DataFrame(srows).to_csv(out / 'feature_loss_shapley.csv', index=False)

def label_shift(a, out):
    # Binary per target (outcome vs not). Raw estimates are kept unclipped; adjusted probabilities use the
    # estimate clipped to [0.001, 0.999]. Two checks show the estimators work when the label-shift assumption
    # holds: MIMIC validation scored against itself, and MIMIC validation with ICU visits subsampled to 45%.
    def binary(p, tname):
        pos = 1 - p[:, 0] if tname == 'admission_or_transfer' else p[:, 1]
        return np.c_[1 - pos, pos]

    def estimate(pv2, tv, pt2):
        src = np.bincount(tv, minlength=2) / len(tv)
        C = np.stack([pv2[tv == j].mean(0) * src[j] for j in range(2)], 1)
        wb = np.linalg.solve(C, pt2.mean(0))
        return src, {'EM (no Stanford labels)': em_priors(pt2, src)[1], 'BBSE (no Stanford labels)': (wb * src / (wb * src).sum())[1]}

    lrows = []
    for arm in ('acuity_only', 'xgb_tabular', 'fusion'):
        yv, pv = seed_mean(RUNS['mimic_internal'][0], arm, 'validation'); pv = pv.mean(0)
        ys, ps = seed_mean(RUNS['mimic_to_stanford'][0], arm, a.split); ps = ps.mean(0)
        for tname, (truth, _) in TARGETS.items():
            tv, ts = truth(yv).astype(int), truth(ys).astype(int)
            pv2, ps2 = binary(pv, tname), binary(ps, tname)
            # checks
            src, est = estimate(pv2, tv, pv2)
            for mth, r in est.items():
                lrows.append({'arm': arm, 'target': tname, 'setting': 'check: MIMIC, no shift', 'method': mth,
                              'estimated_rate_raw': r, 'true_rate': tv.mean()})
            rng = np.random.default_rng(5); keep = np.ones(len(tv), bool)
            pos_idx = np.flatnonzero(tv == 1); keep[rng.choice(pos_idx, int(len(pos_idx) * 0.55), replace=False)] = False
            _, est = estimate(pv2, tv, pv2[keep])
            for mth, r in est.items():
                lrows.append({'arm': arm, 'target': tname, 'setting': 'check: MIMIC, synthetic outcome-rate shift', 'method': mth,
                              'estimated_rate_raw': r, 'true_rate': tv[keep].mean()})
            # Stanford
            _, est = estimate(pv2, tv, ps2)
            est = {'none': src[1], **est, 'oracle (true Stanford rate)': ts.mean()}
            for mth, r in est.items():
                rc = float(np.clip(r, 0.001, 0.999))
                q = ps2 if mth == 'none' else adjust(ps2, src, np.array([1 - rc, rc]))
                c, _ = calibration(ts, q[:, 1])
                lrows.append({'arm': arm, 'target': tname, 'setting': 'MIMIC -> Stanford', 'method': mth,
                              'estimated_rate_raw': r, 'true_rate': ts.mean(), 'auroc': roc_auc_score(ts, q[:, 1]), **c,
                              'net_benefit': net_benefit(ts, q[:, 1], NB_T[tname])[0]})
        print(f'C / {arm}: done', flush=True)
    pd.DataFrame(lrows).to_csv(out / 'label_shift_correction.csv', index=False)


if __name__ == '__main__':
    main()
