"""Three-panel summary figure for the milestone (validation 2021 only)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_cohort import ROOT

FIG = ROOT / 'reports' / 'figures'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 200})


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    # (a) recall vs alert budget, critical care: unweighted MLP never alerts under argmax but ranks well.
    ax = axes[0]
    for name, color, ls in (('mlp_ce', '#7B4FB3', '-'), ('lr_ce', '#2E5EAA', '-'), ('mlp_w1.0', '#C0392B', '--')):
        d = np.load(ROOT / f'data/budget_v1/{name}_validation.npz'); y = d['y']
        budgets = np.linspace(.002, .2, 80); ks = np.maximum(1, np.round(budgets * len(y)).astype(int))
        curves = []
        for p in d['p']:
            hits = np.cumsum((y == 3)[np.argsort(-p[:, 3], kind='stable')]); curves.append(hits[ks - 1] / (y == 3).sum())
        label = {'mlp_ce': 'MLP, CE (0 argmax alerts)', 'lr_ce': 'LR, CE', 'mlp_w1.0': 'MLP, class-weighted CE'}[name]
        ax.plot(100 * budgets, 100 * np.mean(curves, 0), ls, color=color, lw=1.5, label=label)
    ax.plot([0, 20], [0, 20], ':', color='grey', lw=1, label='random')
    ax.axvline(5, color='#ddd', lw=.8, zorder=0)
    ax.set_xlabel('alerts (% of all visits)'); ax.set_ylabel('% of transfers flagged')
    ax.set_title('(a) Transfer recall vs alert budget'); ax.legend(fontsize=6.5)
    # (b) unseen hospitals: medical transfer vs critical care AUPRC, grouped vs random CV (XGBoost, 2021).
    ax = axes[1]
    cv = pd.read_csv(ROOT / 'results/rigor_v1/cv_grouped_vs_random.csv')
    cv = cv[(cv.year == 2021) & (cv.model == 'xgboost') & (cv.metric == 'auprc')]
    xs, labels = [], []
    for i, t in enumerate(['critical_care', 'medical_transfer']):
        for j, fs in enumerate(['patient', 'patient+hospital']):
            x = i * 2.6 + j
            r = cv[(cv.target == t) & (cv.feature_set == fs) & (cv.scheme == 'visit_random')].value.item()
            g = cv[(cv.target == t) & (cv.feature_set == fs) & (cv.scheme == 'hospital_grouped')].value.item()
            c = '#E07A2F' if fs == 'patient+hospital' else '#7B4FB3'
            ax.bar(x - .2, r, .4, color=c, alpha=.35, label='random visit folds' if x == 0 else None)
            ax.bar(x + .2, g, .4, color=c, label='unseen-hospital folds' if x == 0 else None)
            ax.text(x + .2, g + .004, f'{g:.2f}', ha='center', fontsize=6.5)
            xs.append(x); labels.append(('critical' if t == 'critical_care' else 'medical tr.') + ('\npatient' if fs == 'patient' else '\n+hospital'))
    ax.set_xticks(xs, labels, fontsize=6.5); ax.set_ylabel('AUPRC (5-fold, XGBoost, 2021)')
    ax.set_title('(b) Hospital features on unseen hospitals'); ax.legend(fontsize=6.5)
    # (c) merged transfer label: share of each subtype caught at 5%.
    ax = axes[2]
    cur = pd.read_csv(ROOT / 'results/transfer_types_v1/current_model_by_subtype.csv')
    for i, model in enumerate(['LR base', 'XGBoost patient+hospital']):
        for j, (sub, color) in enumerate((('psych', '#7B4FB3'), ('medical', '#C0392B'))):
            v = 100 * cur[(cur.model == model) & (cur.subtype == sub)].share_caught_at_5pct.item()
            ax.bar(i + (j - .5) * .38, v, .38, color=color,
                   label=('psychiatric transfer' if sub == 'psych' else 'medical transfer') if i == 0 else None)
            ax.text(i + (j - .5) * .38, v + 1, f'{v:.0f}%', ha='center', fontsize=7)
    ax.set_xticks([0, 1], ['LR, base features', 'XGBoost, patient+hospital']); ax.set_ylim(0, 75)
    ax.set_ylabel('% of subtype caught (top 5% by P(transfer))')
    ax.set_title('(c) The merged transfer label'); ax.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(FIG / 'milestone_summary.png'); plt.close(fig)


if __name__ == '__main__':
    main()
