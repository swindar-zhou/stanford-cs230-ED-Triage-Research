"""Figures for the alert-budget study (validation 2021 only). Writes reports/figures/budget_*.png."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from .build_cohort import ROOT, CLASSES
from .budget_eval import TARGETS, PRIVATE

IN = ROOT / 'results' / 'budget_v1'
FIG = ROOT / 'reports' / 'figures'
SHORT = ['discharge', 'critical care', 'other inpatient', 'transfer']
COLORS = {'lr_ce': '#2E5EAA', 'xgb_ce': '#2A9D8F', 'mlp_ce': '#7B4FB3',
          'lr_w0.5': '#8FB3E8', 'lr_w1.0': '#E07A2F', 'mlp_w0.5': '#C3A6E6', 'mlp_w1.0': '#C0392B'}
SEQ = LinearSegmentedColormap.from_list('seq', ['#F7F5FB', '#C9B8E8', '#7B4FB3', '#2E1342'])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 160})


def load():
    runs = {}
    for path in sorted(PRIVATE.glob('*_validation.npz')):
        data = np.load(path)
        runs[path.name.replace('_validation.npz', '')] = data['p']
        y = data['y']
    order = [m for m in COLORS if m in runs]
    return {m: runs[m] for m in order}, y


def recall_curve(truth, score, ks):
    hits = np.cumsum(truth[np.argsort(-score, kind='stable')])
    return hits[ks - 1] / truth.sum()


def fig_budget_curves(runs, y):
    """Recall as a function of alert budget, with seed range shaded."""
    n = len(y); budgets = np.linspace(0.002, 0.20, 100); ks = np.maximum(1, np.round(budgets * n).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (label, c) in zip(axes, TARGETS.items()):
        truth = (y == c).astype(int)
        for m, probs in runs.items():
            curves = np.array([recall_curve(truth, p[:, c], ks) for p in probs])
            ls = '--' if '_w' in m else '-'
            ax.plot(100 * budgets, 100 * curves.mean(0), ls, color=COLORS[m], lw=1.6, label=m)
            if len(curves) > 1:
                ax.fill_between(100 * budgets, 100 * curves.min(0), 100 * curves.max(0), color=COLORS[m], alpha=.15)
        ax.plot(100 * budgets, 100 * budgets, ':', color='grey', lw=1, label='random')
        for b in (1, 2, 5, 10):
            ax.axvline(b, color='#ddd', lw=.8, zorder=0)
        ax.set_title(f'{label.replace("_", " ")}: recall vs alert budget')
        ax.set_xlabel('alerts as % of all ED visits'); ax.set_ylabel('% of true cases flagged'); ax.set_ylim(0, 100)
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / 'budget_recall_curves.png'); plt.close(fig)


def fig_budget_heatmap():
    """Model x budget heatmap of recall, annotated with recall and PPV."""
    b = pd.read_csv(IN / 'budget_metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, label in zip(axes, TARGETS):
        d = b[b.target == label]
        models = list(dict.fromkeys(d.model)); budgets = sorted(d.budget.unique())
        grid = np.array([[d[(d.model == m) & (d.budget == x)].recall.item() for x in budgets] for m in models])
        ppv = np.array([[d[(d.model == m) & (d.budget == x)].ppv.item() for x in budgets] for m in models])
        im = ax.imshow(100 * grid, cmap=SEQ, vmin=0, vmax=100, aspect='auto')
        for i in range(len(models)):
            for j in range(len(budgets)):
                ax.text(j, i, f'{100 * grid[i, j]:.0f}%\nPPV {100 * ppv[i, j]:.0f}%', ha='center', va='center',
                        fontsize=7, color='white' if grid[i, j] > .5 else '#2E1342')
        ax.set_xticks(range(len(budgets)), [f'{100 * x:g}%' for x in budgets])
        ax.set_yticks(range(len(models)), models if ax is axes[0] else []); ax.set_xlabel('alert budget (% of visits)')
        ax.set_title(f'{label.replace("_", " ")}: recall at budget')
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=.8, label='recall (%)')
    fig.savefig(FIG / 'budget_heatmap.png', bbox_inches='tight'); plt.close(fig)


def fig_confusion(runs, y):
    """Row-normalised argmax confusion matrices: where does each true class end up?"""
    models = [m for m in ('lr_ce', 'mlp_ce', 'lr_w1.0', 'mlp_w1.0') if m in runs]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.4))
    for ax, m in zip(axes, models):
        pred = runs[m][0].argmax(1)
        cm = np.array([[((y == t) & (pred == p)).sum() for p in range(4)] for t in range(4)], dtype=float)
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{100 * norm[i, j]:.0f}%\n({int(cm[i, j])})', ha='center', va='center', fontsize=6.5,
                        color='white' if norm[i, j] > .5 else '#2E1342')
        ax.set_xticks(range(4), SHORT, rotation=35, ha='right'); ax.set_yticks(range(4), SHORT if ax is axes[0] else [])
        ax.set_title(m); ax.set_xlabel('predicted (argmax)')
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel('true destination')
    fig.suptitle('Argmax confusion, row-normalised (validation 2021)', fontweight='bold')
    fig.tight_layout(); fig.savefig(FIG / 'budget_confusion.png', bbox_inches='tight'); plt.close(fig)


def fig_scores(runs, y):
    """Why argmax never picks the rare class: its probability never beats P(discharge)."""
    p = runs['mlp_ce'][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (label, c) in zip(axes, TARGETS.items()):
        nice = label.replace('_', ' ')
        bins = np.linspace(0, 1, 51)
        ax.hist(p[y != c, c], bins=bins, density=True, histtype='stepfilled', alpha=.35, color='#9AA5B1', label='other visits')
        ax.hist(p[y == c, c], bins=bins, density=True, histtype='step', lw=2, color=COLORS['mlp_ce'], label=f'true {nice}')
        ax.hist(p[y == c, 0], bins=bins, density=True, histtype='step', lw=1.5, ls='--', color='#2A9D8F',
                label=f'P(discharge) for true {nice}')
        k = int(round(.05 * len(y))); cut = np.sort(p[:, c])[::-1][k - 1]
        ax.axvline(cut, color='#E07A2F', lw=1.5, label=f'5% budget threshold ({cut:.2f})')
        ax.annotate(f'max P({nice}) over all visits = {p[:, c].max():.2f}\nargmax needs it to beat every other class',
                    xy=(p[:, c].max(), 0.5), xytext=(.42, 3), fontsize=7, arrowprops=dict(arrowstyle='->', color='grey'))
        ax.set_yscale('log'); ax.set_xlabel('unweighted MLP probability'); ax.set_ylabel('density (log)')
        ax.set_title(f'{nice}: argmax selects it for {100 * (p.argmax(1) == c).mean():.0f}% of visits')
        ax.legend(fontsize=6.5, loc='upper right')
    fig.tight_layout(); fig.savefig(FIG / 'budget_score_distributions.png'); plt.close(fig)


def fig_rank_agreement(runs):
    """Spearman correlation of each model's P(class) ranking: does weighting change the ranking?"""
    models = list(runs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (label, c) in zip(axes, TARGETS.items()):
        mat = np.array([[spearmanr(runs[a][0][:, c], runs[b][0][:, c]).statistic for b in models] for a in models])
        im = ax.imshow(mat, cmap=SEQ, vmin=.5, vmax=1)
        for i in range(len(models)):
            for j in range(len(models)):
                ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if mat[i, j] > .85 else '#2E1342')
        ax.set_xticks(range(len(models)), models, rotation=40, ha='right')
        ax.set_yticks(range(len(models)), models if ax is axes[0] else [])
        ax.set_title(f'{label.replace("_", " ")}\nrank correlation of P(class)'); ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=.8, label='Spearman ρ')
    fig.savefig(FIG / 'budget_rank_agreement.png', bbox_inches='tight'); plt.close(fig)


def fig_matched():
    """Forest plot: weighted model at its argmax vs unweighted twin with the same number of alerts."""
    m = pd.read_csv(IN / 'matched_operating_point.csv').dropna(subset=['weighted_recall'])
    m = m.iloc[::-1].reset_index(drop=True)
    diff = 100 * (m.weighted_recall - m.unweighted_recall_same_alerts)
    fig, ax = plt.subplots(figsize=(7, .45 * len(m) + 1.2))
    for i, r in m.iterrows():
        color = '#C0392B' if r.target == 'hospital_transfer' else '#2E5EAA'
        ax.errorbar(diff[i], i, xerr=[[diff[i] - 100 * r.diff_ci_low], [100 * r.diff_ci_high - diff[i]]],
                    fmt='o', color=color, capsize=3)
    ax.axvline(0, color='grey', lw=1)
    ax.set_yticks(range(len(m)), [f'{r.target.replace("_", " ")}: {r.weighted_model} ({r.alerts:.0f} alerts)'
                                  for r in m.itertuples()])
    ax.set_xlabel('recall difference (points, 95% CI)\nweighted (argmax) − unweighted (same alert count)')
    ax.set_title('Does class weighting beat lowering the threshold?')
    ax.text(.99, .01, '← weighting worse   |   weighting better →', transform=ax.transAxes, ha='right', fontsize=7, color='grey')
    fig.tight_layout(); fig.savefig(FIG / 'budget_matched_forest.png', bbox_inches='tight'); plt.close(fig)


def fig_seeds():
    """Seed variability of AUPRC (MLP and XGBoost), with bootstrap CI of the seed mean."""
    d = pd.read_csv(IN / 'discrimination.csv'); d = d[d.metric == 'auprc']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, label in zip(axes, TARGETS):
        s = d[d.target == label].reset_index(drop=True)
        for i, r in s.iterrows():
            ax.errorbar(i, r.value, yerr=[[r.value - r.ci_low], [r.ci_high - r.value]], fmt='o',
                        color=COLORS.get(r.model, 'k'), capsize=3)
        ax.axhline(s.prevalence.iloc[0], ls=':', color='grey', label='prevalence (random)')
        ax.set_xticks(range(len(s)), s.model, rotation=30, ha='right'); ax.set_ylabel('AUPRC')
        ax.set_title(f'{label.replace("_", " ")}: AUPRC with 95% bootstrap CI'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / 'budget_auprc_ci.png'); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs, y = load()
    fig_budget_curves(runs, y); fig_confusion(runs, y); fig_scores(runs, y); fig_rank_agreement(runs)
    fig_budget_heatmap(); fig_matched(); fig_seeds()
    print(json.dumps(sorted(p.name for p in FIG.glob('budget_*.png'))))


if __name__ == '__main__':
    main()
