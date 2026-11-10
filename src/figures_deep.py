"""Figures and tables for section 3 (neural models). Validation 2021 only."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_cohort import ROOT
from .feature_eval import TARGETS
from .deep_eval import calibration

IN = ROOT / 'results' / 'deep_v1'
PRIVATE = ROOT / 'data' / 'deep_v1'
REF = ROOT / 'data' / 'features_v1'
FIG = ROOT / 'reports' / 'figures'
INK, MUTED = '#2E1342', '#6B6478'
NAMES = {'xgboost': 'XGBoost (ref)', 'onehot_mlp': 'one-hot MLP (ref)', 'no_reasons': 'no reason codes',
         'flat_emb': 'flat embedding', 'hier_emb': 'hierarchical emb.', 'hier_emb_factorized': 'hier. + factorised head',
         'hier_emb_weighted': 'hier. + weighted CE', 'hier_emb_focal': 'hier. + focal loss'}
COLORS = {'xgboost': '#2A9D8F', 'onehot_mlp': '#9AA5B1', 'no_reasons': '#C9C3D6', 'flat_emb': '#C9B8E8',
          'hier_emb': '#7B4FB3', 'hier_emb_factorized': '#2E1342', 'hier_emb_weighted': '#E07A2F',
          'hier_emb_focal': '#C0392B'}
TNAMES = {'critical_care': 'Critical care', 'hospital_transfer': 'Hospital transfer',
          'admission_or_transfer': 'Admission or transfer'}
MODULES = {1: 'Symptom', 2: 'Disease', 3: 'Diagnostic / screening', 4: 'Treatment', 5: 'Injury / adverse effect',
           6: 'Test result', 7: 'Administrative', 8: 'Uncodable / other'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 160})


def val(m, model, t, metric):
    r = m[(m.model == model) & (m.target == t) & (m.metric == metric)]
    return r.value.item(), r.seed_sd.item()


def fig_results(m):
    models = list(NAMES)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharey=True)
    for col, t in enumerate(TNAMES):
        for row, metric in enumerate(['auprc', 'recall_at_budget']):
            ax = axes[row, col]
            for i, mo in enumerate(models):
                v, sd = val(m, mo, t, metric)
                scale = 100 if metric == 'recall_at_budget' else 1
                ax.errorbar(v * scale, i, xerr=sd * scale, fmt='o', color=COLORS[mo], ms=6, capsize=2)
            ref = val(m, 'xgboost', t, metric)[0] * (100 if metric == 'recall_at_budget' else 1)
            ax.axvline(ref, color=COLORS['xgboost'], ls=':', lw=1)
            ax.set_yticks(range(len(models)), [NAMES[x] for x in models]); ax.invert_yaxis()
            ax.set_xlabel('AUPRC' if metric == 'auprc' else 'recall at 5% budget (%)')
            if row == 0:
                ax.set_title(TNAMES[t])
    fig.suptitle('Neural variants vs references (mean ± seed SD; dotted line = XGBoost)', fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'deep_results.png'); plt.close(fig)


def fig_forest(c):
    labels = {('hier_emb', 'onehot_mlp'): 'hier. emb. vs one-hot MLP', ('hier_emb', 'xgboost'): 'hier. emb. vs XGBoost',
              ('hier_emb', 'no_reasons'): 'reason codes vs none', ('hier_emb', 'flat_emb'): 'hierarchy vs flat',
              ('hier_emb_factorized', 'hier_emb'): 'factorised vs softmax head',
              ('hier_emb_weighted', 'hier_emb'): 'weighted CE vs CE', ('hier_emb_focal', 'hier_emb'): 'focal vs CE'}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, t in zip(axes, TNAMES):
        d = c[(c.target == t) & (c.metric == 'recall_at_budget')].reset_index(drop=True)
        for i, r in d.iterrows():
            sig = r.ci_low > 0 or r.ci_high < 0
            color = ('#2A9D8F' if r.difference > 0 else '#C0392B') if sig else '#9AA5B1'
            ax.errorbar(100 * r.difference, i, xerr=[[100 * (r.difference - r.ci_low)], [100 * (r.ci_high - r.difference)]],
                        fmt='o', color=color, capsize=3)
        ax.axvline(0, color='grey', lw=1)
        ax.set_yticks(range(len(d)), [labels[(a, b)] for a, b in zip(d.model, d.reference)]); ax.invert_yaxis()
        ax.set_title(TNAMES[t]); ax.set_xlabel('Δ recall at 5% budget (points, 95% CI)')
    fig.suptitle('Which design choices matter? (green/red = CI excludes 0)', fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'deep_forest.png'); plt.close(fig)


def fig_calibration(m):
    """Reliability for transfer probability, CE vs weighted vs focal (all seeds pooled)."""
    names = ['hier_emb', 'hier_emb_weighted', 'hier_emb_focal']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (t, c) in zip(axes, [('critical_care', 1), ('hospital_transfer', 3)]):
        for n in names:
            d = np.load(PRIVATE / f'{n}.npz'); y = d['y']
            p = np.concatenate([q[:, c] for q in d['p']]); truth = np.tile(y == c, len(d['p']))
            edges = np.quantile(p, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(edges, p, 'right') - 1, 0, 9)
            xs = [p[idx == b].mean() for b in range(10)]; ys = [truth[idx == b].mean() for b in range(10)]
            ece = val(m, n, t, 'ece')[0]
            ax.plot(xs, ys, 'o-', color=COLORS[n], label=f'{NAMES[n]} (ECE {ece:.3f})')
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], ':', color='grey', label='perfect calibration')
        ax.set_xlabel('mean predicted probability (decile bins)'); ax.set_ylabel('observed rate')
        ax.set_title(f'{TNAMES[t]}: reliability'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / 'deep_calibration.png'); plt.close(fig)


def fig_embedding():
    e = pd.read_csv(IN / 'rfv_embedding_pca.csv')
    fig, ax = plt.subplots(figsize=(9, 6.4))
    cmap = plt.get_cmap('tab10')
    for j, (mod, g) in enumerate(e.groupby('module')):
        ax.scatter(g.pc1, g.pc2, s=12 + 60 * np.sqrt(g['count'] / e['count'].max()), color=cmap(j), alpha=.75,
                   label=f'{MODULES.get(mod, mod)} ({len(g)})', edgecolor='white', lw=.4)
    for _, r in e.nlargest(22, 'count').iterrows():
        ax.annotate(r.label[:28], (r.pc1, r.pc2), fontsize=6.5, color=INK, xytext=(3, 2), textcoords='offset points')
    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2')
    ax.set_title(f'Learned reason-for-visit embeddings ({len(e)} codes seen ≥30 times; PCA of 16-d vectors)', color=INK)
    ax.legend(title='RFV module', fontsize=7, title_fontsize=8, loc='best')
    fig.tight_layout(); fig.savefig(FIG / 'deep_embedding_map.png'); plt.close(fig)


def fig_effects():
    e = pd.read_csv(IN / 'rfv_effects.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (col, rate, title, color) in zip(axes, [
            ('model_p_transfer', 'train_rate_transfer', 'Hospital transfer', '#C0392B'),
            ('model_p_critical', 'train_rate_critical', 'Critical care', '#2E5EAA')]):
        d = e.nlargest(14, col).iloc[::-1]
        ax.barh(range(len(d)), 100 * d[col], color=color, alpha=.75, label='model: mean P if this were the reason')
        ax.scatter(100 * d[rate], range(len(d)), color=INK, s=14, zorder=3, label='observed rate in 2020 training')
        ax.set_yticks(range(len(d)), [f'{l[:34]} (n={n})' for l, n in zip(d.label, d.train_count)])
        overall = 100 * e[col].median()
        ax.axvline(overall, color='grey', ls=':', lw=1, label='median over common reasons')
        ax.set_xlabel('%'); ax.set_title(title); ax.legend(fontsize=7, loc='lower right')
    fig.suptitle('What the network learned about first reason for visit (counterfactual: same patients, reason swapped)',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'deep_reason_effects.png', bbox_inches='tight'); plt.close(fig)


def fig_curves():
    h = pd.read_csv(IN / 'training_curves.csv'); h = h[h.seed == h.seed.min()]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for n, g in h.groupby('model', sort=False):
        ax.plot(g.epoch, g.validation_nll, color=COLORS[n], label=NAMES[n], lw=1.5)
        best = g.validation_nll.idxmin(); ax.scatter(g.epoch[best], g.validation_nll[best], color=COLORS[n], s=18)
    ax.set_xlabel('epoch'); ax.set_ylabel('validation NLL (unweighted)'); ax.legend(fontsize=7)
    ax.set_title('Training curves, seed 230 (dot = checkpoint kept)', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'deep_training_curves.png'); plt.close(fig)


def tables(m, c):
    meta = json.loads((IN / 'run_metadata.json').read_text())
    out = ['# Neural model tables (validation 2021)', '',
           'Generated by `python -m src.figures_deep` from `results/deep_v1`. Means ± seed SD over 5 seeds. '
           'References are the section 2 patient+hospital one-hot MLP and XGBoost. Budget: top 5% (596 alerts). '
           f'Dense inputs: {meta["dense_dims"]} dims; RFV vocab sizes: {meta["vocab_sizes"]}; '
           f'parameters (hier_emb): {meta["parameters"]["hier_emb"]:,}.', '']
    for t, tn in TNAMES.items():
        out += [f'## {tn}', '', '| model | AUROC | AUPRC | recall @5% | PPV @5% | Brier | ECE |', '|---|---:|---:|---:|---:|---:|---:|']
        for mo in NAMES:
            v = {k: val(m, mo, t, k) for k in ('auroc', 'auprc', 'recall_at_budget', 'ppv_at_budget', 'brier', 'ece')}
            out.append(f'| {NAMES[mo]} | {v["auroc"][0]:.3f} ± {v["auroc"][1]:.3f} | {v["auprc"][0]:.3f} ± {v["auprc"][1]:.3f} | '
                       f'{100 * v["recall_at_budget"][0]:.1f}% | {100 * v["ppv_at_budget"][0]:.1f}% | '
                       f'{v["brier"][0]:.4f} | {v["ece"][0]:.4f} |')
        out += ['', '| comparison | Δ AUPRC [95% CI] | Δ recall @5% [95% CI] |', '|---|---:|---:|']
        d = c[c.target == t]
        for (a, b), g in d.groupby(['model', 'reference'], sort=False):
            cells = []
            for metric, s, fmt in (('auprc', 1, '{:+.3f}'), ('recall_at_budget', 100, '{:+.1f}')):
                r = g[g.metric == metric].iloc[0]
                star = '*' if r.ci_low > 0 or r.ci_high < 0 else ''
                cells.append(f'{fmt.format(s * r.difference)}{star} [{fmt.format(s * r.ci_low)}, {fmt.format(s * r.ci_high)}]')
            out.append(f'| {NAMES[a]} vs {NAMES[b]} | {cells[0]} | {cells[1]} |')
        out.append('')
    (ROOT / 'reports' / 'deep_tables.md').write_text('\n'.join(out))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m, c = pd.read_csv(IN / 'metrics.csv'), pd.read_csv(IN / 'comparisons.csv')
    fig_results(m); fig_forest(c); fig_calibration(m); fig_embedding(); fig_effects(); fig_curves(); tables(m, c)


if __name__ == '__main__':
    main()
