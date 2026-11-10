"""Figures and tables for section 2 (feature groups). Validation 2021 only.

Writes reports/figures/features_*.png and reports/features_tables.md.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import binom
from .build_cohort import ROOT
from .figures_flow import ribbon

IN = ROOT / 'results' / 'features_v1'
FIG = ROOT / 'reports' / 'figures'
INK, MUTED = '#2E1342', '#6B6478'
TARGET_NAMES = {'critical_care': 'Critical care', 'hospital_transfer': 'Hospital transfer',
                'admission_or_transfer': 'Admission or transfer'}
MODEL_COLORS = {'logistic': '#2E5EAA', 'xgboost': '#2A9D8F', 'mlp': '#7B4FB3'}
SETS = ['hospital_only', 'base', 'base+hospital', 'base+arrival', 'base+arrival+reasons', 'patient', 'patient+hospital']
SEQ = LinearSegmentedColormap.from_list('seq', ['#F7F5FB', '#C9B8E8', '#7B4FB3', '#2E1342'])
DIV = LinearSegmentedColormap.from_list('div', ['#C0392B', '#F7F5FB', '#2A9D8F'])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 160})


def load():
    return (pd.read_csv(IN / 'metrics.csv'), pd.read_csv(IN / 'comparisons.csv'),
            pd.read_csv(IN / 'group_importance.csv'), pd.read_csv(IN / 'hospital_rates_validation.csv'))


def value(m, s, model, t, metric):
    r = m[(m.feature_set == s) & (m.model == model) & (m.target == t) & (m.metric == metric)]
    return r.value.item(), r.seed_sd.item()


def fig_ladder(m):
    """AUPRC across nested feature sets for each target and model."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, t in zip(axes, TARGET_NAMES):
        for j, model in enumerate(MODEL_COLORS):
            vals = [value(m, s, model, t, 'auprc') for s in SETS]
            xs = np.arange(len(SETS)) + (j - 1) * .22
            ax.errorbar(xs, [v for v, _ in vals], yerr=[sd for _, sd in vals], fmt='o', ms=5,
                        color=MODEL_COLORS[model], label=model, capsize=2)
        ax.set_xticks(range(len(SETS)), SETS, rotation=35, ha='right')
        ax.axvspan(-.5, .5, color='#FFF3E8', zorder=0); ax.axvspan(5.5, 6.5, color='#F1ECFA', zorder=0)
        ax.set_title(f'{TARGET_NAMES[t]}: AUPRC by feature set'); ax.set_ylabel('AUPRC (mean ± seed SD)')
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / 'features_auprc_ladder.png'); plt.close(fig)


def fig_delta_heatmap(m, c):
    """Recall at 5% budget: change vs base, per set x model, with CI markers."""
    rows = ['base+arrival', 'base+arrival+reasons', 'patient', 'base+hospital', 'patient+hospital']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, t in zip(axes, TARGET_NAMES):
        grid = np.zeros((len(rows), 3)); sig = np.zeros_like(grid, dtype=bool); base = []
        for j, model in enumerate(MODEL_COLORS):
            b, _ = value(m, 'base', model, t, 'recall_at_budget'); base.append(b)
            for i, s in enumerate(rows):
                grid[i, j] = 100 * (value(m, s, model, t, 'recall_at_budget')[0] - b)
                r = c[(c.feature_set == s) & (c.reference == 'base') & (c.model == model) & (c.target == t) &
                      (c.metric == 'recall_at_budget')]
                sig[i, j] = (r.ci_low.item() > 0) or (r.ci_high.item() < 0)
        lim = max(5, np.abs(grid).max())
        ax.imshow(grid, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
        for i in range(len(rows)):
            for j in range(3):
                ax.text(j, i, f'{grid[i, j]:+.1f}' + ('*' if sig[i, j] else ''), ha='center', va='center',
                        fontsize=8, fontweight='bold' if sig[i, j] else 'normal', color=INK)
        ax.set_xticks(range(3), [f'{mo}\n(base {100 * b:.0f}%)' for mo, b in zip(MODEL_COLORS, base)])
        ax.set_yticks(range(len(rows)), rows if ax is axes[0] else [])
        ax.set_title(f'{TARGET_NAMES[t]}'); ax.spines[:].set_visible(False)
    fig.suptitle('Change in recall at a 5% alert budget vs base features (points; * = 95% CI excludes 0)',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'features_recall_delta.png', bbox_inches='tight'); plt.close(fig)


def fig_importance(imp):
    """Group permutation importance (AUPRC drop when a group is shuffled), full feature set."""
    groups = ['base', 'arrival', 'reasons', 'history', 'hospital']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    vmax = imp.auprc_drop.max()
    for ax, model in zip(axes, MODEL_COLORS):
        d = imp[imp.model == model]
        grid = np.array([[d[(d.group == g) & (d.target == t)].auprc_drop.item() for t in TARGET_NAMES] for g in groups])
        ax.imshow(np.clip(grid, 0, None), cmap=SEQ, vmin=0, vmax=vmax, aspect='auto')
        for i in range(len(groups)):
            for j in range(3):
                ax.text(j, i, f'{grid[i, j]:.3f}', ha='center', va='center', fontsize=8,
                        color='white' if grid[i, j] > vmax * .55 else INK)
        ax.set_xticks(range(3), [n.replace(' or ', ' or\n') for n in TARGET_NAMES.values()])
        ax.set_yticks(range(len(groups)), groups if ax is axes[0] else [])
        ax.set_title(model); ax.spines[:].set_visible(False)
    fig.suptitle('Which information matters? AUPRC lost when one feature group is shuffled (patient+hospital model)',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'features_group_importance.png', bbox_inches='tight'); plt.close(fig)


def fig_funnel(h):
    """Hospital transfer rates vs volume with 95% binomial limits around the pooled rate."""
    p0 = h.transfers.sum() / h.visits.sum()
    n = np.arange(1, h.visits.max() + 1)
    lo, hi = binom.ppf(.025, n, p0) / n, binom.ppf(.975, n, p0) / n
    out = (h.transfers / h.visits > binom.ppf(.975, h.visits, p0) / h.visits) | \
          (h.transfers / h.visits < binom.ppf(.025, h.visits, p0) / h.visits)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.fill_between(n, 100 * lo, 100 * hi, color='#E9E2F6', label='95% limits if every hospital had the pooled rate')
    ax.axhline(100 * p0, color=INK, lw=1, ls='--', label=f'pooled transfer rate {100 * p0:.1f}%')
    ax.scatter(h.visits[~out], 100 * h.transfers[~out] / h.visits[~out], s=14, color='#9AA5B1', label='hospital')
    ax.scatter(h.visits[out], 100 * h.transfers[out] / h.visits[out], s=22, color='#C0392B',
               label=f'outside limits ({out.sum()} of {len(h)})')
    ax.set_xlabel('adult visits in the 2021 sample'); ax.set_ylabel('% transferred out')
    ax.set_title(f'Transfer rate by hospital: {out.sum()} of {len(h)} outside 95% limits (~{0.05 * len(h):.0f} expected by chance)', color=INK)
    ax.set_ylim(0, min(100, 100 * (h.transfers / h.visits).max() + 5)); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / 'features_hospital_funnel.png'); plt.close(fig)
    return int(out.sum()), len(h), float((h.transfers == 0).mean()), p0


def fig_transfer_flow():
    """Where do transfers come from? Metro status -> arrival mode -> destination (validation)."""
    v = pd.read_csv(ROOT / 'data/processed_v2/2021.csv')
    cols = [('Hospital location', ['Metro hospital', 'Non-metro hospital'],
             np.where(v.MSA == 1, 'Metro hospital', 'Non-metro hospital')),
            ('Arrival', ['Ambulance', 'Not ambulance / unknown'],
             np.where(v.ARREMS == 1, 'Ambulance', 'Not ambulance / unknown')),
            ('Destination', ['Transferred out', 'Critical care', 'Other inpatient', 'Discharged home'],
             np.array(['Discharged home', 'Critical care', 'Other inpatient', 'Transferred out'])[v.label])]
    color = {'Metro hospital': '#4A2C7A', 'Non-metro hospital': '#E07A2F', 'Ambulance': '#8E6CC7',
             'Not ambulance / unknown': '#C9C3D6', 'Transferred out': '#C0392B', 'Critical care': '#2E5EAA',
             'Other inpatient': '#7B4FB3', 'Discharged home': '#9AA5B1'}
    n, gap, W, xs = len(v), .03, .03, [0, .45, .9]
    pos = []
    for _, nodes, vals in cols:
        scale = (1 - gap * (len(nodes) - 1)) / n; top = 1; d = {}
        for node in nodes:
            hgt = (vals == node).sum() * scale; d[node] = [top, top - hgt, top, top]; top -= hgt + gap
        pos.append((d, scale))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for i in range(2):
        (_, an, av), (_, bn, bv) = cols[i], cols[i + 1]
        (da, sa), (db, sb) = pos[i], pos[i + 1]
        for a in an:
            for b in bn:
                cnt = ((av == a) & (bv == b)).sum()
                if not cnt:
                    continue
                c = color[a] if i == 0 else color[b]
                hl = b == 'Transferred out' or a == 'Non-metro hospital'
                ribbon(ax, xs[i] + W, da[a][2], da[a][2] - cnt * sa, xs[i + 1], db[b][3], db[b][3] - cnt * sb, c,
                       .55 if hl else .2)
                da[a][2] -= cnt * sa; db[b][3] -= cnt * sb
    for (title, nodes, vals), x, (d, _) in zip(cols, xs, pos):
        ax.text(x + W / 2, 1.06, title, ha='center', fontweight='bold', color=INK, fontsize=10)
        last = 2
        for node in nodes:
            t, b = d[node][:2]; centre = min((t + b) / 2, last - .075); last = centre
            ax.add_patch(plt.Rectangle((x, b), W, t - b, color=color[node]))
            cnt = (vals == node).sum()
            extra = ''
            if x != xs[-1]:
                extra = f'\n{100 * ((vals == node) & (v.label == 3)).sum() / cnt:.1f}% transferred'
            txt = f'{node}\n{cnt:,} ({100 * cnt / n:.1f}%)' + extra
            if x == xs[0]:
                ax.text(x - .01, centre, txt, ha='right', va='center', fontsize=8, color=INK)
            else:
                ax.text(x + W + .01, centre, txt, va='center', fontsize=8, color=INK,
                        bbox=dict(fc='white', ec='none', alpha=.8, pad=1) if x != xs[-1] else None)
    ax.set_xlim(-.3, 1.15); ax.set_ylim(-.03, 1.1); ax.axis('off')
    ax.set_title('Where transfers come from (validation 2021, 11,912 adult ED visits)', loc='left',
                 fontweight='bold', color=INK, fontsize=11)
    fig.savefig(FIG / 'features_transfer_flow.png', bbox_inches='tight'); plt.close(fig)


def tables(m, c, imp, funnel):
    def pct(x):
        return f'{100 * x:.1f}%'
    out = ['# Feature-group tables (validation 2021)', '',
           'Generated by `python -m src.figures_features` from `results/features_v1`. Means over seeds '
           '(LR: 1 run; XGBoost, MLP: 5 seeds). Differences use 500 paired bootstrap replicates; '
           '* marks a 95% CI that excludes zero. Budget = top 5% of visits (596 alerts).', '']
    for t, name in TARGET_NAMES.items():
        out += [f'## {name}', '', '| feature set | dims | model | AUROC | AUPRC | recall @5% | PPV @5% |',
                '|---|---:|---|---:|---:|---:|---:|']
        for s in SETS:
            for model in MODEL_COLORS:
                r = {k: value(m, s, model, t, k)[0] for k in ('auroc', 'auprc', 'recall_at_budget', 'ppv_at_budget')}
                dims = m[(m.feature_set == s)].dims.iloc[0]
                out.append(f'| {s} | {dims} | {model} | {r["auroc"]:.3f} | {r["auprc"]:.3f} | '
                           f'{pct(r["recall_at_budget"])} | {pct(r["ppv_at_budget"])} |')
        out += ['', '| comparison | model | Δ AUPRC [95% CI] | Δ recall @5% [95% CI] |', '|---|---|---:|---:|']
        for (s, ref), g in c[c.target == t].groupby(['feature_set', 'reference'], sort=False):
            for model in MODEL_COLORS:
                cells = []
                for metric, scale in (('auprc', 1), ('recall_at_budget', 100)):
                    r = g[(g.model == model) & (g.metric == metric)].iloc[0]
                    star = '*' if r.ci_low > 0 or r.ci_high < 0 else ''
                    fmt = '{:+.3f}' if scale == 1 else '{:+.1f}'
                    cells.append(f'{fmt.format(scale * r.difference)}{star} '
                                 f'[{fmt.format(scale * r.ci_low)}, {fmt.format(scale * r.ci_high)}]')
                out.append(f'| {s} vs {ref} | {model} | {cells[0]} | {cells[1]} |')
        out.append('')
    out += ['## Group permutation importance (patient+hospital, first seed)', '',
            '| model | group | ' + ' | '.join(TARGET_NAMES.values()) + ' |', '|---|---|---:|---:|---:|']
    for model in MODEL_COLORS:
        for g in ['base', 'arrival', 'reasons', 'history', 'hospital']:
            vals = [imp[(imp.model == model) & (imp.group == g) & (imp.target == t)].auprc_drop.item() for t in TARGET_NAMES]
            out.append(f'| {model} | {g} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' |')
    outside, total, zero, p0 = funnel
    out += ['', f'Hospitals in validation: {total}; pooled transfer rate {pct(p0)}; '
            f'{outside} outside 95% binomial limits; {pct(zero)} recorded no transfers.']
    (ROOT / 'reports' / 'features_tables.md').write_text('\n'.join(out) + '\n')


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m, c, imp, h = load()
    fig_set_matrix(); fig_ladder(m); fig_delta_heatmap(m, c); fig_importance(imp)
    funnel = fig_funnel(h); fig_transfer_flow()
    tables(m, c, imp, funnel)
    print(funnel)


def fig_set_matrix():
    """Which groups each feature set contains."""
    import json
    sets = json.loads((ROOT / 'configs' / 'features_v1.json').read_text())['feature_sets']
    groups = ['base', 'arrival', 'reasons', 'history', 'hospital']
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, s in enumerate(SETS):
        for j, g in enumerate(groups):
            on = g in sets[s]
            color = ('#E07A2F' if g == 'hospital' else '#7B4FB3') if on else '#EEEAF3'
            ax.add_patch(plt.Rectangle((j - .42, i - .38), .84, .76, color=color, ec='white'))
            if on:
                ax.text(j, i, '✓', ha='center', va='center', color='white', fontsize=11, fontweight='bold')
    ax.set_xlim(-.5, len(groups) - .5); ax.set_ylim(len(SETS) - .5, -.5)
    ax.set_xticks(range(len(groups)), groups); ax.xaxis.tick_top()
    ax.set_yticks(range(len(SETS)), SETS); ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title('Feature sets compared', color=INK, pad=24)
    fig.tight_layout(); fig.savefig(FIG / 'features_set_matrix.png', bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
