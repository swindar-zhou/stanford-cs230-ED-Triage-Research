"""Figures for psychiatric vs medical transfer (results/transfer_types_v1)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from .build_cohort import ROOT

IN = ROOT / 'results' / 'transfer_types_v1'
FIG = ROOT / 'reports' / 'figures'
INK, MUTED = '#2E1342', '#6B6478'
PSY, MED = '#7B4FB3', '#C0392B'
DIV = LinearSegmentedColormap.from_list('div', ['#2E5EAA', '#F7F5FB', '#C0392B'])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 160})


def fig_profile():
    p = pd.read_csv(IN / 'profiles.csv'); p = p[p.year == 2021].set_index('group').drop(columns='year')
    rows = [c for c in p.columns if c != 'n']
    vals = p[rows].T
    z = vals.sub(vals.mean(1), axis=0).div(vals.std(1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.imshow(z.to_numpy(), cmap=DIV, vmin=-1.8, vmax=1.8, aspect='auto')
    for i in range(len(rows)):
        for j in range(vals.shape[1]):
            v = vals.iat[i, j]
            ax.text(j, i, f'{v:.1f}' if v < 10 or 'Mean' in rows[i] else f'{v:.0f}', ha='center', va='center',
                    fontsize=8, color=INK, fontweight='bold' if abs(z.iat[i, j]) > 1.2 else 'normal')
    ax.set_xticks(range(vals.shape[1]), [f'{g}\n(n={int(n):,})' for g, n in zip(p.index, p.n)])
    ax.xaxis.tick_top(); ax.set_yticks(range(len(rows)), rows); ax.tick_params(length=0)
    for j in (3, 4):
        ax.add_patch(plt.Rectangle((j - .5, -.5), 1, len(rows), fill=False, ec=PSY if j == 3 else MED, lw=2))
    ax.spines[:].set_visible(False)
    ax.set_title('Who is transferred? Patient and hospital profile by destination (validation 2021)\n'
                 'colour = how far each value is from the row average (red higher, blue lower)',
                 color=INK, fontsize=10, pad=40)
    fig.tight_layout(); fig.savefig(FIG / 'transfer_types_profile.png', bbox_inches='tight'); plt.close(fig)


def fig_rates():
    r = pd.read_csv(IN / 'rates_by_hospital_type.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, pair in zip(axes, [('Metro', 'Non-metro'), ('EM residency', 'No EM residency')]):
        labels, xs = [], []
        for i, ht in enumerate(pair):
            for j, year in enumerate((2020, 2021)):
                row = r[(r.hospital_type == ht) & (r.year == year)].iloc[0]
                x = i * 3 + j
                ax.bar(x - .2, row.psych_transfer_pct, .4, color=PSY, alpha=.85, label='psychiatric transfer' if x == 0 else None)
                ax.bar(x + .2, row.medical_transfer_pct, .4, color=MED, alpha=.85, label='medical transfer' if x == 0 else None)
                ax.text(x + .2, row.medical_transfer_pct + .1, f'{row.medical_transfer_pct:.1f}', ha='center', fontsize=7)
                ax.text(x - .2, row.psych_transfer_pct + .1, f'{row.psych_transfer_pct:.1f}', ha='center', fontsize=7)
                labels.append(f"{ht.replace('No EM residency', 'No EM res.').replace('EM residency', 'EM res.')}\n{year}"); xs.append(x)
        ax.set_xticks(xs, labels, fontsize=8); ax.set_ylabel('% of adult ED visits')
        ax.set_title('By hospital location' if pair[0] == 'Metro' else 'By teaching status (EM residency)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Medical transfers concentrate in non-metro, non-teaching EDs; psychiatric transfers do not',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'transfer_types_rates.png'); plt.close(fig)


def fig_models():
    cur = pd.read_csv(IN / 'current_model_by_subtype.csv')
    sep = pd.read_csv(IN / 'separate_models.csv')
    imp = pd.read_csv(IN / 'separate_models_importance.csv')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for i, model in enumerate(cur.model.unique()):
        for j, (sub, color) in enumerate((('psych', PSY), ('medical', MED))):
            v = 100 * cur[(cur.model == model) & (cur.subtype == sub)].share_caught_at_5pct.item()
            ax.bar(i + (j - .5) * .38, v, .38, color=color, alpha=.85, label=('psychiatric' if sub == 'psych' else 'medical') if i == 0 else None)
            ax.text(i + (j - .5) * .38, v + 1, f'{v:.0f}%', ha='center', fontsize=8)
    ax.set_xticks(range(2), cur.model.unique()); ax.set_ylabel('% of subtype caught by top-5% P(transfer) alerts')
    ax.set_title('Current merged-label models'); ax.legend(fontsize=8); ax.set_ylim(0, 80)
    ax = axes[1]
    sets = ['hospital_only', 'patient', 'patient+hospital']
    for j, (sub, color) in enumerate((('psych', PSY), ('medical', MED))):
        v = [sep[(sep.subtype == sub) & (sep.feature_set == s)].auroc.item() for s in sets]
        ax.plot(range(3), v, 'o-', color=color, lw=2, label='psychiatric' if sub == 'psych' else 'medical')
        for x, y in enumerate(v):
            ax.text(x + .08, y + .015, f'{y:.2f}', ha='center', fontsize=8, color=color)
    ax.axhline(.5, color='grey', ls=':', lw=1); ax.set_ylim(.45, 1)
    ax.set_xticks(range(3), sets); ax.set_ylabel('AUROC (separate XGBoost, 5 seeds)')
    ax.set_title('Separate models: which information predicts each?'); ax.legend(fontsize=8)
    ax = axes[2]
    groups = ['base', 'arrival', 'reasons', 'history', 'hospital']
    for j, (sub, color) in enumerate((('psych', PSY), ('medical', MED))):
        v = [100 * imp[(imp.subtype == sub) & (imp.group == g)].relative_drop.item() for g in groups]
        ax.barh(np.arange(5) + (j - .5) * .38, v, .38, color=color, alpha=.85,
                label='psychiatric' if sub == 'psych' else 'medical')
    ax.axvline(0, color='grey', lw=1)
    ax.set_yticks(range(5), groups); ax.invert_yaxis(); ax.set_xlabel('% of AUPRC lost when group is shuffled')
    ax.set_title('Group importance (patient+hospital model)'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / 'transfer_types_models.png'); plt.close(fig)


def fig_reasons():
    t = pd.read_csv(IN / 'top_reasons.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (sub, color, title) in zip(axes, (('psych', PSY, 'Psychiatric transfers'), ('medical', MED, 'Medical transfers'))):
        d = t[t.subtype == sub].head(8).iloc[::-1]
        ax.barh(range(len(d)), 100 * d.share, color=color, alpha=.85)
        ax.set_yticks(range(len(d)), [l[:38] for l in d.label]); ax.set_xlabel('% of this subtype (2020-21 pooled)')
        ax.set_title(title)
    fig.suptitle('Most common first reason for visit', fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'transfer_types_reasons.png', bbox_inches='tight'); plt.close(fig)


def main():
    fig_profile(); fig_rates(); fig_models(); fig_reasons()


if __name__ == '__main__':
    main()
