"""Figures and tables for section 4 (results/rigor_v1)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_cohort import ROOT

IN = ROOT / 'results' / 'rigor_v1'
FIG = ROOT / 'reports' / 'figures'
INK, MUTED = '#2E1342', '#6B6478'
TN = {'critical_care': 'Critical care', 'medical_transfer': 'Medical transfer', 'psych_transfer': 'Psychiatric transfer',
      'admission_or_transfer': 'Admission or transfer'}
MODELS = {'lr_base': ('LR, base', '#9AA5B1'), 'lr_patient_hospital': ('LR, patient+hospital', '#2E5EAA'),
          'xgb_patient': ('XGBoost, patient', '#C9B8E8'), 'xgb_patient_hospital': ('XGBoost, patient+hospital', '#2A9D8F')}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.dpi': 160})


def fig_cv():
    cv = pd.read_csv(IN / 'cv_grouped_vs_random.csv'); cv = cv[cv.metric == 'auprc']
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    rows = [(y, m, s) for y in (2020, 2021) for m in ('logistic', 'xgboost') for s in ('patient', 'patient+hospital')]
    for ax, t in zip(axes, TN):
        for i, (year, model, fs) in enumerate(rows):
            d = cv[(cv.year == year) & (cv.model == model) & (cv.feature_set == fs) & (cv.target == t)]
            r, g = d[d.scheme == 'visit_random'].value.item(), d[d.scheme == 'hospital_grouped'].value.item()
            color = '#E07A2F' if fs == 'patient+hospital' else '#7B4FB3'
            ax.plot([r, g], [i, i], color=color, lw=2, alpha=.5)
            ax.scatter(r, i, color='white', edgecolor=color, s=36, zorder=3, lw=1.6)
            ax.scatter(g, i, color=color, s=36, zorder=3)
        ax.set_yticks(range(len(rows)), [f'{y} {m[:3].upper() if m == "logistic" else "XGB"} {fs}' for y, m, fs in rows])
        ax.invert_yaxis(); ax.set_title(TN[t]); ax.set_xlabel('AUPRC (5-fold, out-of-fold)')
    h1 = axes[0].scatter([], [], color='white', edgecolor='grey', label='random visit folds')
    h2 = axes[0].scatter([], [], color='grey', label='hospital-grouped folds (unseen hospitals)')
    fig.legend(handles=[h1, h2], loc='upper center', bbox_to_anchor=(.5, .93), ncol=2, fontsize=8, frameon=False)
    fig.suptitle('Does performance survive unseen hospitals? (orange = with hospital features, purple = patient only)',
                 fontweight='bold', color=INK)
    fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig(FIG / 'rigor_cv_grouped.png'); plt.close(fig)


def fig_ci():
    ci = pd.read_csv(IN / 'bootstrap_visit_vs_cluster.csv')
    ci['width'] = ci.ci_high - ci.ci_low
    metrics = [('auprc', 'AUPRC'), ('recall_at_budget', 'recall at 5%')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (metric, label) in zip(axes, metrics):
        d = ci[ci.metric == metric]
        for j, (b, color) in enumerate((('visit', '#9AA5B1'), ('hospital_cluster', '#7B4FB3'))):
            v = [d[(d.bootstrap == b) & (d.target == t)].width.item() for t in TN]
            ax.bar(np.arange(4) + (j - .5) * .38, v, .38, color=color, label='visit bootstrap' if b == 'visit' else 'hospital-cluster bootstrap')
        ratio = [d[(d.bootstrap == 'hospital_cluster') & (d.target == t)].width.item() /
                 d[(d.bootstrap == 'visit') & (d.target == t)].width.item() for t in TN]
        for x, r in enumerate(ratio):
            ax.text(x + .19, ax.get_ylim()[1] * .02 + max(d[d.target == list(TN)[x]].width), f'×{r:.1f}', ha='center', fontsize=8)
        ax.set_xticks(range(4), [TN[t] for t in TN], rotation=15); ax.set_ylabel(f'95% CI width ({label})')
        ax.set_title(f'{label}: visit vs hospital-cluster bootstrap'); ax.legend(fontsize=7)
    fig.suptitle('Visits cluster within hospitals: cluster-bootstrap intervals are mostly wider (XGBoost patient+hospital)',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'rigor_ci_width.png'); plt.close(fig)


def fig_survey():
    m = pd.read_csv(IN / 'main_unweighted_vs_survey.csv')
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric in zip(axes, ['auroc', 'auprc', 'recall_at_budget']):
        d = m[m.metric == metric]
        for name, (label, color) in MODELS.items():
            s = d[d.model == name]
            ax.scatter(s.unweighted, s.survey_weighted, color=color, s=40, label=label)
            for _, r in s.iterrows():
                ax.annotate(TN[r.target].split()[0], (r.unweighted, r.survey_weighted), fontsize=6, color=MUTED,
                            xytext=(3, -6), textcoords='offset points')
        lo, hi = min(d.unweighted.min(), d.survey_weighted.min()), max(d.unweighted.max(), d.survey_weighted.max())
        ax.plot([lo, hi], [lo, hi], ':', color='grey'); ax.set_xlabel('unweighted (sample)'); ax.set_ylabel('survey-weighted (PATWT)')
        ax.set_title({'auroc': 'AUROC', 'auprc': 'AUPRC', 'recall_at_budget': 'Recall at 5% budget'}[metric])
    axes[0].legend(fontsize=7)
    fig.suptitle('Survey-weighted vs unweighted validation metrics (points on the diagonal = no change)',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'rigor_survey_weights.png'); plt.close(fig)


def fig_temperature():
    t = pd.read_csv(IN / 'temperature_scaling.csv')
    g = t.groupby(['model', 'target'])[['ece_before', 'ece_after', 'recall_before', 'recall_after', 'T_half_a']].mean().reset_index()
    targets = ['critical_care', 'hospital_transfer', 'admission_or_transfer']
    models = list(dict.fromkeys(t.model))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, target in zip(axes, targets):
        d = g[g.target == target].set_index('model').loc[models]
        y = np.arange(len(models))
        ax.barh(y + .19, d.ece_before, .38, color='#C9C3D6', label='before')
        ax.barh(y - .19, d.ece_after, .38, color='#2A9D8F', label='after temperature scaling')
        for i, (m, r) in enumerate(d.iterrows()):
            ax.text(max(r.ece_before, r.ece_after) + .002, i, f'T≈{r.T_half_a:.2f}', va='center', fontsize=7, color=MUTED)
        ax.set_yticks(y, models if ax is axes[0] else []); ax.invert_yaxis()
        ax.set_xlabel('ECE (10 bins)'); ax.set_title(target.replace('_', ' ').capitalize())
    axes[0].legend(fontsize=7)
    fig.suptitle('Temperature scaling, fitted on half of 2021 hospitals and tested on the other half',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'rigor_temperature.png'); plt.close(fig)


def fig_dca():
    d = pd.read_csv(IN / 'decision_curves.csv')
    limits = {'critical_care': .3, 'medical_transfer': .3, 'psych_transfer': .5, 'admission_or_transfer': .5}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, t in zip(axes, TN):
        s = d[(d.target == t) & (d.threshold <= limits[t])]
        for name, (label, color) in MODELS.items():
            c = s[s.strategy == name]; ax.plot(c.threshold, c.net_benefit, color=color, lw=1.8, label=label)
        c = s[s.strategy == 'alert everyone']
        ax.plot(c.threshold, c.net_benefit, color='grey', ls='--', lw=1, label='alert everyone')
        ax.axhline(0, color='black', lw=.8, label='alert no one')
        top = s[s.strategy != 'alert everyone'].net_benefit.max()
        ax.set_ylim(-top * .25, top * 1.15); ax.set_xlabel('risk threshold for an alert')
        ax.set_title(TN[t]); ax.set_ylabel('net benefit (true alerts per visit, penalised)')
    axes[0].legend(fontsize=6.5)
    fig.suptitle('Decision curves (validation 2021): a model is useful where it beats both "alert everyone" and "no one"',
                 fontweight='bold', color=INK)
    fig.tight_layout(); fig.savefig(FIG / 'rigor_decision_curves.png'); plt.close(fig)


def tables():
    cv = pd.read_csv(IN / 'cv_grouped_vs_random.csv')
    out = ['# Rigor tables (train 2020 / validation 2021)', '', '## Cross-validation: visit-random vs hospital-grouped (AUPRC, recall at 5%)', '',
           '| year | model | feature set | target | AUPRC random | AUPRC grouped | recall random | recall grouped |',
           '|---|---|---|---|---:|---:|---:|---:|']
    for (year, model, fs, t), g in cv.groupby(['year', 'model', 'feature_set', 'target']):
        v = lambda s, m: g[(g.scheme == s) & (g.metric == m)].value.item()
        out.append(f'| {year} | {model} | {fs} | {t} | {v("visit_random", "auprc"):.3f} | {v("hospital_grouped", "auprc"):.3f} | '
                   f'{100 * v("visit_random", "recall_at_budget"):.1f}% | {100 * v("hospital_grouped", "recall_at_budget"):.1f}% |')
    m = pd.read_csv(IN / 'main_unweighted_vs_survey.csv')
    out += ['', '## 2020 → 2021 models: unweighted vs survey-weighted', '', '| model | target | metric | unweighted | survey-weighted |',
            '|---|---|---|---:|---:|']
    out += [f'| {r.model} | {r.target} | {r.metric} | {r.unweighted:.3f} | {r.survey_weighted:.3f} |' for r in m.itertuples()]
    ci = pd.read_csv(IN / 'bootstrap_visit_vs_cluster.csv')
    out += ['', '## 95% CIs, XGBoost patient+hospital: visit vs hospital-cluster bootstrap', '',
            '| target | metric | visit CI | cluster CI |', '|---|---|---:|---:|']
    for (t, metric), g in ci.groupby(['target', 'metric']):
        a, b = g[g.bootstrap == 'visit'].iloc[0], g[g.bootstrap == 'hospital_cluster'].iloc[0]
        out.append(f'| {t} | {metric} | [{a.ci_low:.3f}, {a.ci_high:.3f}] | [{b.ci_low:.3f}, {b.ci_high:.3f}] |')
    t = pd.read_csv(IN / 'temperature_scaling.csv')
    g = t.groupby(['model', 'target'])[['T_half_a', 'T_half_b', 'ece_before', 'ece_after', 'recall_before', 'recall_after']].mean()
    out += ['', '## Temperature scaling (mean over seeds)', '', '| model | target | T (half A / B) | ECE before | ECE after | recall@5% before | after |',
            '|---|---|---:|---:|---:|---:|---:|']
    out += [f'| {m} | {tg} | {r.T_half_a:.2f} / {r.T_half_b:.2f} | {r.ece_before:.4f} | {r.ece_after:.4f} | '
            f'{100 * r.recall_before:.1f}% | {100 * r.recall_after:.1f}% |' for (m, tg), r in g.iterrows()]
    (ROOT / 'reports' / 'rigor_tables.md').write_text('\n'.join(out) + '\n')


def main():
    fig_cv(); fig_ci(); fig_survey(); fig_temperature(); fig_dca(); tables()


if __name__ == '__main__':
    main()
