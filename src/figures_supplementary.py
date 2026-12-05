"""Figures for the locked-test supplementary analyses (amendments 1 and 2). Writes reports/figures/supp_*.{pdf,png}.

    python -m src.figures_supplementary

Reads only aggregate exports copied back from AWS:
  results/secondary_export/results/secondary_test/   subgroups.csv, decision_curves.csv, recalibration.csv
  results/transport_export/results/transport_test/   site_shift_decomposition.csv
Cells with fewer than 11 visits or outcomes were withheld on the server and are never drawn.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .figures_mcmed import (ROOT, MM, SINGLE, DOUBLE, INK, MUTED, LIGHT, PRIMARY, ACCENT, DEEP, GREY, BAND, panel, save)

SEC = ROOT / 'results' / 'secondary_export' / 'results' / 'secondary_test'
TR = ROOT / 'results' / 'transport_export' / 'results' / 'transport_test'
GROUPS = [('age', 'Age'), ('sex', 'Sex'), ('esi', 'ESI'), ('arrival', 'Arrival'), ('time', 'Time of day'),
          ('race_ethnicity', 'Race and ethnicity'), ('payer', 'Payer')]
ORDER = {'age': ['18-44', '45-64', '65-79', '80+'], 'sex': ['F', 'M'], 'esi': ['1', '2', '3', '4', '5', 'unknown'],
         'arrival': ['ambulance or helicopter', 'other'], 'time': ['day 06:00-23:59', 'night 00:00-05:59'],
         'race_ethnicity': ['Asian', 'Black', 'Hispanic/Latino', 'White', 'Other', 'Unknown or declined'],
         'payer': ['Medicare', 'Medicaid', 'Other or not recorded']}
NICE = {'F': 'Female', 'M': 'Male', 'other': 'Walk-in / other', 'ambulance or helicopter': 'Ambulance / helicopter',
        'day 06:00-23:59': 'Day (06-24 h)', 'night 00:00-05:59': 'Night (00-06 h)', 'unknown': 'ESI missing'}
RUNS = [('stanford_patient', 'Trained at Stanford', PRIMARY), ('mimic_to_stanford', 'Trained at MIMIC (Boston)', ACCENT)]


def subgroup_rows(sg):
    rows = []
    for g, title in GROUPS:
        vals = [v for v in ORDER[g] if ((sg.group == g) & (sg.value.astype(str) == v)).any()]
        if vals:
            rows.append((title, None, None))
            rows += [(NICE.get(v, v if g != 'esi' else f'ESI {v}'), g, v) for v in vals]
    return rows


def fig_subgroups():
    sg = pd.read_csv(SEC / 'subgroups.csv')
    sg = sg[(sg.arm == 'fusion') & (~sg.withheld.astype(bool))]
    sg['value'] = sg.value.astype(str)
    rows = subgroup_rows(sg)
    y = np.arange(len(rows))[::-1]
    spec = [('admission_or_transfer', 'auroc', 'Admission AUROC', (.6, 1)),
            ('critical_care', 'auroc', 'ICU AUROC', (.5, 1)),
            ('critical_care', 'recall_overall_threshold', 'ICU recall, one hospital-wide\nthreshold alerting 5% of visits', (0, 1))]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 118 * MM), sharey=True, gridspec_kw={'wspace': .12})
    for i, (ax, (tg, col, xl, lim)) in enumerate(zip(axes, spec)):
        lo, hi = ('recall_low', 'recall_high') if col.startswith('recall') else (f'{col}_low', f'{col}_high')
        for k, (run, lab, c) in enumerate(RUNS):
            d = sg[(sg.run == run) & (sg.target == tg)].set_index(['group', 'value'])
            for yi, (_, g, v) in zip(y, rows):
                if g is None or (g, v) not in d.index:
                    continue
                r = d.loc[(g, v)]
                yy = yi + (.18 if k == 0 else -.18)
                ax.plot([r[lo], r[hi]], [yy, yy], color=c, lw=.6)
                ax.plot(r[col], yy, 'o', ms=2.6, color=c, mec='white', mew=.3)
        for yi, (lab, g, _) in zip(y, rows):
            if g is None:
                ax.axhspan(yi - .5, yi + .5, color=BAND, lw=0, zorder=0)
        ax.set_xlim(*lim); ax.set_ylim(-.6, len(rows) - .4); ax.set_xlabel(xl)
        panel(ax, 'abc'[i], x=-0.03 if i else -0.45)
        if i:
            ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y, [r[0] for r in rows])
    for t, (lab, g, _) in zip(axes[0].get_yticklabels(), rows):
        if g is None:
            t.set_fontweight('bold')
    handles = [Line2D([], [], marker='o', ms=3, color=c, mec='white', mew=.3, lw=.6) for _, _, c in RUNS]
    fig.legend(handles, [r[1] for r in RUNS], loc='upper center', bbox_to_anchor=(.55, 0), ncol=2)
    save(fig, 'supp_fig1_subgroups')


def fig_decision_curves():
    d = pd.read_csv(SEC / 'decision_curves.csv')
    strategies = [('acuity_only', 'ESI only', GREY, '-'), ('xgb_tabular', 'XGBoost, tabular', DEEP, '-'),
                  ('fusion', 'Fusion, ClinicalBERT', PRIMARY, '-'),
                  ('fusion_platt_recalibrated', 'Fusion, Platt-recalibrated at Stanford', ACCENT, '--'),
                  ('treat_all', 'Alert everyone', INK, ':')]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 100 * MM), gridspec_kw={'hspace': .45, 'wspace': .18})
    for r, (tg, tl, xmax) in enumerate([('admission_or_transfer', 'Admission', .8), ('critical_care', 'ICU', .3)]):
        for c, (run, rl) in enumerate([('stanford_patient', 'Trained at Stanford'), ('mimic_to_stanford', 'Trained at MIMIC, used at Stanford')]):
            ax = axes[r, c]
            x = d[(d.run == run) & (d.target == tg)]
            top = 0
            for s, lab, col, ls in strategies:
                z = x[x.strategy == s].sort_values('threshold')
                if z.empty:
                    continue
                ax.plot(z.threshold, z.net_benefit, color=col, ls=ls, lw=.8, label=lab)
                if s == 'fusion':
                    ax.fill_between(z.threshold, z.ci_low, z.ci_high, color=col, alpha=.18, lw=0)
                if s != 'treat_all':
                    top = max(top, z.net_benefit.max())
            ax.axhline(0, color=MUTED, lw=.5)
            ax.set_xlim(0, xmax); ax.set_ylim(-top * .1, top * 1.12)
            ax.set_title(f'{tl} · {rl}', pad=3)
            ax.set_xlabel('Risk threshold'); ax.set_ylabel('Net benefit' if c == 0 else '')
            panel(ax, 'abcd'[2 * r + c], x=-0.1)
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, .0), ncol=3)
    save(fig, 'supp_fig2_decision_curves')


def fig_site_shift():
    a = pd.read_csv(TR / 'site_shift_decomposition.csv')
    arms = [('acuity_only', 'ESI only'), ('xgb_tabular', 'XGBoost,\ntabular'), ('fusion', 'Fusion,\nClinicalBERT'), ('text', 'Text only')]
    # AUROC does not depend on prevalence, so the outcome-rate term is zero by construction and is not drawn.
    parts = [('case_mix', 'Different patients (case mix)', GREY),
             ('concept', 'Same patient, different outcome (concept shift)', ACCENT)]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 58 * MM), sharey=True, gridspec_kw={'wspace': .08})
    x = np.arange(len(arms))
    for i, (ax, (tg, title)) in enumerate(zip(axes, [('admission_or_transfer', 'Admission AUROC'), ('critical_care', 'ICU AUROC')])):
        z = a[(a.target == tg) & (a.metric == 'auroc')].set_index('arm')
        down, up = np.zeros(len(x)), np.zeros(len(x))
        for p, lab, col in parts:
            v = -np.array([z.loc[k, p] for k, _ in arms])
            bottom = np.where(v < 0, down, up)
            ax.bar(x, v, .6, bottom=bottom, color=col, edgecolor='white', linewidth=.4, label=lab)
            down, up = np.where(v < 0, down + v, down), np.where(v < 0, up, up + v)
        for xi, (k, _), lo in zip(x, arms, down):
            t = -z.loc[k, 'total']
            ax.text(xi, lo - .003, f'{t:+.3f}'.replace('-', '−'), ha='center', va='top', fontsize=5)
        ax.axhline(0, color=INK, lw=.5)
        ax.set_xticks(x, [g[1] for g in arms]); ax.tick_params(axis='x', length=0)
        ax.spines['bottom'].set_visible(False); ax.set_title(title, pad=4)
        panel(ax, 'ab'[i], x=-0.02 if i else -0.16)
    axes[0].set_ylabel('AUROC change, MIMIC test → Stanford test')
    lo = min(ax.get_ylim()[0] for ax in axes); axes[0].set_ylim(lo - .012, .02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, -0.02), ncol=2, handlelength=.8)
    save(fig, 'supp_fig3_site_shift_mechanism')


if __name__ == '__main__':
    fig_subgroups()
    fig_decision_curves()
    fig_site_shift()
