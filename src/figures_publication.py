"""Figures that place this project next to the related publications. Writes reports/figures/pub_*.png.

    python -m src.figures_publication

1. pub_alert_budget_recall   recall vs alert budget (NHAMCS validation 2021): triage level alone vs our models
2. pub_esi_vs_ml             AUROC of triage acuity alone vs the best model, across studies
3. pub_prediction_timeline   when each study predicts and over which outcome window
4. pub_missingness           missing triage data by destination (NHAMCS training year; MIMIC demo)
5. pub_data_sources          what each dataset records at triage and after

Uses only the 2020 training and 2021 validation years; 2022 is not read. Published numbers are quoted
from the papers (see reports/meeting_prep_christian_rose.md and reports/mimic_benchmark_alignment.md).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from .build_cohort import ROOT

FIG = ROOT / 'reports' / 'figures'
PRED = ROOT / 'data' / 'text_v1'
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
SURFACE = '#fcfcfb'
BLUE, ORANGE, AQUA, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#9a9993'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titleweight': 'bold', 'axes.titlesize': 10, 'axes.titlecolor': INK, 'text.color': INK,
                     'figure.dpi': 170, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
                     'savefig.facecolor': SURFACE, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6})
CLASS_NAMES = ['discharge', 'critical care', 'other inpatient', 'transfer']


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    print('wrote', FIG / f'{name}.png')


def expected_recall(y, score, budgets):
    """Recall when the top k visits are alerted, with ties broken uniformly at random (expected value)."""
    order = np.argsort(-score, kind='stable')
    s, t = score[order], y[order].astype(float)
    uniq, start = np.unique(-s, return_index=True)            # tie groups in descending score order
    ends = np.r_[start[1:], len(s)]
    pos_in_group = np.add.reduceat(t, start)
    size = ends - start
    cum_size, cum_pos = np.cumsum(size), np.cumsum(pos_in_group)
    out = []
    for b in budgets:
        k = b * len(y)
        g = np.searchsorted(cum_size, k, side='left')
        before_n = cum_size[g - 1] if g > 0 else 0
        before_p = cum_pos[g - 1] if g > 0 else 0
        out.append((before_p + (k - before_n) * pos_in_group[g] / size[g]) / t.sum())
    return np.array(out)


def triage_level_baseline():
    """Multinomial LR on the NHAMCS triage level (IMMEDR, 1-5 or missing), fitted on 2020."""
    tr = pd.read_csv(ROOT / 'data/processed_v2/2020.csv', usecols=['IMMEDR', 'label'])
    va = pd.read_csv(ROOT / 'data/processed_v2/2021.csv', usecols=['IMMEDR', 'label'])
    enc = lambda d: pd.get_dummies(d.IMMEDR.fillna(0).astype(int).astype(str)).reindex(columns=list('012345'), fill_value=0)
    m = LogisticRegression(max_iter=2000).fit(enc(tr).to_numpy(float), tr.label)
    return m.predict_proba(enc(va).to_numpy(float)), va.label.to_numpy()


# --- 1. alert budget ------------------------------------------------------------------------------------
MODELS = [('xgb_multihot+clinicalbert', 'XGBoost + ClinicalBERT', BLUE, '-'),
          ('clinicalbert_text', 'Net + ClinicalBERT', ORANGE, '-'),
          ('hier_emb', 'Net + code embeddings', AQUA, '--')]


def fig_alert_budget():
    budgets = np.linspace(.005, .20, 40)
    p_tri, y = triage_level_baseline()
    targets = [('critical_care', 1, 'Critical care'), ('hospital_transfer', 3, 'Transfer to another hospital')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    summary = {}
    for ax, (key, cls, title) in zip(axes, targets):
        truth = (y == cls).astype(int)
        lines = []
        for name, label, color, ls in MODELS:
            z = np.load(PRED / f'{name}.npz')
            assert (z['y'] == y).all()
            curves = np.stack([expected_recall(truth, p[:, cls], budgets) for p in z['p']])
            ax.fill_between(budgets * 100, curves.min(0) * 100, curves.max(0) * 100, color=color, alpha=.12, lw=0)
            ax.plot(budgets * 100, curves.mean(0) * 100, color=color, lw=2, ls=ls)
            lines.append((label, color, curves.mean(0)))
            summary[(key, label)] = float(np.mean([expected_recall(truth, p[:, cls], [.05])[0] for p in z['p']]))
        tri = expected_recall(truth, p_tri[:, cls], budgets)
        ax.plot(budgets * 100, tri * 100, color=GRAY, lw=2, ls=':')
        lines.append(('Triage level only', GRAY, tri))
        summary[(key, 'Triage level alone')] = float(expected_recall(truth, p_tri[:, cls], [.05])[0])
        ax.axvline(5, color=MUTED, lw=1, ls=(0, (2, 2)))
        ax.text(5.3, 3, '5% budget', color=INK2, fontsize=8)
        # direct labels at the right edge, spread to avoid collisions
        ends = sorted([(c[-1] * 100, lab, col) for lab, col, c in lines])
        ys, last = [], -99
        for v, _, _ in ends:
            last = max(v, last + 7); ys.append(last)
        for (v, lab, col), yy in zip(ends, ys):
            ax.annotate(lab, (20, v), (20.6, yy), color=INK2, fontsize=7.5, va='center',
                        arrowprops=dict(arrowstyle='-', color=col, lw=1))
            ax.plot(20, v, 'o', ms=4, color=col)
        prev = truth.sum() / len(truth) * 1000
        k5 = summary[(key, 'XGBoost + ClinicalBERT')]
        t5 = summary[(key, 'Triage level alone')]
        ax.set_title(f'{title}  ·  {prev:.0f} per 1,000 visits', loc='left', fontsize=9.5, pad=16)
        ax.text(0, 1.015, f'At 50 alerts per 1,000 visits: model catches {k5 * prev:.0f}, triage level {t5 * prev:.0f}',
                transform=ax.transAxes, fontsize=8, color=INK2, va='bottom')
        ax.set_xlim(0, 20); ax.set_ylim(0, 100)
        ax.set_xlabel('Visits flagged (% of all visits)')
    axes[0].set_ylabel('Patients in the class who are flagged (%)')
    fig.text(0, -.04, 'NHAMCS validation year 2021 (11,912 visits); lines: mean of 5 seeds, bands: seed range. '
             'Triage level = logistic regression on the nurse triage level (1-5 or missing), fitted on 2020.',
             fontsize=7.5, color=INK2)
    fig.subplots_adjust(wspace=.62)
    save(fig, 'pub_alert_budget_recall')
    return summary


# --- 2. ESI alone vs best model across studies ----------------------------------------------------------
def fig_esi_vs_ml(ours):
    rows = [  # (study, outcome, population / time, acuity-only AUROC, [(model label, AUROC)])
        ('Xie et al. 2022\nMIMIC-IV-ED benchmark', 'Hospitalisation', 'all ED visits · at triage',
         .711, [('gradient boosting', .819)]),
        ('Xie et al. 2022\nMIMIC-IV-ED benchmark', 'ICU within 12 h or death', 'all ED visits · at triage',
         .804, [('gradient boosting', .880)]),
        ('Nguyen, ..., Rose, Chen 2021\nStanford (JAMIA)', 'ICU within 24 h of admission',
         'admitted patients only · at admission order', .67, [('vitals + ESI + demographics', .82), ('+ labs, orders, history', .88)]),
        ('This project\nNHAMCS 2021 validation', 'Critical-care destination', 'all ED visits · at triage',
         ours['tri'], [('XGBoost + ClinicalBERT', ours['model'])]),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.grid(axis='y', visible=False)
    for i, (study, outcome, pop, esi, models) in enumerate(rows[::-1]):
        top = max(v for _, v in models)
        ax.plot([esi, top], [i, i], color=GRID, lw=5, solid_capstyle='round', zorder=1)
        ax.scatter([esi], [i], s=70, color=GRAY, zorder=3, edgecolor=SURFACE, lw=2)
        ax.text(esi - .006, i + .25, f'{esi:.2f}', ha='center', fontsize=8, color=INK2)
        for j, (lab, v) in enumerate(models):
            ax.scatter([v], [i], s=70, color=BLUE if j == len(models) - 1 else '#8fb6ea', zorder=3,
                       edgecolor=SURFACE, lw=2)
            ax.text(v, i - .36 if j == 0 and len(models) > 1 else i + .25, f'{v:.2f}', ha='center', fontsize=8, color=INK2)
        ax.text(top + .012, i, '; '.join(l for l, _ in models), va='center', fontsize=7.5, color=INK2)
        ax.text(.405, i + .12, study, va='center', ha='left', fontsize=8, color=INK, fontweight='bold')
        ax.text(.405, i - .3, f'{outcome} · {pop}', va='center', ha='left', fontsize=7.3, color=INK2)
    ax.set_yticks([]); ax.set_ylim(-.7, len(rows) - .1)
    ax.set_xticks([.65, .7, .75, .8, .85, .9]); ax.set_xlim(.40, 1.02)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('AUROC')
    ax.scatter([], [], s=50, color=GRAY, label='triage acuity (ESI / triage level) alone')
    ax.scatter([], [], s=50, color=BLUE, label='best model')
    ax.legend(loc='upper right', bbox_to_anchor=(1, 1.08), frameon=False, fontsize=8, ncol=2)
    ax.set_title('Triage acuity alone: weak among admitted patients, stronger across all ED visits', loc='left', pad=22)
    fig.text(0, -.03, 'Published values as reported (test sets); ours is the 2021 validation year. Populations and outcomes differ, so '
             'compare within a row, not across rows. Restricting to admitted patients removes the easy negatives, '
             'consistent with acuity scoring 0.67 there and 0.80 across all visits.',
             fontsize=7.5, color=INK2, wrap=True)
    save(fig, 'pub_esi_vs_ml')


# --- 3. prediction timeline -----------------------------------------------------------------------------
def fig_timeline():
    # x axis: hours from ED arrival (schematic; admission order placed at the Stanford mean of 4.9 h)
    rows = [
        ('This project (NHAMCS, MIMIC-IV-ED, MC-MED)', 0.3, None, 'destination from the ED',
         'triage vitals, acuity, complaint text,\nprior visits, comorbidities'),
        ('Xie et al. 2022 (MIMIC-IV-ED benchmark)', 0.3, (None, 12), 'ICU within 12 h of ED departure, or death',
         'triage fields, 10 complaint keywords,\nprior visits, comorbidities'),
        ('Nguyen, ..., Rose, Chen 2021 (Stanford)', 4.9, (4.9, 28.9), 'ICU within 24 h of admission',
         '+ ED labs, vitals over the ED stay,\norder counts'),
        ('Chiacchia, ..., Rose, ... 2026 (Stanford)', 4.9, (4.9, 52.9), 'organ support or death within 48 h',
         '+ longitudinal vital-sign trends'),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.grid(False)
    ax.set_xlim(-1, 56); ax.set_ylim(-.8, len(rows) + .25)
    for x, lab, ha in [(0.3, 'triage ', 'right'), (4.9, ' admission order (~4.9 h, Stanford mean)', 'left')]:
        ax.axvline(x, color=GRID, lw=1, zorder=0)
        ax.text(x, len(rows) - .05, lab, ha=ha, fontsize=7.5, color=INK2, va='bottom')
    for i, (name, t, window, outcome, info) in enumerate(rows[::-1]):
        ours = name.startswith('This project')
        col = BLUE if ours else ORANGE
        ax.add_patch(FancyBboxPatch((-.6, i - .17), t + .6, .34, boxstyle='round,pad=0,rounding_size=.12',
                                    color=col, alpha=.25, lw=0))
        ax.scatter([t], [i], marker='D', s=46, color=col, zorder=3, edgecolor=SURFACE, lw=1.5)
        if window:
            a = t if window[0] is None else window[0]
            ax.plot([a, window[1]], [i, i], color=col, lw=2.5, solid_capstyle='round')
            ax.text(window[1] + .5, i, outcome, va='center', fontsize=7.5, color=INK2)
        else:
            ax.text(t + 1, i, outcome + ' (home / ICU / ward / transfer)', va='center', fontsize=7.5, color=INK2)
        ax.text(-1, i + .37, name, fontsize=8, fontweight='bold', color=INK)
        ax.text(14 if window and window[1] < 20 else 6, i - .38, 'inputs: ' + info.replace('\n', ' '),
                fontsize=7, color=MUTED, va='center')
    ax.set_yticks([])
    ax.set_xticks([0, 12, 24, 36, 48]); ax.set_xlabel('Hours after ED arrival (schematic)')
    ax.scatter([], [], marker='D', color=INK2, label='prediction time'); ax.plot([], [], color=INK2, lw=2.5, label='outcome window')
    ax.legend(loc='lower right', frameon=False, fontsize=8, ncol=2)
    ax.set_title('Earlier prediction means less information: we predict at triage, the Stanford models at admission', loc='left')
    save(fig, 'pub_prediction_timeline')


# --- 4. missingness -------------------------------------------------------------------------------------
def fig_missingness():
    tr = pd.read_csv(ROOT / 'data/processed_v2/2020.csv')
    crit = tr.label == 1
    fields = [('TEMPF', 'temperature'), ('PULSE', 'heart rate'), ('BPSYS', 'blood pressure'), ('POPCT', 'SpO2'),
              ('IMMEDR', 'triage level'), ('PAINSCALE', 'pain score')]
    nh = [(lab, tr.loc[crit, c].isna().mean() * 100, tr.loc[~crit, c].isna().mean() * 100) for c, lab in fields]
    audit = json.loads((ROOT / 'results' / 'mimic_cohort_demo.json').read_text())
    im = audit['informative_missingness']
    n = audit['classes']
    others = lambda d: sum(d[k] * n[k] for k in d if k != 'critical_care') / sum(n[k] for k in d if k != 'critical_care')
    pain = im['pain_status']
    nonrep = {k: v for k, v in pain.get('not_reportable', {}).items()}
    tot = {c: sum(pain[s].get(c, 0) for s in pain) for c in audit['classes']}
    mm = [('any triage vital', im['any_vital_missing']['critical_care'] * 100, others(im['any_vital_missing']) * 100),
          ('acuity (ESI)', im['acuity_missing']['critical_care'] * 100, others(im['acuity_missing']) * 100),
          ('pain not reportable\n("unable", "UA", "ett")', nonrep.get('critical_care', 0) / tot['critical_care'] * 100,
           sum(nonrep.get(c, 0) for c in tot if c != 'critical_care') / sum(tot[c] for c in tot if c != 'critical_care') * 100)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={'width_ratios': [5, 4]})
    for ax, data, title in [(axes[0], nh, f'NHAMCS 2020 training year ({len(tr):,} visits)'),
                            (axes[1], mm, f'MIMIC-IV-ED demo ({audit["included"]} stays; illustrative only)')]:
        ax.grid(axis='y', visible=False)
        for i, (lab, a, b) in enumerate(data[::-1]):
            ax.plot([b, a], [i, i], color=GRID, lw=4, solid_capstyle='round', zorder=1)
            ax.scatter([b], [i], s=55, color=GRAY, zorder=3, edgecolor=SURFACE, lw=1.5)
            ax.scatter([a], [i], s=55, color=ORANGE, zorder=3, edgecolor=SURFACE, lw=1.5)
            ax.text(max(a, b) + 2.5, i, f'{a:.0f}% vs {b:.0f}%', va='center', fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(data))); ax.set_yticklabels([d[0] for d in data[::-1]])
        ax.set_xlim(0, max(max(d[1], d[2]) for d in data) * 1.35)
        ax.set_title(title, loc='left', fontsize=9)
        ax.set_xlabel('Missing at triage (% of visits)')
    axes[0].scatter([], [], color=ORANGE, label='critical-care patients'); axes[0].scatter([], [], color=GRAY, label='everyone else')
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc='upper right', ncol=2,
               bbox_to_anchor=(1, 1.05))
    fig.suptitle('Critical-care patients are more often missing triage data, so missingness carries signal',
                 x=0.01, ha='left', fontsize=10, fontweight='bold', y=1.04)
    fig.text(0, -.09, 'NHAMCS: modest gaps for temperature and pain; triage level is missing for a third of all visits, '
             'regardless of outcome. MIMIC demo: large gaps, but only 52 critical-care stays.\n'
             'Our pipelines keep missing-value indicators and a missing-acuity category; the public MIMIC benchmark drops '
             'stays with missing acuity.', fontsize=7.5, color=INK2)
    fig.subplots_adjust(wspace=.75)
    save(fig, 'pub_missingness')


# --- 5. data sources ------------------------------------------------------------------------------------
def fig_data_sources():
    cols = ['triage\nvitals', 'acuity\n(ESI)', 'complaint\nfree text', 'coded\nreason', 'pain\nscore',
            'prior\nvisits', 'comor-\nbidities', 'labs (post-\ntriage)', 'continuous\nmonitoring', 'ICU\ndestination',
            'transfer\ndestination']
    Y, P, N, Q = 'yes', 'partial', 'no', 'unknown'
    rows = [
        ('NHAMCS 2020-22\nnational survey · public', '22,978 visits (2020-21 cohort)',
         [Y, Y, N, Y, Y, P, Y, N, N, Y, Y], ['', 'missing 34%', '', '3-5 codes', '', '72-h revisit flag',
                                               'checkboxes', '', '', '', '']),
        ('MIMIC-IV-ED 2011-19\nBoston · PhysioNet', '~425,000 stays',
         [Y, Y, Y, N, Y, Y, Y, Y, P, Y, Y], ['', '', '', '', '', '', 'ICD codes', '', 'ED vitals table', 'via transfers', '']),
        ('MC-MED 2020-22\nStanford ED · PhysioNet', '118,385 visits',
         [Y, Y, Y, N, N, P, Y, Y, Y, Y, N], ['', '', '', '', '', 'in-dataset only', 'problem list', '', 'waveforms',
                                             'ED_dispo', '']),
        ('STARR (Nguyen 2021)\nStanford · IRB', '41,654 admissions',
         [Y, Y, Q, Q, Q, Y, Y, Y, Q, Y, Q], ['', '', '', '', '', '', 'prior dx', '', '', '', '']),
    ]
    shade = {Y: '#2a78d6', P: '#a9c8ef', N: '#f1f0ec', Q: SURFACE}
    glyph = {Y: '✓', P: '◐', N: '–', Q: '?'}
    fig, ax = plt.subplots(figsize=(12, 4.0))
    ax.grid(False); ax.set_xlim(-3.2, len(cols)); ax.set_ylim(-.6, len(rows) + .9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    for j, c in enumerate(cols):
        ax.text(j + .5, len(rows) + .1, c, ha='center', va='bottom', fontsize=7.5, color=INK2)
    for i, (name, size, vals, notes) in enumerate(rows[::-1]):
        ax.text(-3.1, i + .62, name, fontsize=8, fontweight='bold', va='center', color=INK)
        ax.text(-3.1, i + .2, size, fontsize=7.3, va='center', color=INK2)
        for j, (v, note) in enumerate(zip(vals, notes)):
            ax.add_patch(FancyBboxPatch((j + .06, i + .08), .88, .84, boxstyle='round,pad=0,rounding_size=.06',
                                        facecolor=shade[v], edgecolor=GRID if v == Q else SURFACE, lw=1))
            ax.text(j + .5, i + .58, glyph[v], ha='center', va='center', fontsize=10,
                    color='white' if v == Y else INK2)
            if note:
                ax.text(j + .5, i + .24, note, ha='center', va='center', fontsize=5.6,
                        color='white' if v == Y else INK2)
    ax.text(-3.1, -.45, '✓ recorded   ◐ partial   – not recorded   ? not reported in the paper. '
            'Labs exist in three sources but only after triage, so they are not triage-time features.',
            fontsize=7.3, color=INK2)
    ax.set_title('What each dataset can tell a triage model', loc='left', x=0.0)
    save(fig, 'pub_data_sources')


def main():
    summary = fig_alert_budget()
    p_tri, y = triage_level_baseline()
    z = np.load(PRED / 'xgb_multihot+clinicalbert.npz')
    ours = {'tri': roc_auc_score(y == 1, p_tri[:, 1]), 'model': float(np.mean([roc_auc_score(y == 1, p[:, 1]) for p in z['p']]))}
    fig_esi_vs_ml(ours)
    fig_timeline()
    fig_missingness()
    fig_data_sources()
    out = {'recall_at_5pct': {f'{k[0]} | {k[1]}': round(v, 4) for k, v in summary.items()},
           'critical_care_auroc': {k: round(v, 4) for k, v in ours.items()}}
    (ROOT / 'results' / 'publication_figures.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
