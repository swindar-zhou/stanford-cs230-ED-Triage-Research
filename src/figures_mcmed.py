"""Nature-style figures for the MC-MED (Stanford) and MIMIC -> Stanford results. Writes reports/figures/mcmed_fig*.{pdf,png}.

    python -m src.figures_mcmed                 # validation figures (dots: seed mean, bars: seed SD)
    python -m src.figures_mcmed --split test    # locked test figures, *_test.{pdf,png} (bars: patient bootstrap 95% CI)

Reads only the aggregate exports copied back from AWS (no visit-level data):
  results/mcmed_export/results/            mcmed_profile.json, mimic_mcmed*/metrics_validation.csv
  results/mimic_external_export/results/   mimic_full_external_mcmed/metrics_validation.csv
  results/locked_test_export/results/      bootstrap_test/{ci,contrasts}.csv (test mode only; scored once under
                                           the locked protocol, tag locked-test-ehr-v1)

Style follows Nature's figure guide: Arial, 5-7 pt text, bold lowercase panel letters, 0.5 pt axes,
single (89 mm) or double (183 mm) column width, vector PDF with embedded fonts. Colours are the Alora brand colours
(purple, coral, deep violet) plus a neutral grey, checked for colour-blind separation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'reports' / 'figures'
MC = ROOT / 'results' / 'mcmed_export' / 'results'
EXT = ROOT / 'results' / 'mimic_external_export' / 'results'
CORE = ROOT / 'results' / 'core_control_export' / 'results' / 'mimic_mcmed_core_features' / 'metrics_validation.csv'
TEST = ROOT / 'results' / 'locked_test_export' / 'results' / 'bootstrap_test'
SPLIT = 'validation'
VALIDATION_SOURCES = {  # bootstrap run name -> (metrics file, site filter)
    'stanford_patient': (MC / 'mimic_mcmed' / 'metrics_validation.csv', None),
    'stanford_temporal': (MC / 'mimic_mcmed_temporal_split' / 'metrics_validation.csv', None),
    'stanford_obs_exclude': (MC / 'mimic_mcmed_obs_exclude' / 'metrics_validation.csv', None),
    'stanford_core_features': (CORE, None),
    'mimic_internal': (EXT / 'mimic_full_external_mcmed' / 'metrics_validation.csv', 'full'),
    'mimic_to_stanford': (EXT / 'mimic_full_external_mcmed' / 'metrics_validation.csv', 'mcmed'),
}
MM = 1 / 25.4
SINGLE, DOUBLE = 89 * MM, 183 * MM

# Colours follow the Alora AI site (call-alora.com): purple #8e6bbf primary, coral #eb8457 accent, plum ink
# #1e0f2b. The three categorical slots pass the colour-blind checks all-pairs (worst CVD dE 15.5, normal dE 15.9);
# coral is below 3:1 contrast on white, so every coral mark carries a value label or a table row.
INK, INK2, MUTED, LIGHT = '#1e0f2b', '#4a3d58', '#8a8094', '#ddd5e6'
PRIMARY, ACCENT, DEEP, GREY = '#8e6bbf', '#eb8457', '#5b3f8f', '#a59fae'
RAMP = ['#ece4f6', '#c3aee0', '#8e6bbf', '#3b2560']          # one-hue ramp, light -> dark, for ordered destinations
BAND = '#f7f4fa'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6, 'axes.titlesize': 6.5, 'axes.labelsize': 6, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
    'legend.fontsize': 5.5, 'axes.linewidth': .5, 'xtick.major.width': .5, 'ytick.major.width': .5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'text.color': INK, 'axes.titleweight': 'normal',
    'axes.titlelocation': 'left', 'legend.frameon': False, 'lines.linewidth': .8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 600,
    'figure.facecolor': 'white', 'axes.facecolor': 'white'})

ARMS = {  # display order, bottom (baseline) to top; label
    'acuity_only': 'ESI only (nurse triage)',
    'text': 'MLP, complaint text only',
    'xgb_tabular': 'XGBoost, tabular',
    'xgb_keywords': 'XGBoost + complaint keywords',
    'tabular': 'MLP, tabular',
    'xgb_text': 'XGBoost + ClinicalBERT text',
    'fusion_bert': 'Fusion, general BERT',
    'fusion': 'Fusion, ClinicalBERT',
}


def panel(ax, letter, x=-0.02, y=1.0):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    name += '_test' if SPLIT == 'test' else ''
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'{name}.{ext}', bbox_inches='tight', pad_inches=.02)
    plt.close(fig)
    print('wrote', FIG / f'{name}.pdf')


def metrics(path, site=None):
    m = pd.read_csv(path)
    m = m[m.subset == 'all']
    if site:
        m = m[m.site == site]
    return m.pivot_table(index='arm', columns=['target', 'metric'], values=['value', 'seed_sd'])


def table(run):
    """Per-arm metrics for one evaluation set. Validation: seed means (+ seed SD). Test: estimate on seed-mean
    probabilities with patient-bootstrap 95% CI (columns value, lo, hi)."""
    if SPLIT == 'validation':
        return metrics(*VALIDATION_SOURCES[run])
    c = pd.read_csv(TEST / 'ci.csv')
    c = c[c.run == run].rename(columns={'estimate': 'value', 'ci_low': 'lo', 'ci_high': 'hi'})
    return c.pivot_table(index='arm', columns=['target', 'metric'], values=['value', 'lo', 'hi'])


def xerr(t, arms, target, metric):
    v = t[('value', target, metric)].reindex(arms).values
    if ('lo', target, metric) in t.columns:
        return np.vstack([v - t[('lo', target, metric)].reindex(arms).values, t[('hi', target, metric)].reindex(arms).values - v])
    return t[('seed_sd', target, metric)].reindex(arms).fillna(0).values


def fig1_profile():
    p = json.loads((MC / 'mcmed_profile.json').read_text())
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 100 * MM), gridspec_kw={'wspace': .95, 'hspace': .8})

    # a  destination mix vs national
    ax = axes[0, 0]
    dest = ['Discharge', 'Observation', 'Inpatient', 'ICU', 'Transfer']
    mc = [p['destination_mix'][d]['share'] if d in p['destination_mix'] else np.nan for d in dest]
    nh_s = p['nhamcs_reference']['share']
    nh = [nh_s['community_discharge'], np.nan, nh_s['other_inpatient'], nh_s['critical_care'], nh_s['hospital_transfer']]
    y = np.arange(len(dest))[::-1]
    h = .36
    ax.barh(y + h / 2, np.array(mc) * 100, h, color=PRIMARY, label='Stanford (MC-MED)')
    ax.barh(y - h / 2, np.array(nh) * 100, h, color=GREY, label='US national (NHAMCS 2020-21)')
    for yi, a, b in zip(y, mc, nh):
        for off, v in ((h / 2, a), (-h / 2, b)):
            ax.text((0 if np.isnan(v) else v * 100) + 1.5, yi + off, 'not recorded' if np.isnan(v) else f'{v * 100:.1f}',
                    va='center', fontsize=5, color=MUTED if np.isnan(v) else INK2)
    ax.set_yticks(y, dest)
    ax.set_xlim(0, 100); ax.set_xlabel('Share of ED visits (%)')
    ax.legend(ncol=1, loc='lower left', bbox_to_anchor=(-0.02, 1.0), handlelength=.8, handletextpad=.3, borderaxespad=0)
    ax.set_title('Disposition mix', pad=24)
    panel(ax, 'a', x=-0.38, y=1.2)

    # b  destination by ESI level (row shares)
    ax = axes[0, 1]
    levels = ['ESI 1', 'ESI 2', 'ESI 3', 'ESI 4']
    order = ['Discharge', 'Observation', 'Inpatient', 'ICU']
    tab = pd.DataFrame({lv: [p['esi_by_destination'][lv][d] or 0 for d in order] for lv in levels}, index=order).T
    shares = tab.div(tab.sum(1), axis=0) * 100
    left = np.zeros(len(levels)); yy = np.arange(len(levels))[::-1]
    for d, c in zip(order, RAMP):
        ax.barh(yy, shares[d], left=left, color=c, edgecolor='white', linewidth=.4, label=d, height=.7)
        left += shares[d].values
    ax.set_yticks(yy, [f'{lv}\n(n={tab.loc[lv].sum():,})' for lv in levels])
    ax.set_xlim(0, 100); ax.set_xlabel('Share of visits at that triage level (%)')
    ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(-0.02, 1.0), handlelength=.8, columnspacing=.7,
              handletextpad=.3, borderaxespad=0)
    ax.set_title('Disposition by triage level', pad=24)
    panel(ax, 'b', x=-0.32, y=1.2)

    # c  triage-disposition mismatch
    ax = axes[0, 2]
    tm = p['triage_mismatch']
    labels = ['ICU patients triaged\nESI 3-5 (under-triage)', 'ESI 1-2 patients\ndischarged home',
              'ESI 3 patients admitted,\nobserved or to ICU']
    vals = [tm['icu_triaged_esi_3_to_5'], tm['esi_1_2_discharged'], tm['esi_3_admitted_or_icu']]
    yy = np.arange(3)[::-1]
    ax.barh(yy, np.array(vals) * 100, .55, color=PRIMARY)
    for yi, v in zip(yy, vals):
        ax.text(v * 100 + 1.5, yi, f'{v * 100:.1f}%', va='center', fontsize=5.5)
    ax.set_yticks(yy, labels); ax.set_xlim(0, 50); ax.set_xlabel('Share (%)')
    ax.set_title('ESI and disposition disagree', pad=24)
    panel(ax, 'c', x=-0.62, y=1.2)

    # d  ESI-only discrimination vs published
    ax = axes[1, 0]
    ea = p['esi_only_auroc']
    rows = [('ICU vs all others', ea['icu_vs_rest_all_visits'], ea['published_for_comparison']['xie_2022_all_visits_critical'],
             'Xie 2022, MIMIC'),
            ('ICU among admitted', ea['icu_among_admitted'], ea['published_for_comparison']['nguyen_2021_admitted_icu'],
             'Nguyen 2021, Stanford'),
            ('Admitted vs discharged', ea['admitted_or_icu_vs_discharge'], np.nan, '')]
    yy = np.arange(len(rows))[::-1]
    for yi, (lab, ours, pub, src) in zip(yy, rows):
        if not np.isnan(pub):
            ax.plot([pub, ours], [yi, yi], color=LIGHT, lw=1.2, zorder=1)
            ax.scatter(pub, yi, s=14, color=ACCENT, zorder=2, edgecolor='white', linewidth=.4)
            ax.text(pub, yi - .25, src, ha='center', va='top', fontsize=4.8, color=INK2)
        ax.scatter(ours, yi, s=14, color=PRIMARY, zorder=3, edgecolor='white', linewidth=.4)
        ax.text(max(ours, 0 if np.isnan(pub) else pub) + .008, yi, f'{ours:.2f}', ha='left', va='center', fontsize=5, color=INK2)
    ax.scatter([], [], s=14, color=PRIMARY, label='MC-MED (this study)')
    ax.scatter([], [], s=14, color=ACCENT, label='Published')
    ax.set_yticks(yy, [r[0] for r in rows]); ax.set_ylim(-.8, 2.6)
    ax.set_xlim(.5, .9); ax.set_xlabel('AUROC of ESI alone')
    ax.legend(loc='lower right', handletextpad=.2, borderaxespad=0, bbox_to_anchor=(1.02, 0))
    ax.set_title('ESI alone vs published', pad=4)
    panel(ax, 'd', x=-0.38)

    # e  72-h return after discharge, by ESI
    ax = axes[1, 1]
    bb = p['bounce_back_after_discharge']
    lv = ['ESI 2', 'ESI 3', 'ESI 4']
    v = [bb['by_esi_returned_72h_admitted'][l] * 100 for l in lv]
    ax.bar(np.arange(3), v, .55, color=PRIMARY)
    for i, x in enumerate(v):
        ax.text(i, x + .08, f'{x:.1f}', ha='center', va='bottom', fontsize=5.5)
    ax.axhline(bb['returned_within_72h_and_admitted'] * 100, color=MUTED, lw=.5, ls=(0, (2, 2)))
    ax.text(2.45, bb['returned_within_72h_and_admitted'] * 100 + .07, 'all discharges', ha='right', fontsize=5,
            color=MUTED)
    ax.set_xticks(np.arange(3), lv); ax.set_ylim(0, 3.2)
    ax.set_ylabel('Discharged, back within 72 h\nand admitted (%)')
    ax.set_title('Return within 72 h, then admitted', pad=4)
    panel(ax, 'e', x=-0.32)

    # f  missing triage data by destination
    ax = axes[1, 2]
    md = p['missingness_by_destination']
    v = [md[d]['any_triage_vital_missing'] * 100 for d in order]
    ax.bar(np.arange(4), v, .55, color=RAMP)
    for i, x in enumerate(v):
        ax.text(i, x + .2, f'{x:.1f}', ha='center', va='bottom', fontsize=5.5)
    ax.set_xticks(np.arange(4), ['Disch.', 'Obs.', 'Inpatient', 'ICU']); ax.set_ylim(0, 13)
    ax.set_ylabel('Any triage vital sign missing (%)')
    ax.set_title('Missing triage vitals', pad=4)
    panel(ax, 'f', x=-0.32)

    fig.align_ylabels(axes[1, :])
    save(fig, 'mcmed_fig1_profile')


def dotplot(ax, tables, target, metric, colours, labels, xlim, ref=None):
    arms = list(ARMS)
    yy = np.arange(len(arms))
    n = len(tables)
    offs = np.linspace(-.22, .22, n) if n > 1 else [0]
    for t, c, lab, off in zip(tables, colours, labels, offs):
        v = t[('value', target, metric)].reindex(arms).values
        ax.errorbar(v, yy + off, xerr=xerr(t, arms, target, metric), fmt='o', ms=2.6, color=c, mec='white', mew=.3, elinewidth=.5,
                    capsize=0, label=lab)
    for yi in yy[::2]:
        ax.axhspan(yi - .5, yi + .5, color=BAND, zorder=0, lw=0)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=.5, ls=(0, (2, 2)))
    ax.set_xlim(*xlim); ax.set_ylim(-.6, len(arms) - .4)
    ax.set_yticks(yy, [ARMS[a] for a in arms])


def fig2_stanford_models():
    settings = [('stanford_patient', 'Patient split (primary)', PRIMARY),
                ('stanford_temporal', 'Temporal split', ACCENT),
                ('stanford_obs_exclude', 'Observation stays excluded', DEEP)]
    tabs = [table(r) for r, _, _ in settings]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 62 * MM), sharey=True, gridspec_kw={'wspace': .2})
    spec = [('admission_or_transfer', 'auroc', 'Admission AUROC', (.65, .9)),
            ('critical_care', 'auroc', 'ICU AUROC', (.75, .95)),
            ('critical_care', 'auprc', 'ICU AUPRC', (0, .5))]
    for i, (ax, (tg, mt, xl, lim)) in enumerate(zip(axes, spec)):
        dotplot(ax, tabs, tg, mt, [s[2] for s in settings], [s[1] for s in settings], lim,
                ref=p_icu() if mt == 'auprc' else None)
        ax.set_xlabel(xl)
        panel(ax, 'abc'[i], x=-0.03 if i else -0.62)
        if i:
            ax.tick_params(axis='y', length=0)
    axes[2].text(p_icu() + .01, 7.35, 'prevalence', fontsize=5, color=MUTED, va='center')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls='none', marker='o', ms=3, color=c, mec='white', mew=.3) for _, _, c in settings]
    fig.legend(handles, [s[1] for s in settings], loc='upper center', bbox_to_anchor=(.55, -0.02), ncol=3,
               handletextpad=.1, columnspacing=1.5)
    save(fig, 'mcmed_fig2_stanford_models')


def p_icu():
    p = json.loads((MC / 'mcmed_profile.json').read_text())
    return p['destination_mix']['ICU']['share']


def fig3_cross_site():
    t_mimic = table('mimic_internal')
    t_ext = table('mimic_to_stanford')
    t_full = table('stanford_patient')
    t_stan = table('stanford_core_features') if CORE.exists() else t_full          # same shared features as the external run
    ref_label = ('Trained and tested on Stanford, same features' if CORE.exists()
                 else 'Trained and tested on Stanford (reference)')
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 62 * MM), sharey=True, gridspec_kw={'wspace': .2})
    spec = [('admission_or_transfer', 'auroc', 'Admission AUROC', (.65, .9)),
            ('critical_care', 'auroc', 'ICU AUROC', (.75, .95)),
            ('critical_care', 'auprc', 'ICU AUPRC', (0, .62))]
    arms = list(ARMS); yy = np.arange(len(arms))
    for i, (ax, (tg, mt, xl, lim)) in enumerate(zip(axes, spec)):
        a = t_mimic[('value', tg, mt)].reindex(arms).values
        b = t_ext[('value', tg, mt)].reindex(arms).values
        s = t_stan[('value', tg, mt)].reindex(arms).values
        for yi in yy[::2]:
            ax.axhspan(yi - .5, yi + .5, color=BAND, zorder=0, lw=0)
        for yi, x0, x1 in zip(yy, a, b):
            ax.annotate('', xy=(x1, yi), xytext=(x0, yi),
                        arrowprops=dict(arrowstyle='-|>', color=LIGHT, lw=.8, mutation_scale=5, shrinkA=2, shrinkB=2))
        ax.scatter(a, yy, s=11, color=GREY, zorder=3, edgecolor='white', linewidth=.3,
                   label='Trained and tested on MIMIC (Boston)')
        ax.scatter(b, yy, s=11, color=PRIMARY, zorder=4, edgecolor='white', linewidth=.3,
                   label='Trained on MIMIC, tested on Stanford')
        ax.scatter(s, yy, s=13, facecolor='none', edgecolor=ACCENT, linewidth=.7, zorder=5,
                   label=ref_label)
        if CORE.exists():
            f = t_full[('value', tg, mt)].reindex(arms).values
            ax.scatter(f, yy, s=14, marker='|', color=DEEP, linewidth=.8, zorder=6,
                       label='Trained and tested on Stanford, all features')
        if mt == 'auprc':
            ax.axvline(p_icu(), color=MUTED, lw=.5, ls=(0, (2, 2)))
            ax.text(p_icu() + .01, 7.35, 'Stanford prevalence', fontsize=5, color=MUTED, va='center')
        ax.set_xlim(*lim); ax.set_ylim(-.6, len(arms) - .4); ax.set_xlabel(xl)
        ax.set_yticks(yy, [ARMS[x] for x in arms])
        panel(ax, 'abc'[i], x=-0.03 if i else -0.62)
        if i:
            ax.tick_params(axis='y', length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.55, -0.02), ncol=2, handletextpad=.1, columnspacing=1.5)
    save(fig, 'mcmed_fig3_cross_site')


def fig4_transfer_gap():
    """Single-column summary: AUROC lost moving MIMIC -> Stanford, by input type."""
    t_mimic, t_ext = table('mimic_internal'), table('mimic_to_stanford')
    groups = [('acuity_only', 'ESI only'), ('xgb_tabular', 'Tabular'), ('fusion', 'Tabular + text'),
              ('text', 'Text only')]
    fig, ax = plt.subplots(figsize=(SINGLE, 52 * MM))
    x = np.arange(len(groups)); w = .36
    for off, tg, lab, c in ((-w / 2, 'admission_or_transfer', 'Admission', PRIMARY), (w / 2, 'critical_care', 'ICU', ACCENT)):
        d = [t_ext.loc[a, ('value', tg, 'auroc')] - t_mimic.loc[a, ('value', tg, 'auroc')] for a, _ in groups]
        ax.bar(x + off, d, w, color=c, label=lab)
        for xi, v in zip(x + off, d):
            ax.text(xi, v - .003, f'{v:+.3f}'.replace('-', '\u2212'), ha='center', va='top', fontsize=5)
    ax.axhline(0, color=INK, lw=.5)
    ax.set_xticks(x, [g[1] for g in groups]); ax.tick_params(axis='x', length=0)
    ax.spines['bottom'].set_visible(False)
    ax.set_ylim(-.12, .01); ax.set_ylabel('Change in AUROC\n(Stanford external - MIMIC internal)')
    ax.legend(loc='lower left', ncol=2, handlelength=.8, borderaxespad=0)
    save(fig, 'mcmed_fig4_transfer_gap')


def fig5_gap_decomposition():
    """Split the Stanford-internal (all features) vs MIMIC-external gap into feature loss and site shift."""
    if not CORE.exists():
        return
    t_full, t_core, t_ext = table('stanford_patient'), table('stanford_core_features'), table('mimic_to_stanford')
    gap = None
    if SPLIT == 'test':  # paired bootstrap CI of the full gap (same Stanford test visits for all three models)
        gap = pd.read_csv(TEST / 'contrasts.csv').set_index(['contrast', 'target', 'metric'])
    groups = [('acuity_only', 'ESI only'), ('xgb_tabular', 'XGBoost,\ntabular'), ('tabular', 'MLP,\ntabular'),
              ('xgb_text', 'XGBoost +\ntext'), ('fusion', 'Fusion,\nClinicalBERT'), ('text', 'Text only')]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 58 * MM), sharey=True, gridspec_kw={'wspace': .08})
    x = np.arange(len(groups))
    for i, (ax, (tg, title)) in enumerate(zip(axes, [('admission_or_transfer', 'Admission AUROC'),
                                                     ('critical_care', 'ICU AUROC')])):
        v = lambda t, a: t.loc[a, ('value', tg, 'auroc')]
        feat = np.array([v(t_full, a) - v(t_core, a) for a, _ in groups])     # lost by dropping history/comorbidity/pain
        site = np.array([v(t_core, a) - v(t_ext, a) for a, _ in groups])      # lost by training in Boston
        # Diverging stack: losses stack down from zero, the rare small gains (e.g. text only, where dropping
        # history changes nothing) stack up from zero, so no segment crosses the baseline.
        down, up = np.zeros(len(x)), np.zeros(len(x))
        for part, colour, label in [(-feat, PRIMARY, 'Fewer features (Stanford, all \u2192 shared features)'),
                                    (-site, ACCENT, 'Different hospital (Stanford-trained \u2192 MIMIC-trained)')]:
            bottom = np.where(part < 0, down, up)
            ax.bar(x, part, .6, bottom=bottom, color=colour, edgecolor='white', linewidth=.4, label=label)
            down, up = np.where(part < 0, down + part, down), np.where(part < 0, up, up + part)
        for xi, fv, sv, lo, (a, _) in zip(x, feat, site, down, groups):
            net = -(fv + sv)
            if gap is not None:  # contrast is (Stanford all features - MIMIC model): flip sign to "change"
                g = gap.loc[(f'full gap: {a}', tg, 'auroc')]
                ax.errorbar(xi, net, yerr=[[net + g.ci_high], [-g.ci_low - net]], fmt='none', ecolor=INK,
                            elinewidth=.5, capsize=1.2, capthick=.5, zorder=5)
                lo = min(lo, -g.ci_high)
            txt = '0.000' if abs(net) < .0005 else f'{net:+.3f}'.replace('-', '\u2212')
            ax.text(xi, lo - .004, txt, ha='center', va='top', fontsize=5)
        ax.axhline(0, color=INK, lw=.5)
        ax.set_xticks(x, [g[1] for g in groups]); ax.tick_params(axis='x', length=0)
        ax.spines['bottom'].set_visible(False)
        ax.set_title(title, pad=4)
        panel(ax, 'ab'[i], x=-0.02 if i else -0.16)
    axes[0].set_ylabel('AUROC change vs Stanford model\nwith all features')
    lo = min(ax.get_ylim()[0] for ax in axes)
    axes[0].set_ylim(lo - .01, .01)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, -0.02), ncol=2, handlelength=.8)
    save(fig, 'mcmed_fig5_gap_decomposition')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    SPLIT = ap.parse_args().split
    if SPLIT == 'validation':
        fig1_profile()  # cohort profile does not depend on the split
    fig2_stanford_models()
    fig3_cross_site()
    fig4_transfer_gap()
    fig5_gap_decomposition()
