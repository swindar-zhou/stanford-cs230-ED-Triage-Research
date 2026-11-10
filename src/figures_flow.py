"""Digestible figures: patient-flow Sankey, per-1,000-visits icon array, step-by-step alert pipeline.

Validation 2021 only. Uses unweighted logistic regression (best transfer ranking) at a 5% alert budget.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Circle
from matplotlib.path import Path as MPath
from .build_cohort import ROOT
from .budget_eval import PRIVATE

FIG = ROOT / 'reports' / 'figures'
INK, MUTED = '#2E1342', '#6B6478'
DEST = {0: ('Discharged home', '#9AA5B1'), 1: ('Critical care', '#2E5EAA'),
        2: ('Other inpatient', '#7B4FB3'), 3: ('Transferred out', '#C0392B')}
plt.rcParams.update({'font.size': 9, 'figure.dpi': 160})


def load(model='lr_ce', budget=.05, target=3, path=None):
    d = np.load(path or PRIVATE / f'{model}_validation.npz')
    y, p = d['y'], d['p'][0]
    val = pd.read_csv(ROOT / 'data/processed/2021.csv')
    if path is None:
        assert (val.label.to_numpy() == y).all()
    k = int(round(budget * len(y)))
    alert = np.zeros(len(y), bool); alert[np.argsort(-p[:, target], kind='stable')[:k]] = True
    tri = val.IMMEDR.map({1: 'Immediate / emergent (1-2)', 2: 'Immediate / emergent (1-2)', 3: 'Urgent (3)',
                          4: 'Semi / non-urgent (4-5)', 5: 'Semi / non-urgent (4-5)'}).fillna('Triage level missing')
    return y, alert, tri.to_numpy(), k


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=.35):
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), fc=color, ec='none', alpha=alpha))


def sankey(data=None, dest=None, target=3, alert_label='Transfer alert', target_label='Transferred out',
           noun='transfers', title='Patient flow, validation 2021 (11,912 adult ED visits): triage → transfer alert → actual destination',
           out='flow_sankey.png'):
    y, alert, tri, k = data or load()
    DEST_ = dest or DEST
    n = len(y)
    cols = [
        ('Triage level', ['Immediate / emergent (1-2)', 'Urgent (3)', 'Semi / non-urgent (4-5)', 'Triage level missing'], tri),
        ('Model at 5% budget', [alert_label, 'No alert'], np.where(alert, alert_label, 'No alert')),
        ('Actual destination', [DEST_[i][0] for i in DEST_], np.array([DEST_[v][0] for v in y])),
    ]
    node_color = {alert_label: '#E07A2F', 'No alert': '#C9C3D6', 'Triage level missing': '#D9D9D9',
                  'Immediate / emergent (1-2)': '#4A2C7A', 'Urgent (3)': '#8E6CC7', 'Semi / non-urgent (4-5)': '#C9B8E8',
                  **{v[0]: v[1] for v in DEST_.values()}}
    gap, H, W = .025, 1.0, .03
    xs = [0, .45, .9]
    # node positions (scaled to total height H with gaps)
    pos = []
    for (_, nodes, vals), x in zip(cols, xs):
        scale = (H - gap * (len(nodes) - 1)) / n
        top, d = H, {}
        for node in nodes:
            h = (vals == node).sum() * scale
            d[node] = [top, top - h, top, top]  # top, bottom, out-cursor, in-cursor
            top -= h + gap
        pos.append((d, scale))
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for i in range(2):
        (_, a_nodes, a_vals), (_, b_nodes, b_vals) = cols[i], cols[i + 1]
        (da, sa), (db, sb) = pos[i], pos[i + 1]
        for a in a_nodes:
            for b in b_nodes:
                m = ((a_vals == a) & (b_vals == b)).sum()
                if not m:
                    continue
                ha, hb = m * sa, m * sb
                colr = node_color[b] if i == 1 else node_color[a]
                hl = (i == 0 and b == alert_label) or (i == 1 and a == alert_label) or b == target_label
                ribbon(ax, xs[i] + W, da[a][2], da[a][2] - ha, xs[i + 1], db[b][3], db[b][3] - hb, colr,
                       .55 if hl else .22)
                da[a][2] -= ha; db[b][3] -= hb
    for (col_title, nodes, vals), x, (d, _) in zip(cols, xs, pos):
        ax.text(x + W / 2, H + .06, col_title, ha='center', fontweight='bold', color=INK, fontsize=10)
        last = H + 1
        for node in nodes:
            t, b = d[node][:2]
            centre = min((t + b) / 2, last - .085); last = centre
            ax.add_patch(plt.Rectangle((x, b), W, t - b, color=node_color[node]))
            cnt = (vals == node).sum()
            label = f'{node}\n{cnt:,} ({100 * cnt / n:.1f}%)'
            if x == xs[-1]:
                ax.text(x + W + .01, centre, label, va='center', fontsize=8, color=INK)
            elif x == xs[0]:
                ax.text(x - .01, centre, label, va='center', ha='right', fontsize=8, color=INK)
            else:
                ax.text(x + W + .01, (t + b) / 2, label, va='center', fontsize=8, color=INK,
                        bbox=dict(fc='white', ec='none', alpha=.8, pad=1))
    hit = (alert & (y == target)).sum()
    ax.text(.45, -.09, f'{k} alerts → {hit} were real {noun} (PPV {100 * hit / k:.0f}%), '
            f'catching {hit} of {(y == target).sum()} {noun} (recall {100 * hit / (y == target).sum():.0f}%)',
            ha='center', fontsize=9, color=MUTED)
    ax.set_xlim(-.32, 1.18); ax.set_ylim(-.13, H + .1); ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', color=INK, loc='left')
    fig.savefig(FIG / out, bbox_inches='tight'); plt.close(fig)


def icon_array(data=None, target=3, noun='transfers', single='transfer', out='flow_per_1000.png'):
    """Per 1,000 ED visits: what a 5% alert budget means."""
    y, alert, _, _ = data or load()
    n = len(y)
    per = lambda m: int(round(1000 * m.sum() / n))
    tp, fp, fn = per(alert & (y == target)), per(alert & (y != target)), per(~alert & (y == target))
    rest = 1000 - tp - fp - fn
    groups = [(tp, '#C0392B', f'{tp} real {noun} flagged'), (fn, '#F2B8B0', f'{fn} {noun} missed'),
              (fp, '#E07A2F', f'{fp} false alarms'), (rest, '#E6E2EC', f'{rest} no alert, no {single}')]
    colors = [c for cnt, c, _ in groups for _ in range(cnt)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, c in enumerate(colors):
        r, col = divmod(i, 50)
        ax.add_patch(Circle((col, -r), .38, color=c))
    for j, (cnt, c, text) in enumerate(groups):
        ax.add_patch(Circle((52, -2 - 3 * j), .7, color=c))
        ax.text(53.3, -2 - 3 * j, text, va='center', fontsize=10, color=INK)
    ax.text(-.5, 3.4, f'Every 1,000 adult ED visits, if the model flags the top 5% for possible {single}',
            fontsize=11, fontweight='bold', color=INK)
    ax.text(-.5, 1.7, f'{tp + fp} alerts per 1,000 visits; about 1 in {round((tp + fp) / max(tp, 1))} alerts is a real {single}',
            fontsize=9, color=MUTED)
    ax.set_xlim(-1, 72); ax.set_ylim(-20.5, 4.4); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(FIG / out, bbox_inches='tight'); plt.close(fig)


def steps(items=None, title='From triage to a transfer alert: the alert-budget pipeline', out='flow_steps.png'):
    """Step-by-step: from triage to a coordinator alert, with where the study's findings sit."""
    items = items or [('01', 'Patient arrives', 'Triage nurse records\nage, sex, vitals,\ntriage level, reason'),
             ('02', 'Features', '10 inputs; scaling and\none-hot fit on 2020 only;\nmissing vitals flagged'),
             ('03', 'Model scores', 'LR / XGBoost / MLP give\nP(discharge), P(critical),\nP(inpatient), P(transfer)'),
             ('04', 'Decision rule', 'Argmax: rare classes\nalmost never win\n(recall ≈ 0%)'),
             ('05', 'Rank by risk', 'Sort all visits by\nP(transfer) instead\nof comparing classes'),
             ('06', 'Alert budget', 'Flag the top 5%\n= 596 of 11,912 visits\nper validation year'),
             ('07', 'Coordinator', 'Starts transfer prep\nearly; 1 in 7 alerts\nis a real transfer'),
             ('08', 'Evaluate', 'Recall + PPV at budget,\nbootstrap CIs,\n5 seeds per model')]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    xs = [0, 3.6, 7.2, 10.8]
    rows = [(1.0, xs), (-2.6, xs[::-1])]
    ax.add_patch(FancyBboxPatch((-.4, -3.35), 11.6, 5.1, boxstyle='round,pad=0,rounding_size=1.2',
                                fc='none', ec='#E9E2F6', lw=26, zorder=0))
    k = 0
    for yrow, xr in rows:
        for x in xr:
            num, head, body = items[k]
            bad = num == '04'; good = num in ('05', '06')
            ec = '#C0392B' if bad else ('#2A9D8F' if good else '#7B4FB3')
            ax.add_patch(FancyBboxPatch((x - 1.5, yrow - .95), 3.0, 1.9, boxstyle='round,pad=0.02,rounding_size=.25',
                                        fc='white', ec=ec, lw=1.6, zorder=2))
            ax.add_patch(Circle((x - 1.15, yrow + .62), .26, color=ec, zorder=3))
            ax.text(x - 1.15, yrow + .62, num, ha='center', va='center', color='white', fontsize=8, fontweight='bold', zorder=4)
            ax.text(x - .78, yrow + .62, head, va='center', fontsize=10, fontweight='bold', color=INK, zorder=4)
            ax.text(x, yrow - .2, body, ha='center', va='center', fontsize=8, color=MUTED, zorder=4, linespacing=1.4)
            k += 1
    ax.text(-1.5, 2.75, title, fontsize=13, fontweight='bold', color=INK)
    ax.text(-1.5, 2.3, 'Red: where minority recall collapses today.  Green: the fix studied here.  '
            'Validation 2021 numbers; experimental budget, not a clinical recommendation.', fontsize=8.5, color=MUTED)
    ax.set_xlim(-1.7, 12.5); ax.set_ylim(-4, 3.1); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig(FIG / out, bbox_inches='tight'); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    sankey(); icon_array(); steps()


if __name__ == '__main__':
    main()
