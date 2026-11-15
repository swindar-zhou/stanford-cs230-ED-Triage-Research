"""Forest plot of section 5 paired-bootstrap differences (validation 2021)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .build_cohort import ROOT


def main():
    d = pd.read_csv(ROOT / 'results/text_v1/comparisons.csv')
    d = d[d.metric == 'recall_at_budget']
    names = {'critical_care': 'critical care', 'hospital_transfer': 'transfer', 'admission_or_transfer': 'admit or transfer'}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    pairs = list(dict.fromkeys(zip(d.model, d.reference)))
    for ax, (t, label) in zip(axes, names.items()):
        s = d[d.target == t].set_index(['model', 'reference']).loc[pairs]
        ys = range(len(pairs))[::-1]
        ax.errorbar(100 * s.difference, ys, xerr=[100 * (s.difference - s.ci_low), 100 * (s.ci_high - s.difference)],
                    fmt='o', color='#2b6cb0', ecolor='#90b4d8', capsize=3)
        ax.axvline(0, color='grey', lw=.8, ls='--'); ax.set_title(label); ax.set_xlabel('recall @ 5% budget, points')
    axes[0].set_yticks(list(range(len(pairs))[::-1])); axes[0].set_yticklabels([f'{m} vs {r}' for m, r in pairs], fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/text_forest.png', dpi=160)


if __name__ == '__main__':
    main()
