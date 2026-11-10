"""Generate aggregate figures and an honest milestone from executed results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .build_cohort import ROOT, CLASSES

def main():
    output = ROOT / 'results'
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    metrics = pd.read_csv(output / 'metrics.csv')
    perclass = pd.read_csv(output / 'per_class_metrics.csv')
    audit = json.loads((output / 'cohort_audit.json').read_text())
    matrices = json.loads((output / 'confusion_matrices.json').read_text())
    metadata = json.loads((output / 'run_metadata.json').read_text())
    curves = pd.read_csv(output / 'training_curves.csv')
    names = {'majority': 'Majority', 'triage_logistic': 'Urgency LR', 'full_logistic': 'Full LR',
             'xgboost': 'XGBoost', 'mlp': 'MLP', 'mlp_no_vitals': 'MLP w/o vitals', 'mlp_no_reason': 'MLP w/o reason'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    cm = np.array(matrices['mlp_test'])
    normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    axes[0].imshow(normalized, vmin=0, vmax=1, cmap='Purples')
    short = ['Discharge', 'Critical', 'Other admit', 'Transfer']
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if normalized[i,j] > .6 else 'black', fontsize=8)
    axes[0].set(xticks=range(4), yticks=range(4), xticklabels=short, yticklabels=short,
                xlabel='Predicted', ylabel='Observed', title='MLP: 2022 test counts')
    axes[0].tick_params(axis='x', labelrotation=25)
    c = curves[curves.model == 'mlp']
    axes[1].plot(c.epoch, c.train_loss, label='Train')
    axes[1].plot(c.epoch, c.validation_loss, label='Validation')
    axes[1].set(xlabel='Epoch', ylabel='Cross-entropy', title='MLP checkpoint selection')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / 'milestone.png', dpi=180)
    plt.close(fig)
    rows = []
    for _, r in metrics[metrics.split == 'test'].iterrows():
        pc = perclass[(perclass.model == r.model) & (perclass.split == 'test') & (perclass['class'] == 'hospital_transfer')].iloc[0]
        rows.append(f"{names[r.model]} & {r.macro_f1:.3f} & {r.macro_auroc:.3f} & {pc.auprc:.3f} & {pc.recall:.3f} " + r'\\')
    cohort_rows = [f"{a['year']} & {a['raw_n']} & {a['included_n']} & " + ' & '.join(str(a['classes'][c]) for c in CLASSES) + r'\\' for a in audit]
    mlp = metrics[(metrics.model == 'mlp') & (metrics.split == 'test')].iloc[0]
    tree = metrics[(metrics.model == 'xgboost') & (metrics.split == 'test')].iloc[0]
    transfer = perclass[(perclass.model == 'mlp') & (perclass.split == 'test') & (perclass['class'] == 'hospital_transfer')].iloc[0]
    delta = mlp.macro_f1 - tree.macro_f1
    interpretation = ('higher' if delta > 0 else 'lower')
    text = r'''\documentclass{article}
\PassOptionsToPackage{numbers,compress}{natbib}
\usepackage[final]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref,booktabs,amsmath,graphicx,microtype}
\title{Deep Learning for ED Triage Destination Prediction from EHR Data}
\author{Swindar Zhou \\ \texttt{swindar@stanford.edu}}
\begin{document}
\maketitle
\section{Introduction and related work}
Early emergency department (ED) disposition prediction may support planning, but
predicting observed disposition is not equivalent to recommending the clinically optimal destination.
Our input is an adult visit's demographic, initial vital-sign, urgency, and coded presenting-reason information;
the output is a probability distribution over community discharge, critical-care admission,
other inpatient admission, and hospital transfer.

Hong et al.\ \cite{hong2018} studied admission prediction using triage and history with
gradient boosting and neural networks. Raita et al.\ \cite{raita2019} used NHAMCS to predict
critical care and hospitalization, with direct admission and transfer combined in the latter endpoint.
Thus, neither applying a neural network to triage nor adding vital signs is claimed as a new method.
Our empirical extension separates transfer from local admission and examines class-specific performance
on a later survey year. We hypothesize that nonlinear feature interactions help beyond urgency alone,
while transfer prediction may remain limited by unobserved capacity and referral factors.
This is an exploratory extension, not a claim of first-ever destination prediction.

\paragraph{Change from proposal.}
Access to the proposed MIMIC-IV-ED/MIMIC-IV data remains pending.
The milestone uses public NHAMCS data and a tabular MLP; no text encoder or temporal model
has been evaluated. The clinical topic is retained, but longitudinal modeling is deferred.

\section{Dataset and preprocessing}
We downloaded the official 2020--2022 NHAMCS ED Stata public-use files\cite{cdc},
recorded archive hashes, and applied the same predefined cohort rules to each year.
Adults aged at least 18 were eligible. We excluded death, departures before completed care,
nursing-home destinations, missing/other dispositions, contradictory explicit destinations,
and admissions with unknown receiving unit. A discharge requires a positive follow-up/discharge
flag and no competing explicit destination; it is not defined simply by absence of admission.
Critical care is ADMIT=1; other admission uses ADMIT=2--6, including stepdown and procedural units.
Transfer combines psychiatric and non-psychiatric hospital transfers. These are operational proxies,
not necessarily equivalent to the original proposal's home/ward/ICU categories.

\begin{table}[h]\centering\scriptsize
\begin{tabular}{lrrrrrr}\toprule
Year & Raw & Included & Discharge & Critical & Other admit & Transfer\\\midrule
COHORTROWS
\bottomrule\end{tabular}
\caption{Unweighted visit counts after the frozen exclusion rules.}\end{table}

Inputs are age, sex, initial temperature, pulse, respiratory rate, systolic and diastolic pressure,
oxygen saturation, urgency category, and the first reason-for-visit code.
Negative/special values and physiologically invalid numeric values are set missing;
temperature units are checked. Training medians and missing indicators handle numeric missingness;
numeric inputs are standardized and categorical inputs one-hot encoded with unknown-category handling.
Urgency is not assumed to be uniformly measured ESI. Retrospectively coded reasons are only proxies
for contemporaneous chief complaints. Discharge diagnoses, treatments, later vitals and length of stay
are excluded from predictors. All preprocessing is fitted on 2020 only.

Training, validation, and test years are 2020, 2021, and 2022 respectively.
This is temporal evaluation, not external-hospital validation: public identifiers cannot establish
cross-year patient independence, and hospitals may recur. Survey weights are not used; reported
performance describes the analyzed sample rather than the US population. Public files carry CDC
confidentiality/use conditions; no patient-level data are redistributed in the repository.

\section{Approach}
We compare majority prediction, urgency-only logistic regression (LR), full-feature LR,
XGBoost\cite{chen2016}, and a 64--32 ReLU MLP with dropout 0.15 and a four-class softmax output.
The MLP minimizes ordinary cross-entropy $-N^{-1}\sum_i\log p_\theta(y_i\mid x_i)$
using Adam (learning rate 0.001, batch size 256, maximum 80 epochs).
Validation loss selects the checkpoint with patience 10. XGBoost uses 250 depth-3 trees,
learning rate 0.05 and row/column subsampling 0.8; LR uses $C=1$.
All models share the same cohort; no class weighting or post-hoc threshold tuning is used.
Two MLP ablations remove vitals or the reason code. Seed 230 is fixed; these are single-seed results.
Macro-F1 is primary, supplemented by macro one-vs-rest AUROC and per-class average precision (AP).
All four-class decisions use argmax. Test data do not select checkpoints or hyperparameters.

\section{Partial results}
\begin{table}[h]\centering\small
\begin{tabular}{lrrrr}\toprule
Model & Macro-F1 & Macro-AUROC & Transfer AP & Transfer recall\\\midrule
RESULTROWS
\bottomrule\end{tabular}
\caption{2022 held-out results; AP is average precision, not trapezoidal PR area.}\end{table}

INTERPRETATION
No statistical superiority is claimed from a single seed without confidence intervals.
Separating a rare destination may reveal poor recall even when overall ranking metrics appear favorable.
\begin{figure}[h]\centering
\includegraphics[width=.86\linewidth]{../../results/figures/milestone.png}
\caption{Held-out confusion counts and training/validation losses.}\end{figure}

\paragraph{Limitations and remaining work.}
Selection from conservative exclusions, missingness, retrospective reason coding, pandemic-era
distribution shift, absent operational capacity variables, and correlated visits limit interpretation.
Next, audit misclassification and label sensitivity, repeat seeds and hospital-cluster uncertainty
analysis, and assess calibration. After data approval, construct patient-grouped MIMIC cohorts
and evaluate early time-series/text extensions against these baselines. No clinical deployment
or causal transfer recommendation is supported by this milestone.
\clearpage
\section*{References}
\renewcommand{\bibsection}{}
\bibliographystyle{plainnat}
\bibliography{references}
\end{document}
'''
    interpretation_text = (f'The MLP test macro-F1 is {mlp.macro_f1:.3f}, {abs(delta):.3f} {interpretation} than XGBoost. '
        f'Transfer prevalence is {transfer.prevalence:.3f}; MLP transfer AP is {transfer.auprc:.3f} '
        f'and recall is {transfer.recall:.3f}. The prevalence is the no-skill AP reference. '
        'These results are computed from the executed pipeline, not imported from prior publications.')
    tex = text.replace('COHORTROWS', '\n'.join(cohort_rows)).replace('RESULTROWS', '\n'.join(rows)).replace('INTERPRETATION', interpretation_text)
    (ROOT / 'reports' / 'milestone' / 'main.tex').write_text(tex)
    md = '# Executed experiment summary\n\n' + interpretation_text + '\n\n'
    md += '## Test metrics\n\n' + metrics[metrics.split == 'test'].to_csv(index=False)
    md += '\n## Provenance\n\nSource commit: ' + metadata['git_commit'] + '\n'
    md += '\nUnweighted, single-seed temporal evaluation. Patient independence across years is not verifiable.\n'
    (ROOT / 'reports' / 'results_summary.md').write_text(md)
    audit_md = '# Cohort audit\n\nRules were fixed before model fitting. Counts are unweighted.\n\n'
    for a in audit:
        audit_md += f"## {a['year']}\n\nRaw: {a['raw_n']}; included: {a['included_n']}.\n\n"
        audit_md += '```json\n' + json.dumps(a, indent=2) + '\n```\n\n'
    (ROOT / 'reports' / 'data_audit.md').write_text(audit_md)
    print(interpretation_text, flush=True)

if __name__ == '__main__':
    main()
