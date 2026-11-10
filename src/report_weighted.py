"""Compare same-split baseline and weighted validation results, without test evaluation."""
import hashlib,json
import numpy as np
import pandas as pd
from .build_cohort import ROOT,CLASSES
from .experiment import metrics
from .review_results import table

def main():
    out=ROOT/'results/weighted_v1'
    candidates=pd.read_csv(out/'validation_metrics.csv')
    base=pd.read_csv(ROOT/'results/baseline_v1/metrics.csv')
    pc=pd.read_csv(ROOT/'results/baseline_v1/per_class_metrics.csv')
    selection=json.loads((out/'selection.json').read_text())
    rows=[]
    for name in ['full_logistic','mlp']:
        r=base[(base.model==name)&(base.split=='validation')].iloc[0]
        c=pc[(pc.model==name)&(pc.split=='validation')].set_index('class')
        rows.append([name,r.macro_f1,c.loc['critical_care','recall'],c.loc['critical_care','precision'],c.loc['hospital_transfer','recall'],c.loc['hospital_transfer','precision'],r.accuracy])
    for r in candidates.itertuples():
        rows.append([r.model,r.macro_f1,r.critical_care_recall,r.critical_care_precision,r.hospital_transfer_recall,r.hospital_transfer_precision,r.accuracy])
        saved=np.load(ROOT/'data/weighted_v1'/f'{r.model}_validation.npz')
        s,c,b,cm=metrics(saved['y'],saved['p'],r.model,'validation')
        for key in ['macro_f1','macro_auroc','accuracy','log_loss','brier_multiclass','ece_top_label_10bins']:
            assert np.isclose(s[key],getattr(r,key))
        for i,label in [(1,'critical_care'),(3,'hospital_transfer')]:
            assert np.isclose(c[i]['recall'],getattr(r,label+'_recall'))
            assert np.isclose(c[i]['precision'],getattr(r,label+'_precision'))
        assert cm==json.loads((out/'confusion_matrices.json').read_text())[r.model]
    for name,sha in selection['baseline_sha256'].items():
        assert hashlib.sha256((ROOT/'results/baseline_v1'/name).read_bytes()).hexdigest()==sha
        assert hashlib.sha256((ROOT/'results'/name).read_bytes()).hexdigest()==sha
    headers=['Model','Macro-F1','Critical recall','Critical precision','Transfer recall','Transfer precision','Accuracy']
    t=table(headers,[[r[0],f'{r[1]:.4f}']+[f'{v:.1%}' for v in r[2:]] for r in rows])
    body='''# Class-weighting follow-up: validation only

The original outputs remain unchanged and are archived in `results/baseline_v1` with SHA-256 verification. This follow-up reads only 2020 training and 2021 validation data. The 2022 test set was not loaded or evaluated. Existing test results motivated this exploratory follow-up, so a fresh evaluation design is needed for confirmatory claims.

## Protocol fixed before running

For class c, weight = (N / (4 n_c))^alpha, rescaled so the average training-example weight is 1. Counts come only from training: 9,066 discharge, 320 critical care, 1,302 other inpatient, 378 transfer. We tested alpha=0.5 (square-root inverse frequency) and alpha=1 (inverse frequency), for full-feature LR and the same 64-32 MLP. No thresholds were tuned. Preprocessing is fit on training only. MLP checkpoint selection uses weighted validation cross-entropy with the training-derived weights; this objective differs from baseline checkpoint selection and is part of the intervention. Other hyperparameters and seed 230 are held fixed.

Selection rule: highest validation macro-F1 among candidates with positive recall for both critical care and transfer, with an explicit failure fallback if none qualify. Positive recall is a feasibility condition, not a clinical safety target. The selected validation score is optimistic because the same set selected the candidate.

## Same-set comparison

'''+t+'''

Selected candidate: **logistic_weighted_0.5**. Relative to unweighted full LR, validation macro-F1 rises from 0.3083 to 0.3853 (+0.0770). Critical recall rises from 16/277 (5.8%) to 64/277 (23.1%); transfer recall rises from 0/370 to 55/370 (14.9%). Critical precision falls from 23.9% to 14.5%; the selected model generates 377 false critical-care labels and 299 false transfer labels. Accuracy falls from 83.45% to 77.86%. This is a tradeoff, not an unconditional improvement.

The fully weighted MLP raises critical recall from 0% to 51.6% and transfer recall from 0% to 22.7%, but precision is only 11.5% and 6.6%, with 1,103 and 1,189 false positives. Square-root weighting improves MLP macro-F1 to 0.3474 but still identifies no transfers. Stronger weighting therefore does not automatically provide the best balance.

Uncorrected weighted scores should not be interpreted as calibrated natural-prevalence risks. For selected LR, validation log loss worsens from 0.5031 to 0.6358 and top-label ECE from 0.0101 to 0.0851. Classwise calibration and clinical cost thresholds remain untested. No statistical significance or deployability is claimed.

## What this says about bias, sample size, evaluation, and novelty

- **Class imbalance is not itself proof of sampling bias.** Many ED visits end in discharge. We changed the training loss, not the underlying sample size or information content.
- **Selection and measurement bias remain plausible.** The cohort excludes unclear outcomes and unknown admission units. Adult-only selection narrows the target population. Roughly one-third of urgency values are missing/nonstandard. Historical destination reflects local resources and policies as well as illness. None of these is corrected by class weighting.
- **Survey weighting and class weighting are different.** NHAMCS uses a complex probability sample. Our evaluation is unweighted and cannot claim national representativeness. Class weights prioritize errors, not survey representativeness. See [CDC documentation](https://www.cdc.gov/nchs/nhamcs/documentation/index.html).
- **Minority sample sizes are limited:** only 320 critical and 378 transfer examples in training. However, recall changed using the same data, so zero baseline recall cannot be attributed to small sample size alone. A learning curve across training fractions, repeated seeds, and cluster-aware uncertainty would be needed to study data sufficiency.
- **Evaluation (eval)** means measuring predictions against labels that were not used for gradient fitting. Training fits parameters; validation selects hyperparameters/checkpoints; a fresh test assesses the frozen choice. Here the weighted results are validation/selection results, not new test performance. Recall measures missed cases; precision measures false-alarm burden among positive predictions; macro-F1 balances classes; AP measures ranking; calibration assesses probability reliability.
- **Novelty is empirical, not algorithmic.** Class-weighted cross-entropy and LR are standard. Relative to the cited combined-admission endpoint, the project separates transfer and critical admission and quantifies the recall/false-alarm/calibration tradeoff across years. This is an exploratory extension, not a verified first or a new clinical recommendation system. See [Raita et al.](https://doi.org/10.1186/s13054-019-2351-7).

## Confusion matrices

Rows are observed; columns are predicted. Counts describe 2021 validation visits.

'''
    for name,cm in json.loads((out/'confusion_matrices.json').read_text()).items():
        body+='### '+name+'\n\n'+table(['Observed / predicted']+CLASSES,[[CLASSES[i]]+row for i,row in enumerate(cm)])+'\n\n'
    body+='## Verification\n\nAll four candidates\' saved probability arrays were locally re-evaluated against aggregate metrics and confusion matrices. Baseline hashes match both the archive and original outputs. Per-visit arrays remain ignored under `data/` and are not published. Eight pipeline tests passed.\n'
    (ROOT/'reports/weighted_results.md').write_text(body)
    (out/'review_checks.json').write_text(json.dumps({'baseline_unchanged':True,'four_probability_metric_rechecks':True,'test_evaluated':False},indent=2)+'\n')
    section='''## 4.1 Exploratory class-weighting follow-up (2021 validation only)

After reviewing the baseline, we tested training-frequency class weights with exponents 0.5 and 1.0 for LR and MLP. All weights and preprocessing use 2020 only; 2021 selects checkpoints and the candidate. We selected the highest validation macro-F1 among candidates with positive recall for both minority destinations. The same validation set was used for selection and reporting, so these scores are not independent test evidence. The 2022 test set was not read or evaluated in this follow-up. Original baseline files are preserved unchanged.

'''+t+'''

Square-root-weighted LR is selected: critical recall increases from 5.8% to 23.1% and transfer recall from 0% to 14.9%, but there are 377 critical-care false positives and 299 transfer false positives. Precision is 14.5% and 15.5%, respectively, and accuracy decreases to 77.9%. Fully weighted MLP achieves 51.6% critical recall and 22.7% transfer recall, but only 11.5% and 6.6% precision. Improved recall therefore comes with substantial false-alarm cost. Weighted LR log loss worsens from 0.5031 to 0.6358, consistent with a tradeoff in uncorrected probability quality. Class weighting is standard, not an architectural contribution. See the [full weighted comparison](../weighted_results.md).

These results show that zero baseline recall was partly addressable by changing the optimization/decision balance without adding patients; they do not prove adequate sample size or isolate a causal explanation. Survey selection, excluded records, retrospective labels, missingness, and unmeasured hospital capacity remain limitations. Class weighting does not substitute for survey weights or remove those biases.

'''
    p=ROOT/'reports/milestone/main.md';s=p.read_text()
    if '## 4.1 Exploratory' not in s:s=s.replace('## 5. Limitations and remaining work',section+'## 5. Limitations and remaining work')
    s=s.replace('investigate class-weighted learning using training/validation only; preserve this run as the baseline;', 'extend the completed class-weighting comparison with validation-only threshold/calibration analysis; preserve both runs;')
    p.write_text(s)
    print('Weighted reports generated; baseline and probability metrics verified.')

if __name__=='__main__':main()
