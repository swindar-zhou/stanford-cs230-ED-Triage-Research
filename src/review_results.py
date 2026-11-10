"""Audit saved aggregates without retraining or selecting against the test set."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .build_cohort import ROOT, CLASSES


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows])


def main():
    out = ROOT / 'results'
    metrics = pd.read_csv(out / 'metrics.csv')
    classes = pd.read_csv(out / 'per_class_metrics.csv')
    cms = json.loads((out / 'confusion_matrices.json').read_text())
    audits = json.loads((out / 'cohort_audit.json').read_text())
    meta = json.loads((out / 'run_metadata.json').read_text())
    checks = []
    assert len(metrics) == 14 and not metrics.duplicated(['model','split']).any()
    for _, r in metrics.iterrows():
        cm = np.asarray(cms[f'{r.model}_{r.split}'])
        assert cm.shape == (4,4) and (cm >= 0).all()
        assert cm.sum() == r.n
        support = cm.sum(axis=1)
        predictions = cm.sum(axis=0)
        tp = np.diag(cm)
        precision = np.divide(tp, predictions, out=np.zeros(4, dtype=float), where=predictions>0)
        recall = tp / support
        f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(4), where=(precision+recall)>0)
        assert np.isclose(tp.sum()/cm.sum(), r.accuracy)
        assert np.isclose(f1.mean(), r.macro_f1)
        for i, name in enumerate(CLASSES):
            row = classes[(classes.model == r.model) & (classes.split == r.split) & (classes['class'] == name)].iloc[0]
            assert np.allclose([row.n,row.precision,row.recall,row.f1,row.prevalence],
                               [support[i],precision[i],recall[i],f1[i],support[i]/cm.sum()])
        checks.append(f'{r.model}/{r.split}: counts, accuracy, macro-F1 and per-class precision/recall/F1 agree')
    for audit in audits:
        assert sum(audit['classes'].values()) == audit['included_n']
        assert audit['included_n'] + sum(audit['excluded'].values()) == audit['raw_n']
    for split, year in [('train',2020),('validation',2021),('test',2022)]:
        frame = pd.read_csv(ROOT / 'data' / 'processed' / f'{year}.csv')
        assert not frame.record_id.duplicated().any()
        assert hashlib.sha256('\n'.join(frame.record_id).encode()).hexdigest() == meta['split_hashes'][split]
    for item in json.loads((out / 'data_manifest.json').read_text()):
        archive = ROOT / 'data' / 'raw' / str(item['year']) / f"ed{item['year']}-stata.zip"
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == item['sha256']
    review = {'passed': True, 'matrix_metric_checks': checks, 'cohort_accounting': 'passed',
              'split_identity_hashes': 'passed', 'download_archive_hashes': 'passed',
              'limitations': ['AUROC, AP, log loss, Brier and ECE cannot be independently recomputed from confusion matrices; row-level probability outputs were not saved.',
                             'This checks internal consistency, not clinical correctness or independent replication.',
                             'No model retrained and no thresholds changed during this review.']}
    (out / 'review_checks.json').write_text(json.dumps(review,indent=2)+'\n')
    body = '# Complete results review\n\nAll 14 saved confusion matrices agree with their count-based metrics. Cohort accounting, split identity hashes, and archive hashes passed. No model was retrained.\n\n'
    body += 'Probability-based metrics are reported from the original execution, not independently reconstructed: per-visit probabilities were not saved. No statistical significance is claimed.\n\n'
    headers = ['Model','Split','Accuracy','Macro-F1','Macro-AUROC','Log loss','Brier','Top-label ECE']
    body += table(headers, [[r.model,r.split]+[f'{getattr(r,k):.4f}' for k in ['accuracy','macro_f1','macro_auroc','log_loss','brier_multiclass','ece_top_label_10bins']] for r in metrics.itertuples()])
    body += '\n\n## All confusion matrices\n\nRows = observed; columns = predicted. Zero precision for an unpredicted class is a reporting convention (`zero_division=0`), not an estimated positive predictive value.\n'
    for key, cm in cms.items():
        body += '\n### ' + key + '\n\n' + table(['Observed / predicted']+CLASSES, [[CLASSES[i]]+row for i,row in enumerate(cm)])+'\n'
    body += '\n## Interpretation\n\nFull logistic regression has the highest observed macro-F1 in both validation (0.3083) and test (0.3239). MLP has slightly higher test macro-AUROC (0.7935) but lower macro-F1 (0.2886). Ranking and argmax classification answer different questions.\n\n'
    body += 'The full MLP predicts only discharge (10,668 visits) and other inpatient admission (496). It predicts zero critical-care or transfer labels. Among 329 critical-care visits, 243 are assigned discharge and 86 other inpatient; among 264 transfers, 245 are assigned discharge and 19 other inpatient. These are retrospective errors, not actual clinical decisions.\n\n'
    body += 'Full logistic regression identifies 27/329 critical-care visits and 3/264 transfers; XGBoost identifies 20/329 and 4/264 respectively. Thus the baseline winner also has poor minority recall.\n\n'
    body += 'MLP test top-label ECE is 0.0130, but this aggregate is dominated by frequent classes and does not demonstrate well-calibrated ICU/transfer probabilities. Classwise calibration remains future work. Urgency-only LR always predicts discharge under argmax, despite nonconstant probabilities and AUROC above 0.5.\n\n'
    body += 'The user-reported run emitted an unknown SciPy solver-option warning for `iprint` and completed; this is not evidence of a failed fit. Saved outputs do not retain convergence diagnostics, so convergence is not independently certified here. The exact executed environment is recorded in results/environment.txt (Python 3.13.5).\n'
    (ROOT / 'reports' / 'complete_results_review.md').write_text(body)
    print('PASS: 14 matrix/metric comparisons, cohort accounting, 3 split hashes, 3 archive hashes')

if __name__ == '__main__':
    main()
