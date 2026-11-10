# Research positioning and interpretation

## Direct comparison

Hong, Haimovich and Taylor (2018), *Predicting hospital admission at emergency department
triage using machine learning*, PLOS ONE 13(7):e0201016.
https://doi.org/10.1371/journal.pone.0201016

Studied hospital admission from triage and history, using gradient boosting and deep neural
networks. Our architecture is not novel relative to this work. An urgency-only model is a
weak reference, so full-feature LR and boosted trees are necessary comparisons.

Raita et al. (2019), *Emergency department triage prediction of clinical outcomes using
machine learning models*, Critical Care 23:64.
https://doi.org/10.1186/s13054-019-2351-7

Used NHAMCS 2007-2015 adult visits. Their critical-care outcome combines ICU admission
and in-hospital death; hospitalization combines admission and hospital transfer.
Our endpoint excludes death and separates transfer from local admission. Therefore our
metrics are not numerically comparable with their published results. We compare models
internally under one cohort and split, not against their headline AUROC.

Xie et al. (2022), *Benchmarking emergency department prediction models with machine
learning and public electronic health records*, Scientific Data 9:658.
https://doi.org/10.1038/s41597-022-01782-9

Relevant to the proposed MIMIC-IV-ED phase. NHAMCS is an interim empirical study, not a
reproduction of the MIMIC benchmark or an external validation of a model trained there.

## Falsifiable hypotheses

1. Full initial-assessment features improve over urgency alone.
2. The MLP improves macro-F1 over full-feature LR; a strong boosted-tree comparator may
   refute the usefulness of deep learning on this tabular cohort.
3. Transfer is harder to identify than discharge when only early clinical variables are
   available; class-specific AP/recall measure this without hiding minority errors in accuracy.

These are hypotheses, not established findings. Primary results come from a fixed test
year. Validation-to-test differences combine sampling variation and temporal changes;
they do not establish the cause of performance changes.

## Limits on novelty and clinical claims

This is an exploratory empirical extension, not a new architecture or proven literature first.
Retrospectively coded reason-for-visit fields may not exactly reproduce real-time availability.
Admission reflects hospital capability and local processes as well as illness. Historical
disposition is not an optimal destination label. No treatment recommendation, benefit to
patients, prospective validation, or operational savings is established.

## Planned work after the milestone

Review label sensitivity (especially psychiatric transfer and unknown admission units),
multiple seeds, hospital-cluster uncertainty, probability calibration, and a missingness-aware
evaluation. These have not been completed merely because they are listed here. Restricted
EHR analysis must await authorized access for each researcher.
