# Reviewed result summary

See [the Markdown milestone](milestone/main.md) and [the complete results review](complete_results_review.md).

- Full-feature LR has the highest observed macro-F1: validation 0.3083, test 0.3239.
- MLP test macro-F1 is 0.2886, below LR and XGBoost (0.3037).
- MLP test macro-AUROC is 0.7935, but it predicts zero critical-care and transfer labels.
- MLP transfer AP is 0.0934 versus prevalence 0.0236; recall is zero under argmax.
- All 14 confusion matrices agree with count-based metrics. No models were retrained in review.
- Single-seed, unweighted, temporal evaluation; no clinical benefit or statistical superiority claimed.

Source training commit: `310758f69c3abe62cc5ac1091846baf5d4836e8f`.
