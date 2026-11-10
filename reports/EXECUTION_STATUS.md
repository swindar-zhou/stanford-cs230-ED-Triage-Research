# Execution status

- Repository owner verified as personal user `swindar-zhou`; repository is private.
- User-run local pipeline completed download, cohort construction, seven model configurations,
  validation/test evaluation, figures, and LaTeX source generation.
- Five pipeline tests passed, including a reviewer rerun.
- Review recomputed count-based metrics from all 14 matrices and verified cohort accounting,
  three split identity hashes, and three source-archive SHA-256 hashes.
- Reviewed Markdown milestone: `reports/milestone/main.md`.
- Full metrics and every validation/test confusion matrix: `reports/complete_results_review.md`.
- No retraining, threshold changes, or tuning occurred during the results review.
- Probability metrics could not be independently reconstructed without retained per-visit probabilities.
- GitHub Actions was blocked by account billing; local execution is the source of these results.
- PDF compilation, visual PDF review, and the three-page PDF body limit remain unverified.
- Author review and course submission remain the user's responsibility.

## Weighted follow-up completed

- Four candidates (LR/MLP, square-root/full inverse-frequency weights) ran locally.
- Only 2020 train and 2021 validation loaded; 2022 test not evaluated.
- Square-root-weighted LR selected by prespecified validation rule.
- All four candidates rechecked from locally saved probability arrays; baseline archive/original hashes match.
- Eight tests passed. Updated milestone and weighted report preserve false-positive and calibration tradeoffs.
- No independent final test result for the weighted selection, multi-seed stability, or clinical validation claimed.
