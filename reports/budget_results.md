# Alert-budget evaluation (validation 2021)

**Question.** In the baseline, the unweighted MLP never predicted critical care or hospital transfer
(0% recall under argmax), and class weighting "fixed" this by flagging far more visits. Is the
zero recall a ranking failure, or just a decision-rule artifact? And does class weighting
improve ranking, or only move the operating point?

**Protocol.** Train 2020, validate 2021, 2022 not read. Seven models: logistic regression (LR),
XGBoost and MLP with ordinary cross-entropy (`_ce`), and LR/MLP with class weights
`(N / 4n_c)^α`, α ∈ {0.5, 1.0} (`_w0.5`, `_w1.0`). XGBoost and MLP use 5 seeds (230–234); LR is
deterministic. Each model ranks visits by P(class) and alerts on the top 1, 2, 5 or 10% of all
visits. 95% CIs come from 1,000 paired bootstrap resamples of validation visits.
Seed-230 unweighted MLP reproduces the frozen `baseline_v1` validation AUROCs exactly
(0.8385 critical care, 0.7381 transfer). Full tables: [budget_tables.md](budget_tables.md).
Code: `src/budget_eval.py`, `configs/budget_v1.json`.

![Study flow](figures/study_flow.png)

## Findings

### 1. Zero recall is a decision-rule artifact, not a ranking failure

![Argmax vs budget rule](figures/decision_rule.png)

The unweighted MLP raised **0 argmax alerts in all 5 seeds** for both rare classes, yet it ranks
critical-care visits as well as any model (AUROC 0.839 [0.818, 0.858]). In seed 230, its highest P(critical care)
on any visit is 0.31 and its highest P(transfer) is 0.18, so these classes never beat P(discharge)
under argmax. With a 5% budget the same model flags 30% of critical-care visits (PPV 14%).

![Score distributions](figures/budget_score_distributions.png)
![Confusion matrices](figures/budget_confusion.png)

### 2. Class weighting does not beat lowering the threshold, and full weighting hurts transfer ranking

Comparing each weighted model at its own argmax operating point with its unweighted twin given
the **same number of alerts**:

| target | weighted model | alerts | weighted recall | unweighted, same alerts | difference (95% CI) |
|---|---|---:|---:|---:|---:|
| critical care | lr_w1.0 | 1,542 | 48.0% | 54.2% | −6.2 [−10.9, −1.1] pts |
| critical care | mlp_w1.0 | 1,505 | 55.8% | 53.3% | +2.5 [−1.3, +6.4] pts |
| transfer | lr_w1.0 | 1,518 | 33.2% | 39.5% | −6.3 [−10.5, −2.8] pts |
| transfer | mlp_w1.0 | 1,380 | 25.2% | 34.6% | −9.4 [−14.3, −4.7] pts |

α = 0.5 is indistinguishable from unweighted, except a +1.1 pt transfer gain for `mlp_w0.5` that
rests on 34 alerts in only 3 of 5 seeds. Full weighting reduced transfer AUROC from 0.736 to 0.629
for the MLP and from 0.752 to 0.681 for LR. Rank correlation shows weighting genuinely reorders
transfer scores (Spearman ρ 0.65 between `mlp_ce` and `mlp_w1.0`), and the reordering is worse.

![Matched operating point](figures/budget_matched_forest.png)
![Rank agreement](figures/budget_rank_agreement.png)

### 3. At a fixed workload, the three model families are close

![Recall vs budget](figures/budget_recall_curves.png)
![Budget heatmap](figures/budget_heatmap.png)

- **Critical care:** LR, XGBoost and MLP overlap at every budget except 10%, where XGBoost is higher
  (53.4% vs 47.7%, paired CI excludes zero).
- **Transfer:** the unweighted MLP is *below* LR at 1–5% budgets (5%: 16.4% vs 21.9%). The neural
  network does not add ranking value with the current 10 tabular inputs.
- AUPRC is 5–6× prevalence for critical care and only 2–3× for transfer.

![AUPRC with CIs](figures/budget_auprc_ci.png)

### 4. What a 5% transfer budget means in practice

Unweighted LR, top 5% by P(transfer): 596 alerts, 81 real transfers (PPV 14%), 81 of 370 transfers
caught (recall 22%). About 1 in 7 alerts is a real transfer.

![Patient flow](figures/flow_sankey.png)
![Per 1,000 visits](figures/flow_per_1000.png)
![Pipeline](figures/flow_steps.png)

The Sankey also surfaces a data limitation: **triage level is missing for 32.8% of validation visits**
(33.7% in training), so the strongest clinical signal is absent for a third of patients.

## What this means for the project

1. Report rare-class performance at fixed alert budgets (recall, PPV, CIs), not argmax recall.
2. Treat class weighting as a negative result: at matched workload it is no better, and with
   α = 1 it is worse. Thresholding an unweighted model is the simpler baseline to beat.
3. The bottleneck is information, not the loss or the decision rule. Next step: add triage-time
   NHAMCS variables (arrival by ambulance, RFV2–5, pain, prior visit, residence, hospital
   characteristics) and test patient-level vs hospital-level features for transfer.

## Limitations

- Validation 2021 early-stops every MLP, so MLP validation numbers are optimistic; MLP still does not win.
- One validation year; one hospital sample; unweighted sample performance, not US estimates.
- Budgets (1–10%) are experimental. Acceptable alert workload needs clinician input.
- 2022 was viewed once in `baseline_v1`; this study does not use it, and it should not be called untouched.
- Destination labels reflect what happened, which also depends on bed and specialty availability.

## Reproduce

```sh
python -m src.download_data && python -m src.build_cohort   # public CDC files
python -m src.budget_eval      # ~8 min CPU; writes results/budget_v1 and private data/budget_v1
python -m src.report_budget    # reports/budget_tables.md
python -m src.figures_budget && python -m src.figures_flow
npx -y @mermaid-js/mermaid-cli@11.4.2 -i reports/figures/src/study_flow.mmd -o reports/figures/study_flow.png -b white -s 2
```
