# Neural models: reason-code embeddings, factorised head, and loss functions (validation 2021)

**Questions.** Can the network use reason-for-visit codes better than one-hot encoding? Does a
hierarchical code embedding help rare complaints? Does splitting the output into "leaves the ED?"
and "where to?" help rare destinations? Do weighted CE or focal loss help at a fixed alert budget?

**Protocol.** Train 2020, validate 2021; 2022 not read. Inputs are the section 2 patient+hospital
features, with reason codes removed from the dense block (139 dims) and fed instead as RFV1–RFV5
5-digit codes through a 16-d embedding. Each code's vector is the sum of embeddings for its module
(1 digit), group (2), broad code (4) and full code (5); full codes seen fewer than 10 times map to
UNK but keep their prefix embeddings. Slot 1 and the mean of slots 2–5 are concatenated with the
dense features into a 64→32 MLP trunk (23,700 parameters). Every variant is early-stopped on
unweighted validation NLL. 5 seeds per variant; 500 paired bootstrap replicates for differences.
References are the section 2 one-hot MLP and XGBoost on the same patient+hospital information.
Full tables: [deep_tables.md](deep_tables.md). Code: `src/deep_models.py`, `src/deep_eval.py`,
`configs/deep_v1.json`.

![Architecture](figures/deep_architecture.png)

## Findings

![Results](figures/deep_results.png)
![Design choices](figures/deep_forest.png)

### 1. Reason codes carry real transfer signal, and the hierarchy helps

- Removing reason codes entirely lowers transfer recall at 5% by **5.3 points [2.6, 8.3]**
  (AUROC 0.769 → 0.722). For critical care the difference is not significant (+1.5 [−1.1, +4.9]).
- The hierarchical embedding beats a flat code embedding on transfer recall by **+2.9 points
  [+0.9, +4.8]**; for the other targets the gain is small (AUPRC +0.007 for admission) or not
  significant. Sharing strength through code prefixes helps the rarer complaints.

### 2. The embedding model does not beat simpler encodings with this data

- Against the one-hot MLP with the same information: no recall difference for critical care or
  transfer, and slightly lower AUPRC for transfer (−0.015) and admission (−0.018).
- XGBoost remains best: the embedding MLP is **7.4 points lower on transfer recall [−10.6, −4.1]**
  and 5.1 points lower on critical care [−9.3, −0.6].
- Validation NLL bottoms out after 5–7 epochs for CE variants. With 11,066 training visits and 378
  transfers, the network overfits quickly; representation learning has little room to pay off.

![Training curves](figures/deep_training_curves.png)

Curves have different lengths because of early stopping: training stops 10 epochs after the best
validation NLL (patience 10), so each line ends at its kept checkpoint (dot) + 10. Weighted and focal
variants sit higher because the plot uses *unweighted* NLL, which penalises their distorted probabilities.

### 3. The factorised head changes nothing

Predicting P(admit or transfer) × P(where | admitted) gives the same recall as a 4-way softmax on
every target (differences within ±0.1 points). Rare classes are not helped by borrowing the common
"leaves the ED" decision, at least at this sample size.

### 4. Loss functions: same story as section 1, plus a calibration cost

| loss | critical recall @5% | transfer recall @5% | transfer ECE | admission ECE |
|---|---:|---:|---:|---:|
| CE | 35.0% | 25.6% | 0.003 | 0.015 |
| weighted CE (α = 0.5) | 37.9% | 24.2% | 0.056 | 0.134 |
| focal (γ = 2) | 35.4% | 20.8% | 0.032 | 0.115 |

- Weighted CE gives a borderline critical-care gain (+2.9 [+0.0, +5.0]) and nothing for transfer,
  while making probabilities roughly 8–20× worse calibrated (ECE).
- Focal loss lowers transfer recall by **4.8 points [−7.7, −1.5]** and also hurts calibration.
- Together with section 1: at a fixed workload, reweighting the loss is not a reliable fix, and it
  breaks the probabilities that an alert threshold or a clinician would rely on.

![Calibration](figures/deep_calibration.png)

Each point is one decile of predictions (all 5 seeds pooled), so every line has 10 points and ends
at the mean probability of its top decile. Weighted and focal losses push probabilities upward, so
their lines stretch further right and fall below the diagonal (over-prediction).

### 5. What the embedding learned

The PCA of learned code vectors separates RFV modules: disease codes (e.g. hypertension) sit apart
from symptoms, and injury codes form their own region. This is a qualitative check that the
embedding encodes clinical structure; it is not used for any claim about performance.

![Embedding map](figures/deep_embedding_map.png)

Swapping only the first reason for every validation patient shows which complaints the network
associates with transfer: psychiatric reasons rank highest (other psychological symptoms,
delusions or hallucinations). This matches the observed data, where 21–26% of these visits were
transferred, and reflects that the transfer label includes psychiatric transfers. The network's
estimates are much smaller than the observed rates because other features are held fixed;
small-n codes (e.g. eye pain, n = 44) are noisy.

![Reason effects](figures/deep_reason_effects.png)

## What this means for the project

1. **Honest neural result:** with ~11k visits and coded inputs, a well-designed network matches a
   one-hot MLP and trails gradient boosting. The useful neural findings are mechanistic: reason codes
   matter for transfer, the code hierarchy helps, and loss reweighting hurts calibration.
2. Split hospital transfer into psychiatric and medical transfer; see
   [transfer_types.md](transfer_types.md), which shows they are different problems.
3. The place where deep learning should pay off is richer input: free-text chief complaints and
   triage notes (e.g. MIMIC-IV-ED) with a pretrained text encoder, and many more visits.

## Limitations

- Validation 2021 early-stops every network and is used for all comparisons.
- Counterfactual reason effects are model-based associations, not causal effects.
- One architecture size (64→32, 16-d embeddings); no hyperparameter search, by design, to avoid
  tuning on the validation set.

## Reproduce

```sh
python -m src.features_v2   # adds RFV2-RFV5 full codes to data/processed_v2
python -m src.feature_eval  # section 2 references (one-hot MLP, XGBoost)
python -m src.deep_eval     # ~4 min CPU; writes results/deep_v1
python -m src.figures_deep  # figures + reports/deep_tables.md
```
