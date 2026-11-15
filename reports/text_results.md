# Section 5: ClinicalBERT representations of reason-for-visit text (validation 2021)

**Question.** NHAMCS has no free-text chief complaint, but every reason-for-visit code has an official
English label (the `RFVF` Stata value labels, 837 codes; all 689 codes seen in 2020–21 are covered).
Do frozen ClinicalBERT vectors of that text improve on learned code embeddings (section 3) and on
the multi-hot codes used by XGBoost? Is any gain due to *clinical* pretraining?

**Protocol.** Train 2020, validate 2021; 2022 not read. Same 139-d dense patient+hospital block,
seeds (5), early stopping on unweighted validation NLL, 5% alert budget and 500-replicate paired
bootstrap as section 3. Each label is encoded once by `emilyalsentzer/Bio_ClinicalBERT` (mean of
last-layer tokens, frozen), standardised across the code book, and fed through a learned
768→16 projection in place of (or added to) the hierarchical embedding. Control: `bert-base-uncased`,
same architecture, general-domain text. XGBoost arms add 32 PCA dimensions of the text vectors
(PCA fitted on the code book, not on visits). Code: `src/text_encoder.py`, `src/text_models.py`,
`src/text_eval.py`, `configs/text_v1.json`. Raw outputs: `results/text_v1/`.

## Results (mean of 5 seeds)

| model | critical AUPRC | critical recall@5% | transfer AUPRC | transfer recall@5% | admit/transfer AUROC |
|---|---:|---:|---:|---:|---:|
| network, no reasons | 0.140 | 33.5% | 0.099 | 20.3% | 0.805 |
| network, hierarchical embedding (sec. 3) | 0.147 | 35.0% | 0.120 | 25.6% | 0.821 |
| network, general BERT text | 0.157 | 36.3% | 0.137 | 28.2% | 0.836 |
| network, **ClinicalBERT text** | 0.162 | 37.8% | 0.139 | 27.1% | 0.834 |
| network, ClinicalBERT text + hierarchy | 0.159 | 36.5% | 0.137 | 27.9% | 0.833 |
| XGBoost, multi-hot codes | 0.176 | 40.5% | **0.156** | **32.8%** | 0.833 |
| XGBoost, ClinicalBERT PCA | 0.183 | 41.1% | 0.142 | 30.6% | 0.838 |
| XGBoost, multi-hot + ClinicalBERT PCA | **0.186** | 41.1% | 0.146 | 31.6% | **0.840** |

![Paired differences](figures/text_forest.png)

## Findings

1. **Text vectors help the network.** Replacing learned code embeddings by projected ClinicalBERT
   vectors raises AUPRC on every target: critical care +0.015 [+0.003, +0.030], transfer
   +0.019 [+0.005, +0.035], admit-or-transfer +0.021 [+0.014, +0.028]; critical-care recall at 5%
   +2.8 points [+0.1, +5.4]. The network now matches one-hot XGBoost on admission AUROC.
2. **The gain is from language, not from clinical pretraining.** ClinicalBERT vs general BERT:
   no significant difference on any metric (critical recall +1.5 [−0.6, +3.7], transfer −1.0
   [−3.5, +0.8]). The useful property is that semantically related labels share a representation;
   both encoders provide that for short code labels.
3. **The largest gains are on rare complaints.** On the 1,072 validation visits whose first reason
   was seen fewer than 10 times in training, critical-care AUPRC rises from 0.176 (hierarchical) to
   0.211 (ClinicalBERT) and 0.249 (ClinicalBERT + hierarchy); transfer AUROC from 0.726 to 0.769.
   Only 29 and 34 positives, so treat these as directional.
4. **XGBoost is still best for transfer.** The best network is 4.9 points [−8.5, −1.6] below
   multi-hot XGBoost on transfer recall. Adding ClinicalBERT PCA features to XGBoost improves
   admission AUPRC (+0.013 [+0.006, +0.020]) but not the rare targets, and slightly lowers transfer
   AUPRC (−0.010, n.s.). Transfer depends strongly on facility (section 2), which text cannot supply.
5. **Calibration is unchanged** (ECE ≤ 0.018 for all CE-trained networks), unlike the reweighted
   losses in section 3.

**Qualitative check.** Nearest neighbours in ClinicalBERT space are clinically sensible for
some labels ("Overdose, intentional" → accidental poisoning, substance abuse; "Abdominal pain, NOS"
→ upper/lower abdominal pain) and surface-lexical for others ("Chest pain" → "Groin pain"). General
BERT is noisier ("Depression" → alcoholism, vomiting, asthma). See `results/text_v1/neighbours.json`.

## Limitations

- Code labels are 1–6 words and some are truncated in the Stata file ("…cramps an..."). This is the
  setting where a domain-specific encoder has least advantage; free-text MIMIC-IV-ED chief
  complaints ("ETOH, SI", "Chest pain, NSTEMI, Transfer") are the real test of ClinicalBERT.
- Frozen encoder only. With ~700 distinct strings, fine-tuning is equivalent to a free per-code
  embedding, which section 3 already tests. Fine-tuning is implemented for MIMIC (`fusion_finetune`).
- Single validation year, used for comparison; no test-year claim.

## MIMIC-IV-ED pipeline (ready, demo-checked)

`src/mimic_cohort.py` builds the same four classes from MIMIC-IV-ED `edstays.disposition` plus the
first inpatient unit in `hosp.transfers` (ICU → critical care), with an "ICU within 24 h" sensitivity
label (92% agreement on the demo). Only triage-time fields are used: age, sex, arrival transport,
arrival hour, triage vitals, pain, acuity, chief complaint. Race, disposition, ED out-time,
`ed.diagnosis`, `ed.medrecon`, `ed.pyxis` and `ed.vitalsign` are excluded and asserted absent.
Splits are patient-level (all stays of one `subject_id` in one split).
`src/mimic_multimodal.py` trains XGBoost (± ClinicalBERT PCA), tabular MLP, text-only, frozen
ClinicalBERT fusion, a general-BERT fusion control, and end-to-end fine-tuned ClinicalBERT fusion.
All arms ran on the open demo (`--smoke`). The demo has 214 eligible stays, 70% admitted and
ICU-enriched, so its numbers are not results.
