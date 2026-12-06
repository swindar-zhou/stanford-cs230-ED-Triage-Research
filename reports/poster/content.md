# Poster content draft

Format: 30 × 20 in landscape, 3 columns (results column widest). Target about 800 words of text, not
counting figure labels. Every number comes from `reports/final/main.tex` (MC-MED / MIMIC: locked test;
NHAMCS: 2021 validation unless marked).

---

## Header

**Title:** Predicting where emergency patients go, from triage alone

**Author:** Swindar Zhou · Advisor: Prof. Alexander Ioannidis · Stanford CS230, Fall 2026

**Footer:** swindar@stanford.edu · github.com/swindar-zhou/stanford-cs230-ED-Triage-Research (QR code)

---

## Column 1: problem, data, model

### Problem

- At triage, the nurse assigns an **urgency level (ESI)**. Nobody predicts **where the patient will go**.
- ESI is a poor proxy for destination. At Stanford, **17%** of ICU patients were triaged ESI 3–5, and
  **34%** of ESI 1–2 patients went home.
- Knowing the destination at triage would let staff request a bed hours earlier and see likely ICU
  patients sooner.

**Task:** one adult ED visit's triage record → probability of each destination.

*Inputs:* age, sex, arrival mode, first vitals, ESI, **free-text chief complaint**, prior visits, comorbidities.
*Outputs:* admission (ward, observation or ICU) and ICU. NHAMCS also has hospital transfer.

### Data

| Source | Setting | Visits | Split |
|---|---|---|---|
| NHAMCS 2020–22 | US national sample | 34,142 | by year |
| MC-MED | Stanford ED | 118,385 | by patient |
| MIMIC-IV-ED | BIDMC, Boston | 402,356 | by patient |

- Triage-time fields only. Unit tests check that no post-triage field leaks in.
- Race, ethnicity and payer are not inputs. They are used only for a subgroup audit.
- The credentialed data stayed on an encrypted AWS instance. Only aggregate metrics left it.

### Model

**[Figure: fusion network diagram]**
Tabular features → 64-unit MLP branch. Chief complaint → **frozen BERT** → mean-pool (768) → 64-unit branch.
Concatenate → 32-unit head → softmax over destinations.

- Admission = 1 − P(discharge), ICU = P(ICU).
- Baselines: ESI alone, logistic regression, XGBoost, tabular MLP.
- Losses: cross-entropy, class-weighted, focal (γ = 2).
- Text-encoder control: general BERT vs. **ClinicalBERT**.

### Evaluation

- **Alert budget:** flag the top 5% of visits by risk, then report recall and PPV. This fixes the
  clinical workload rather than a probability threshold.
- The test splits were scored **once**, after all model selection on validation.
- 5 seeds per neural model. 95% CIs from a patient-level bootstrap (1,000 replicates).

---

## Column 2 (widest): results at Stanford, and rare classes

### Headline numbers (big callouts)

> **0.848** admission AUROC (ESI alone: 0.683)
>
> **57%** of ICU admissions caught when flagging 5% of visits (ESI alone: 36%)

### Stanford held-out patients (11,665 visits)

**[Figure: bar chart of admission AUROC and ICU recall at 5% for ESI, XGBoost, and fusion]**

| Model | Adm AUROC | ICU AUROC | ICU recall @5% |
|---|---|---|---|
| ESI only | 0.683 | 0.812 | 36% |
| XGBoost, tabular | 0.829 | 0.895 | 55% |
| Fusion, general BERT | **0.848** | **0.908** | 59% |
| Fusion, ClinicalBERT | **0.848** | 0.906 | 57% |

- **Beats ESI by a wide margin:** +0.165 admission AUROC [0.156, 0.173], and +21 points of ICU recall
  [15, 28].
- **Free text helps:** fusion vs. XGBoost on the same tabular features gives +0.019 admission AUROC
  [0.016, 0.023]. The ICU difference is small and uncertain.
- **Clinical pretraining does not help:** general BERT matches ClinicalBERT within 0.003 AUROC, and every
  CI covers zero. Triage complaints are short and use everyday words.
- **Robust:** the same ordering holds on a temporal split.

### Rare destinations are a ranking problem (NHAMCS)

**[Figure: recall vs. % of visits flagged, critical care and transfer]**

- Under argmax, the MLP **never** predicts critical care: its highest critical-care probability on any
  visit is 0.31.
- But it **ranks** critical care well: AUROC 0.84. Flagging the top 5% catches 30% of cases.
- Class weighting and focal loss **do not beat** plain cross-entropy at the same number of alerts.
  Transfer recall drops 9.4 points [4.7, 14.3].
- Reweighting also makes calibration **8–20× worse**, and temperature scaling cannot repair it.

---

## Column 3: across hospitals, and takeaways

### Trained in Boston, tested at Stanford

- Each model was trained on MIMIC with the 11 features both sites share, plus the complaint text, and
  scored unchanged at Stanford.
- Fusion admission AUROC fell from **0.865** in Boston to **0.807** at Stanford. ICU AUROC fell from
  0.926 to 0.863.

**[Figure: gap decomposition, feature loss (purple) vs. site shift (orange)]**

- **Admission:** the 0.041 gap is roughly half missing features (prior visits, comorbidities) and half
  hospital.
- **ICU:** almost all **site shift in the text branch**: 0.038 for fusion vs. 0.006 for XGBoost.
- **Why:** Boston complaints are typed by the nurse, while Stanford's look like pick-list entries. The
  same words map to different outcomes.

### Takeaways (highlighted block)

1. Triage-time deep learning **predicts disposition far better than ESI**.
2. A **pretrained language model of the complaint** adds signal. Clinical pretraining does not.
3. For rare classes, **pick the decision rule (alert budget), not a reweighted loss**.
4. When moving to a new hospital, reuse the vitals/ESI part of the model and **retrain the text branch locally**.

### Limitations and next steps

- Observed disposition reflects bed supply and local practice, not the ideal destination.
- MC-MED covers a single academic ED, and label definitions differ across sources.
- Next: Stanford → Boston transfer, fine-tuning the text encoder at the new site, and more NHAMCS years.

### References (small)

Xie et al. 2022 (MIMIC-IV-ED benchmark) · Hong et al. 2018 · Devlin et al. 2019 (BERT) · Alsentzer et al.
2019 (ClinicalBERT) · Chen & Guestrin 2016 (XGBoost) · Lin et al. 2017 (focal loss) · MC-MED, MIMIC-IV-ED,
NHAMCS datasets.

**Acknowledgments:** Prof. Alexander Ioannidis for advising on study design and evaluation. Data from
PhysioNet (MC-MED, MIMIC-IV-ED) under their data use agreements, and CDC NCHS (NHAMCS). Compute from CS230
AWS credits.
