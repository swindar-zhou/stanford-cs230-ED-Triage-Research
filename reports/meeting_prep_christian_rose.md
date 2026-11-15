# Meeting prep: Dr. Christian Rose (Stanford Emergency Medicine)

Goal of the conversation: get clinical feedback on the triage-destination problem and our label
choices, learn which evaluation he would find convincing, and agree on a realistic path to Stanford
ED data, without the CS230 deliverable depending on it.

Sources are public papers (PubMed abstracts and open full text). Paper numbers are quoted from them;
everything about Stanford data access below is our understanding and should be confirmed with him.

## 1. 30-second pitch

> We predict, at triage, where an ED patient will go: home, ICU, ward, or another hospital. Alerts
> are scored at a fixed 5% alert budget, not only by AUROC. On national NHAMCS data (train 2020,
> validate 2021, 2022 locked), gradient boosting matches or beats our neural networks on tabular
> triage data. The one place a deep model helps is the reason-for-visit text: ClinicalBERT
> representations raise critical-care AUPRC, mostly on rare complaints. We have rebuilt the same
> task on MIMIC-IV-ED with free-text chief complaints, and I'd like your view on the labels and
> on what would make this useful at triage.

## 2. His work that matters for this project

| paper | his role | what it says | why it matters to us |
|---|---|---|---|
| Nguyen, Corbin, ..., **Rose**, Chen. *Developing ML models to personalize care levels among ED patients for hospital admission.* JAMIA 2021;28(11):2423. PMID 34402507 | co-author (EM) | ICU vs non-ICU need within 24 h of admission; GB best; ESI alone is weak | closest prior work to our critical-care task; details in section 3 |
| Nguyen, ..., **Rose**, Chen, Baiocchi. *Thick Data Analytics (TDA).* Am Stat 2024;78(4):456. PMID 39524529 | co-author | revisits the same ICU-24h model; a sampling procedure picks informative cases for clinician review; experts re-frame the prediction problem | basis for asking him to review our errors (section 6) |
| Chiacchia, ..., **Rose**, Kim, Wilson. *Predicting future organ support needs using longitudinal ED data.* Res Sq preprint 2026. PMID 41960319 | co-author | Stanford, 32,329 medical admissions (2022-24); organ support or death in 48 h (1.7%); transformer AUROC 0.84 / AUPRC 0.20 vs NEWS2; patient-level temporal split; Platt scaling; explicitly worries about alert burden at low prevalence | (a) an outcome less tied to ICU bed availability than "first unit = ICU"; (b) his group thinks in alert burden, matching our 5% budget metric |
| **Rose** et al. *Missingness in Action.* JMIR 2023;25:e49314. PMID 37995113 | first author | conference on missing data in health-care AI: data quality and bias, human input, trust | our strongest data finding is informative missingness (section 4) |
| **Rose**, Chen. *Learning from the EHR to implement AI in healthcare.* npj Digit Med 2024;7:330 | first author | AI risks repeating the EHR's burden and burnout | frame the model as reducing work, not adding alerts |
| **Rose**, Preiksaitis. *What do we mean when we say "AI"? Why context, not volume, should guide EM.* JACEP Open 2026 | first author | context of use matters more than amount of AI | state the decision point and the user (triage nurse) explicitly |
| **Rose** et al. *Will AI replace me? Automation susceptibility of EP tasks.* Ann Emerg Med 2026;88(5):551 | first author | AI replaces routine cognitive tasks and augments non-routine abstract ones | triage risk prediction is augmentation; don't pitch replacement |
| **Rose**, Díaz, Díaz. *Addressing medicine's dark matter.* i-JMR 2022 | first author | outcomes depend on factors we cannot observe | honest limits: triage data cannot see bed availability, goals of care, social context |
| **Rose** et al. *Ethical challenges for precision EM.* JMIR Form Res 2025 | first author | values, privacy, justice; ED as safety net | do a subgroup audit; race is excluded as a feature but used for evaluation |
| Taylor, ..., **Rose**, ... *AI to reduce diagnostic errors in EM.* Acad Emerg Med 2025 | co-author | AI for information gathering, CDS, feedback; clinicians as stakeholders | under-triage as a diagnostic-safety framing |

Also relevant: the Stanford ED dataset **MC-MED** (Kansal, Chen, Jin, Rajpurkar, Kim; Sci Data 2025,
PhysioNet). David Kim is a co-author with Rose on the organ-support preprint. See section 7.

## 3. Nguyen et al. (JAMIA 2021) next to this project

| | Nguyen et al. 2021 (Stanford) | this project |
|---|---|---|
| population | adult **admitted** ED patients, full code only (DNR/DNI excluded) | all adult ED visits with a destination; LWBS/AMA/died excluded |
| prediction time | admission order (mean 4.9 h after ED assignment) | **triage** |
| outcome | highest level of care within 24 h after admission (ICU direct or transfer within 24 h); secondary: level at hour 24 | 4 classes (discharge / critical care / ward / transfer) from the first inpatient unit; `icu_within_24h` sensitivity label is close to their primary outcome |
| features | demographics incl. race, insurance, language; ESI; ED vitals and **labs**; prior diagnoses; order counts (99,667 sparse features in the full regime) | triage-time only: vitals, pain status, ESI, arrival, age, sex, prior utilisation, Charlson, chief-complaint text; race excluded |
| missing data | MICE for ESI/height/weight plus missing indicators | median plus missing indicators, missing ESI kept as its own category, `pain_status` |
| split | temporal: train 2015-17, validate 2018, test 2019; also reported on test patients not seen in training | patient-level (primary), temporal (`--split temporal`, same design, also reports unseen patients), benchmark random split |
| models | FFNN, regularised LR, RF, GB; **GB best** | LR on ESI, XGBoost (± keywords, ± ClinicalBERT), MLP, text MLP, fusion, fine-tuned fusion |
| results | full GB AUROC 0.88 / AUPRC 0.65; simple (demographics + ESI + vitals) 0.82 / 0.52; **ESI alone 0.67 / 0.37**; at threshold 0.6 PPV 85%, sensitivity 30% | NHAMCS done; MIMIC pending full access |
| error analysis | neurosurgery, pulmonary hypertension, trauma services = 10-18% of errors; escalations (acute→ICU) 1.5× more often missed; 36% of false positives were intermediate-ICU patients | planned (section 6) |
| stated limits | practice-specific admission criteria; no real-time ICU bed availability; observational EHR | same, plus NHAMCS is survey data and MIMIC is one Boston hospital |

What we take from it:

1. **ESI looks strong or weak depending on the population.** ESI-only AUROC is 0.67 among admitted
   patients (Nguyen) but 0.80 for critical outcome across all ED visits (Xie et al. 2022 MIMIC
   benchmark). Conditioning on admission removes the easy negatives. We should always report which
   population an ESI comparison uses. Good point to raise; shows we read carefully.
2. **Temporal split with an "unseen patients" check** is their standard. Implemented the same way.
3. **Escalations are the hard cases.** Patients who go to the ward and step up to ICU within hours are
   where under-triage hurts and where models fail. Our 4-class label puts them in "ward"; our
   sensitivity label catches them. Ask which he considers the right target (Q3).
4. **Intermediate care is ambiguous.** A third of their false positives were intermediate-ICU
   patients. In MIMIC we map step-down units to "other inpatient", as NHAMCS does. Ask (Q4).
5. **Their best model uses labs and order counts, which do not exist at triage.** Our claim is
   narrower and earlier: what can be known at the triage desk. The chief complaint is the main
   information at that moment that trees use poorly.

## 4. What we found that he will care about

From NHAMCS (validation 2021, mean of 5 seeds, paired bootstrap CIs; full table in
[text_results.md](text_results.md)):

- XGBoost ≥ neural networks on tabular triage data (transfer recall@5%: XGBoost 32.8% vs
  28.2% for the best network). Xie et al. and Nguyen et al. found the same.
- ClinicalBERT label vectors vs learned code embeddings: critical-care AUPRC +0.015 [+0.003, +0.030],
  critical recall@5% +2.8 points [+0.1, +5.4]. Largest gain on rare complaints (AUPRC 0.176 → 0.249).
- ClinicalBERT ≈ general BERT on short code labels, so the free-text MIMIC chief complaint is the
  real test of clinical pretraining.

From the MIMIC-IV-ED demo audit (100 patients, ICU-enriched, so these show that an issue exists,
not its size; see [benchmark alignment](mimic_benchmark_alignment.md)):

- **Missingness is informative.** Any missing triage vital: 33% of critical-care stays vs 6-7% of
  other classes; missing ESI 15% vs 3%; non-numeric pain ("unable", "UA", "ett") 8/52 critical vs
  1/60 discharges. The public MIMIC benchmark drops stays with missing ESI, which removes some of
  the sickest patients. This connects directly to his *Missingness in Action* work.
- **`hadm_id` ≠ admission.** ED-observation encounters get an `hadm_id` even when the patient goes
  home; 12% of the benchmark's "hospitalised" stays in the demo were not admissions.
- **The benchmark's 10 complaint keywords cover 28% of complaints**, which leaves room for text models.

## 5. Agenda (30 min)

| min | topic |
|---|---|
| 0-3 | thanks; who I am; CS230 timeline |
| 3-6 | pitch (section 1), one figure: recall at alert budget, ESI vs XGBoost vs ClinicalBERT fusion |
| 6-12 | link to his ICU-24h paper; label questions (Q1-Q4) |
| 12-18 | what would make a triage model useful: alert budget, who sees it, failure modes (Q5-Q7) |
| 18-25 | data: MC-MED now, STARR later (section 7) |
| 25-30 | concrete next step and follow-up |

## 6. Questions (pick 5-6)

Labels and outcomes

1. At triage, which target is most useful clinically: final destination, ICU within 24 h, or organ
   support / death (as in the organ-support preprint)?
2. Our first-unit label depends on bed availability and boarding. How did your group handle capacity
   effects in the ICU-24h work, and is organ support the better answer?
3. Ward-then-ICU escalations within hours: positives or negatives for a triage model?
4. Step-down / intermediate care: closer to ICU or to ward for this purpose?
5. "Hospital transfer" is a target in NHAMCS. Does it mean anything operationally at Stanford?

Usefulness

6. In the triage workflow, who would see a risk score (triage nurse, charge nurse, physician in
   triage), and what alert rate is tolerable? Our 5% budget is a guess; the organ-support paper
   raises the same tradeoff.
7. Is the chief complaint at Stanford typed free text or picked from a list? This decides whether a
   language model adds anything there.
8. Which under-triage failures worry you most (e.g., elderly with vague complaints, atypical ACS,
   sepsis with normal triage vitals)? We can build those as evaluation slices.

Collaboration

9. Would you or a resident review ~30 cases chosen by a TDA-style sampling procedure (confident
   misses, confident false alarms, text vs tabular disagreement)? Note: MIMIC and MC-MED rows can
   only be shown to people with PhysioNet credentials; the open demo can be shown to anyone.
10. For a Stanford validation, is MC-MED the right starting point, and what are its known pitfalls?

## 7. Stanford data: options, from easiest to hardest

**A. MC-MED (PhysioNet, credentialed). Best fit for this quarter.**
Stanford Health Care ED, 118,385 adult visits to **monitored beds**, 70,545 patients, Sep 2020 to
Sep 2022, dates shifted. `visits.csv` has `Triage_acuity` (ESI), the six triage vitals, `CC`
(chief complaint), `Means_of_arrival`, `ED_dispo` (ICU is one of its values), `Admit_service`, and
prior-diagnosis and visit-history tables. Random patient-level and chronological splits are provided.
Access: the same PhysioNet credential and CITI "Data or Specimens Only Research" course as MIMIC, plus
the DUA. **No IRB needed.** So "can we train on Stanford ED data" is mostly yes, through MC-MED.
Caveats to raise with him:
- monitored beds only, so sicker than the full ED;
- COVID-era years;
- check how `ED_dispo` encodes transfer and observation.

Plan: add an MC-MED adapter to `src/mimic_cohort.py` that maps `ED_dispo` to the same 4 classes. Then
report MIMIC (Boston) → MC-MED (Stanford) external validation alongside NHAMCS (national).

**B. Code-to-data validation on STARR, run by his team.**
Nguyen et al. note that STARR data are available for research after IRB approval through the Stanford
Research Informatics Center. If his group already has an approved protocol and ED cohort, we hand
over a containerised pipeline. They run it and return aggregate metrics only. Low cost for them, and
no data leaves Stanford. Ask whether their protocol allows that.

**C. Join his protocol as student personnel.**
IRB amendment, CITI, STARR access, Stanford secure compute. Realistically weeks to months: a
post-CS230 research project (SAEM abstract or JAMIA Open), not a dependency for the course.

Do not ask for a raw data export. Do not make the CS230 deliverable depend on B or C.

## 8. How to come across

- Lead with the clinical problem (under-triage) and the alert-budget framing, not model architecture.
- Say plainly that boosting beats our deep nets on tabular data; this matches his own papers.
- Don't say "beats doctors" or "beats the benchmark". Our labels differ from published ones, and
  being able to explain why is the credibility point.
- Show that we thought about missingness, leakage and splits; these are his recurring themes.
- Ask for a small, bounded thing: 30 minutes of case review, or a pointer to the MC-MED team.

## 9. Before the meeting

- [ ] Read the full text of Nguyen et al. 2021 (JAMIA, open access) and skim the TDA paper.
- [ ] Have one figure ready: recall at alert budget for ESI-only, XGBoost and ClinicalBERT fusion (NHAMCS now).
- [ ] Submit the MC-MED access request; the PhysioNet credential and CITI course already cover most of it.
- [ ] One-page PDF of sections 1, 3 and 4 to leave with him.
- [ ] Know the CS230 deadlines so any ask fits inside them.

## 10. Follow-up email (send within 24 h)

> Dr. Rose, thank you for your time today. Summary of what I heard: [labels / alert budget / data].
> Next steps on my side: (1) [MC-MED adapter and external validation by DATE]; (2) [label change].
> If you are open to it, I would value 30 minutes of case review once the error sample is ready
> around [DATE]. Repository and notes: [link, if the repo is shared with him].
