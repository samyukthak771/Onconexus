# Breast Cancer Treatment Decision-Support Model (research prototype)

For oncologist review only. Not validated for clinical use.

## What it does
Predicts, from clinical features, whether a patient is likely to receive **chemotherapy** and/or **hormone therapy**,
with probability, supporting factors (occlusion-based), borderline alternatives, and rule-based eligibility flags.

## Quick start
    pip install -r requirements.txt
    python predict.py example_patient.json
Input fields: age, tumor_size (mm), stage (0-4), grade (1-3), nodes_positive, er/pr/her2 ("Positive"/"Negative"),
menopause ("Pre"/"Post"), subtype (PAM50: LumA, LumB, Her2, Basal, claudin-low, Normal), histology, cellularity, mutation_count.
Missing fields are allowed.

## Performance (5-fold cross-validation, METABRIC, n≈1,980 labelled women)
See metrics.json. Selected model: gradient boosting + sigmoid calibration for both tasks.
- Chemotherapy: AUC 0.94, accuracy 0.88 (majority baseline 0.79), balanced accuracy 0.87
- Hormone therapy: AUC 0.84, accuracy 0.74 (majority baseline 0.61), balanced accuracy 0.76
Thresholds were tuned on out-of-fold predictions; accuracy at 0.5 is also in metrics.json.

## Important limitations
- Labels are treatments patients **actually received** (METABRIC, UK/Canada, diagnosed ~1990s-2000s), not proven-optimal treatments.
  The model learns historical practice and will reproduce its biases and outdated patterns.
- Only chemotherapy and hormone therapy had labels. HER2-targeted, other targeted and immunotherapy categories
  could NOT be trained (no such labels in the supplied data; METABRIC predates routine trastuzumab use in the cohort).
  Those appear only as rule-based eligibility flags, which are not learned or validated.
- Not in the trained model (absent from METABRIC or no labels): Ki-67, CA 15-3, kidney/liver function, prior treatment/medical history,
  BRCA1/BRCA2/PIK3CA/TP53 status. TCGA genomics (BRCA1/2, PIK3CA, ESR1 alterations; MKI67, CD274 mRNA) lacks treatment labels, so it was not used for training.
- Treatment-response prediction was not trained (no response labels). Survival columns were deliberately excluded to avoid leakage.
- No external validation. Cohort/hospital identifiers were excluded so the model does not learn site-specific practice.
