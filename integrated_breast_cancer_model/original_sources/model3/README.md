# Breast Cancer Genomic Research Evidence Prioritization

## Project purpose
This project organizes CIViC breast cancer clinical evidence
and ranks treatment-associated evidence for supplied genomic alterations.

## Files
- models/civic_evidence_classifier.joblib:
  Experimental evidence classifier.
- rank_treatments.py:
  Evidence-based treatment ranking script.
- train_evidence_model.py:
  Model training script.
- data/processed/breast_cancer_treatment_evidence.csv:
  Curated evidence dataset used by the ranker and training script.

## Setup
Install Python 3.10 or later.

Run:
pip install -r requirements.txt

## Run the evidence ranker
Run:
python rank_treatments.py

Enter alterations in GENE:VARIANT format.
Example:
BRCA1:Loss-of-function, PIK3CA:E545K, ERBB2:Amplification

Results are saved to:
outputs/treatment_ranking.csv

## Retrain the experimental classifier
Run:
python train_evidence_model.py

## Model evaluation
The experimental classifier was evaluated on 59 held-out
evidence records grouped by citation.

Accuracy: 57.63%

Resistance recall: 13%

A majority-class baseline achieved approximately 74.6%
accuracy on the same test split. Therefore, the classifier
is not reliable and should not be used for treatment ranking.

## Important limitations
- This dataset contains curated research evidence, not
  patient-level treatment outcomes.
- The ranking summarizes matched research evidence.
- It does not predict patient treatment response.
- It does not determine clinical suitability or recommend
  treatment for an individual.
- Conflicting evidence should be reviewed carefully.
- Missing evidence does not mean a treatment is ineffective.
- Evidence levels are CIViC classifications, not direct
  measures of patient-specific treatment benefit.

This project is for research and educational purposes only.
It is not a clinical decision-support system.

## Data provenance
The source dataset was prepared from CIViC release files
dated 01-Dec-2026. Preserve the original source attribution
and citations when using or sharing the dataset.
