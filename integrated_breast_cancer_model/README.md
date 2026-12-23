# Integrated Breast Cancer Research Model — Existing Models Only

## Purpose
This package integrates the three supplied ZIP projects without training new models or adding datasets. It preserves their trained artifacts and provides one inference entry point.

**Research prototype only. Not for diagnosis, prescribing, treatment selection or clinical decision-making.**

## Components and what they actually do

1. **Clinical model (`models/clinical/model.joblib`)** — two calibrated HistGradientBoosting-based classifiers trained on METABRIC clinical records. They estimate historical chemotherapy and hormone-therapy receipt patterns. These probabilities are NOT probabilities of treatment benefit.
2. **Gene-expression response model (`models/response/`)** — Random Forest pipeline trained on GSE25055 and externally evaluated on GSE25065. It classifies RD vs pCR in the represented neoadjuvant chemotherapy context. It does not compare drugs. The original artifact was serialized with scikit-learn 1.10.0; load it in a compatible environment. Incompatible loading is caught and reported; no response prediction is fabricated.
3. **CIViC genomic evidence (`data/breast_cancer_treatment_evidence.csv`)** — exact gene-variant matching and transparent evidence aggregation/ranking. The separate Random Forest evidence classifier is preserved at `models/genomic/civic_evidence_classifier.joblib` for provenance, but deliberately NOT used for treatment ranking because its reported 57.63% accuracy is below the 74.6% majority baseline and resistance recall is 13%. It predicts evidence-record significance, not patient treatment benefit.

## Input
See `example_patient.json`. The clinical model's actual trained features are:

- age, tumor_size (mm), stage, grade, nodes_positive, er, pr, her2, menopause, subtype, histology, cellularity, mutation_count.

Genomic alterations may be supplied as a comma-separated string or list, e.g. `BRCA1:Loss-of-function, PIK3CA:E545K`, or a list of `{ "gene": "BRCA1", "variant": "..." }` objects. Exact matching is required against the included CIViC-derived table.

Optional gene-expression input is a one-row CSV or pandas DataFrame/dict with the complete 12,548 expected gene features. Use the same preprocessing, platform and normalization as the original training pipeline. A raw VCF or mutation list is NOT a substitute for gene-expression measurements.

The following requested fields are accepted in the example schema but are not used by any supplied trained model: prior treatment history, medical history, kidney/liver function, quantitative ER/PR/HER2 expression, Ki-67 and CA 15-3. Do not interpret their presence as model use.

## Outputs

- Clinical historical-treatment pattern probabilities and model-specific threshold decisions.
- Rule-based receptor/genomic context flags, clearly separated from learned predictions.
- Ranked treatment-associated CIViC evidence with sensitivity, resistance, unsupported counts, evidence levels, ratings and citations.
- Optional RD/pCR output only if the expression model loads and a complete feature vector is provided.
- Explicit notices for missing genomic matches, unsupported tasks and unused inputs.

The system does NOT produce a validated individual treatment recommendation, patient-specific treatment-benefit probability, immunotherapy prediction, or named-drug response prediction.

## Install

Recommended: create a clean virtual environment using a Python version supported by scikit-learn 1.10.0 (prefer Python 3.12) and install the base requirements:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The response model was serialized under scikit-learn 1.10.0. Its original requirements file was UTF-16 encoded and included many unrelated packages. A minimal optional version pin is provided in `requirements-response-model.txt`. If that version is unavailable for your Python build, do not force-load the artifact; the integrated script reports the compatibility failure.

## Run

```bash
python integrated_model.py example_patient.json
```

Optional gene-expression CSV:

```bash
python integrated_model.py example_patient.json --expression-csv patient_gene_expression.csv --output report.json
```

The CSV must contain one patient row and every expected feature column. Feature names are in `models/response/feature_names.csv`.

## Evaluation and limitations

This is an integration package, not a newly trained or newly validated unified model. Original evaluation metrics are preserved in `original_sources/`:

- Clinical model: METABRIC 5-fold cross-validation metrics; historical treatment receipt labels; no external validation documented.
- Response model: GSE25055 CV and GSE25065 external validation; external AUC 0.7002, balanced accuracy 0.6298, pCR recall 0.3810 (as reported by its README).
- CIViC evidence classifier: 57.63% accuracy vs 74.6% majority baseline; resistance recall 13%; not used in ranking.
- CIViC ranking: deterministic evidence aggregation, not a statistical ML prediction and not a clinical suitability score.

No new accuracy score can honestly be assigned to the integrated package because it has no unified ground-truth outcome dataset or integrated evaluation cohort.

## Team handover

Send this entire ZIP to teammates. Keep model artifacts, feature list, evidence dataset and code together. Do not edit/re-save joblib artifacts under a different scikit-learn version. Review `MODEL_AUDIT.md` before use.
