# Model audit and integration boundaries

| Artifact | Original task | Integration use | Key caveat |
|---|---|---|---|
| Clinical `model.joblib` | Historical chemotherapy/hormone treatment receipt | Used for those two outputs only | Not treatment benefit; historical METABRIC cohort |
| GSE25055 Random Forest | RD vs pCR gene-expression classification | Optional; guarded for version compatibility | Not drug-specific; limited external pCR recall |
| CIViC Random Forest | Evidence record Sensitivity vs Resistance classification | Preserved, not used in ranking | Below majority baseline; resistance recall 13%; not patient-level |
| CIViC evidence CSV | Evidence association table | Exact variant matching and transparent ranking | Evidence counts are not probability or patient suitability |

## Input coverage

Clinical trained features: age, tumor_size, stage, grade, nodes_positive, ER, PR, HER2, menopause, subtype, histology, cellularity, mutation_count.

Genomic ranker: exact gene + variant pairs present in supplied evidence CSV.

Gene-expression model: all 12,548 gene expression features in the original feature list.

Not used by supplied trained models: previous treatment history, medical history, kidney function, liver function, quantitative ER/PR/HER2 expression, Ki-67, CA 15-3, and most named genomic statuses as individual model features. BRCA/PIK3CA flags in the original clinical code are rule-based only.

## Clinical interpretation boundaries

- No learned HER2-targeted, other targeted or immunotherapy treatment-category model is included.
- HER2/ER/PR/BRCA/PIK3CA context flags are rule-based and not independent clinical eligibility determinations.
- No model estimates benefit for a named drug.
- No model combines all inputs into a validated treatment recommendation.
- Do not average or combine the probabilities from the different tasks.
