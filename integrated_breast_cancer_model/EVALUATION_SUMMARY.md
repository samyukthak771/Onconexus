# Integration evaluation summary

## Checks performed in the build environment

- Python: 3.13.5
- pandas: 2.2.3
- numpy: 2.3.5
- scikit-learn: 1.8.0
- Unit tests: 2 passed, 0 failed.
- Clinical model: loaded and generated both historical treatment-pattern outputs. Loading emitted scikit-learn version warnings because the artifact was serialized with 1.9.1.
- CIViC evidence matching: all three example alterations matched the supplied evidence CSV; 30 treatment/regimen groups were ranked.
- Response model: not executed because the example patient does not include a 12,548-feature expression matrix. In this build environment, direct deserialization was separately attempted and failed with a scikit-learn 1.10.0 vs 1.8.0 compatibility error. The package reports this rather than fabricating a response.
- CIViC classifier: retained but not invoked for ranking due to the source project's reported 57.63% accuracy (below the 74.6% majority baseline) and 13% resistance recall.

## Example patient output (demonstration only)

- Historical chemotherapy receipt probability: 0.9519; threshold decision: true.
- Historical hormone-therapy receipt probability: 0.3743; threshold decision: false.
- Genomic evidence matches: BRCA1:LOSS-OF-FUNCTION, PIK3CA:E545K, ERBB2:AMPLIFICATION.
- Ranked treatment evidence groups: 30.
- Top evidence-ranked groups: Trastuzumab Emtansine, Pictilisib, Lapatinib + Trastuzumab, Olaparib, Trastuzumab.
- Gene-expression response: not run (no expression matrix supplied).

These clinical-model probabilities are historical treatment receipt estimates, not treatment-benefit probabilities. The evidence ranks are not clinical suitability scores. This is not an evaluation of unified treatment recommendation accuracy; no unified ground-truth labels were supplied.
