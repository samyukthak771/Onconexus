
# Breast Cancer Research ML Model

## 1. Project Overview

This project develops a machine learning model to classify breast cancer treatment response using gene-expression data.

The model predicts two research outcome classes:

- RD – Residual Disease
- pCR – Pathological Complete Response

The model was trained using GSE25055 and externally evaluated using GSE25065.

The prediction task relates to the neoadjuvant chemotherapy treatment context represented in these datasets.

## 2. Datasets

### Training dataset
- Dataset: GSE25055
- Labelled samples: 306
- RD: 249
- pCR: 57
- Gene features: 12,548

### External validation dataset
- Dataset: GSE25065
- Labelled samples: 182
- RD: 140
- pCR: 42
- Gene features: 12,548

## 3. Data Processing

- Downloaded GEO series matrix files.
- Mapped GPL96 probes to gene symbols.
- Excluded ambiguous gene mappings.
- Combined multiple probes belonging to a gene using median expression.
- Joined gene-expression values with response labels.
- Prepared consistent feature columns across both datasets.

## 4. Machine Learning Model

Algorithm: Random Forest Classifier

Parameters:
- Number of estimators: 300
- Class weight: balanced
- Random state: 42
- Feature selection: SelectKBest (ANOVA F-test)
- Selected features: 100

The preprocessing and feature-selection steps are included in the saved sklearn pipeline.

## 5. Model Evaluation

### Five-fold cross-validation on GSE25055

- Balanced Accuracy: 0.6807
- ROC-AUC: 0.7914
- Macro F1-score: 0.6587

### External validation on GSE25065

- Accuracy: 0.7637
- Balanced Accuracy: 0.6298
- ROC-AUC: 0.7002
- Macro F1-score: 0.64
- pCR Recall: 0.3810

The model performed better at identifying RD than pCR.

## 6. Model Files

- `models/GSE25055_random_forest_pipeline.joblib` – Trained pipeline.
- `src/predict.py` – Prediction function.
- `feature_names.csv` – Ordered list of 12,548 gene features.
- `requirements.txt` – Python dependencies.

## 7. Installation

```bash
pip install -r requirements.txt
```

## 8. Prediction

Import the prediction function:

```python
from src.predict import predict_response
```

Provide a pandas DataFrame containing all 12,548 gene-expression features.

```python
result = predict_response(input_data)
print(result)
```

The function returns:
- Predicted class
- Class probabilities for RD and pCR

Input gene names must match the exported feature list. The function automatically reorders the columns.

## 9. Limitations

- This is a research and educational prototype.
- The model does not compare different treatment options.
- It does not identify the best treatment for an individual.
- External validation performance, especially pCR recall, is limited.
- It is not clinically validated.

Not for diagnosis, treatment selection, prescribing, or clinical decision-making.
