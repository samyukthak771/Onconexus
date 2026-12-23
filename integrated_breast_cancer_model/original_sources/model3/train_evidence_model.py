
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load existing treatment dataset
DATA_PATH = (
    "data/processed/"
    "breast_cancer_treatment_evidence.csv"
)

OUTPUT_DIR = "models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading treatment evidence...")
df = pd.read_csv(DATA_PATH, low_memory=False)

# 2. Clean important fields
for col in [
    "gene", "variant", "therapies", "disease",
    "evidence_level", "evidence_direction",
    "significance", "citation", "evidence_id"
]:
    df[col] = df[col].fillna("").astype(str).str.strip()

df["rating"] = df["rating"].fillna(-1).astype(str)

# 3. Create combined gene-variant information
df["gene_variant"] = (
    df["gene"] + " " + df["variant"]
).str.strip()

# 4. One training example per unique evidence record.
# Keep all associated gene-variant relationships together.
def combine_unique(values):
    items = sorted(set(
        value for value in values if value
    ))
    return " | ".join(items)

grouped = df.groupby("evidence_id", as_index=False).agg({
    "gene_variant": combine_unique,
    "therapies": "first",
    "disease": "first",
    "evidence_level": "first",
    "evidence_direction": "first",
    "rating": "first",
    "significance": "first",
    "citation": "first"
})

print("Unique evidence records:", len(grouped))

# 5. Define features and target
feature_columns = [
    "gene_variant",
    "therapies",
    "disease",
    "evidence_level",
    "evidence_direction",
    "rating"
]

X = grouped[feature_columns]
y = grouped["significance"]
groups = grouped["citation"]

print("\nTarget distribution:")
print(y.value_counts())

# 6. Split by citation to reduce research-paper leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 7. Build ML pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            feature_columns
        )
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        )
    )
])

# 8. Train
print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# 9. Evaluate
predictions = model.predict(X_test)

print("\n================================")
print("MODEL EVALUATION")
print("================================")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions), 4)
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 10. Save model
model_path = os.path.join(
    OUTPUT_DIR,
    "civic_evidence_classifier.joblib"
)

joblib.dump({
    "model": model,
    "feature_columns": feature_columns,
    "target": "significance",
    "classes": list(model.classes_),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "warning": (
        "Classifies CIViC evidence records. "
        "Not a patient treatment response predictor."
    )
}, model_path)

print("\nModel saved:", model_path)
print("\nTRAINING COMPLETED")
