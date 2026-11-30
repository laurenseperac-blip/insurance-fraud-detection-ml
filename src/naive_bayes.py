import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.compose import make_column_selector as selector, ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "insurance_fraud_data" / "insurance_claim_fraud_dataset.csv"
)

RESULTS_DIR = PROJECT_DIR / "fraud_prediction_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGES_DIR = PROJECT_DIR / "fraud_prediction_results" / "fraud_prediction_images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)

# shuffle data
df = df.sample(frac=1, random_state=42)
df = df.reset_index(drop=True)
df.head()

TARGET = "fraudulent"
print("\nFraud distribution:")
print(df[TARGET].value_counts(dropna=False))

print("\nFraud distribution (%):")
print((df[TARGET].value_counts(normalize=True) * 100).round(2))


# Convert the target to binary labels
y = (
    df[TARGET]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

if y.isna().any():
    raise ValueError(
        "Unexpected values in the fraudulent column."
        f"Found: {df[TARGET].unique()}"
    )

# Remove identifiers, dates, and potential leakage

drop_cols = [
    "claim_id",
    "policy_id",
    "customer_id",
    "customer_name",
    "claim_date",
    "incident_date",
    "policy_start_date",
    "claim_status",
    "approved_amount",
    "payout_amount",
    "fraud_risk_score",
    TARGET
]

X = df.drop(columns=drop_cols, errors="ignore")
print("\nDropped columns:")
print(drop_cols)
print("\nRemaining features:", X.shape[1])

# Split into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y, shuffle=True)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))
# Check that the same record does not appear in both sets
print("Records in both sets:", len(set(X_train.index) & set(X_test.index)))

# organize columns
numerical_col_selector = selector(dtype_exclude=object)
categorical_col_selector = selector(dtype_include=object)
numerical_cols = numerical_col_selector(X_train)
categorical_cols = categorical_col_selector(X_train)
# select ordinal and nominal columns
ordinal_cols = ['education_level', 'accident_severity', 'claim_history_risk']
nominal_cols = list(set(categorical_cols) - set(ordinal_cols))
print("\nNumerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))


numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant')),
    ('scalar', StandardScaler())
])
ordinal_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ordinal', OrdinalEncoder().set_output(transform="pandas"))
])
nominal_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
     ('nominal', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('numerical', numerical_transformer, numerical_cols),
        ('ordinal', ordinal_transformer, ordinal_cols),
        ('nominal', nominal_transformer, nominal_cols)
        ])

bayes_model = GaussianNB()

bayes_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", bayes_model)
])

k = 5
kfold = KFold(n_splits=k, shuffle=True, random_state=42)

scoring = { 
    "accuracy" : "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = cross_validate(bayes_pipeline, X_train, y_train, cv=kfold, scoring=scoring, return_train_score=True)

bayes_kfold_scores = pd.DataFrame({
    "Fold": range(1, k +1),
    "Train accuracy": cv_results["train_accuracy"],
    "Val accuracy": cv_results["test_accuracy"],
    "Train precision": cv_results["train_precision"],
    "Val precision": cv_results["test_precision"],
    "Train recall": cv_results["train_recall"],
    "Val recall": cv_results["test_recall"],
    "Train f1-score": cv_results["train_f1"],
    "Val f1-score": cv_results["test_f1"],
    "Train roc_auc": cv_results["train_roc_auc"],
    "Val roc_auc": cv_results["test_roc_auc"]
}).set_index("Fold")
print(bayes_kfold_scores)

bayes_mean_std = pd.DataFrame({
    "Mean": bayes_kfold_scores.mean(),
    "Standard deviation": bayes_kfold_scores.std(ddof=0)
})
print(bayes_mean_std)


print("\nTraining Naive Bayes Classifier...")
bayes_pipeline.fit(X_train, y_train)
print("Training complete!")

# Make predictions on unseen test records
bayes_pred = bayes_pipeline.predict(X_test)

# Probability that each claim is fraudulent
bayes_prob = bayes_pipeline.predict_proba(X_test)[:, 1]

# Model Evaluation
accuracy = accuracy_score(y_test, bayes_pred)
precision = precision_score(y_test, bayes_pred, zero_division=0)
recall = recall_score(y_test, bayes_pred, zero_division=0)
f1 = f1_score(y_test, bayes_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, bayes_prob)

print("\n" + "=" * 45)
print("Naive Bayes Classification Results")
print("=" * 45)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    bayes_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
))

print("Confusion Matrix:")
con_matrix = confusion_matrix(y_test, bayes_pred, labels=[0, 1])
print(con_matrix)

bayes_con_matrix_path = IMAGES_DIR / "bayes_con_matrix.png"
display_matrix = ConfusionMatrixDisplay(confusion_matrix=con_matrix, display_labels=bayes_model.classes_)
display_matrix.plot()
display_matrix.plot().figure_.savefig(bayes_con_matrix_path)
bayes_con_matrix_path = IMAGES_DIR / "bayes_con_matrix.png"

bayes_Roc_path = IMAGES_DIR / "bayes_Roc.png"
display_RocCurve = RocCurveDisplay.from_predictions(y_test, bayes_prob)
display_RocCurve.plot()
display_RocCurve.plot().figure_.savefig(bayes_Roc_path)


# Save evaluation results
bayes_test_results = pd.DataFrame([{
    "Algorithm": "Naive Bayes Classifier",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "ROC-AUC": roc_auc
}])

bayes_kfold_results_path = RESULTS_DIR / "naive_bayes_kfold_results.csv"
bayes_kfold_scores.to_csv(bayes_kfold_results_path, index=False)
bayes_mean_std_results_path = RESULTS_DIR / "naive_bayes_mean_std_results.csv"
bayes_mean_std.to_csv(bayes_mean_std_results_path, index=False)
results_path = RESULTS_DIR / "naive_bayes_results.csv"
bayes_test_results.to_csv(results_path, index=False)

print(f"\nResults saved to: {results_path}")