import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_selector as selector, ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)


# 1. Project paths and output directories

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "insurance_fraud_data" / "insurance_claim_fraud_dataset.csv"
)

RESULTS_DIR = PROJECT_DIR / "fraud_prediction_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGES_DIR = RESULTS_DIR / "fraud_prediction_images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load, shuffle, and inspect the dataset

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

TARGET = "fraudulent"

print("\nFraud distribution:")
print(df[TARGET].value_counts(dropna=False))

print("\nFraud distribution (%):")
print((df[TARGET].value_counts(normalize=True) * 100).round(2))


# 3. Convert the target to binary labels

y = (
    df[TARGET]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

if y.isna().any():
    raise ValueError(
        "Unexpected values in the fraudulent column. "
        f"Found: {df[TARGET].unique()}"
    )


# 4. Remove identifiers, dates, and potential data leakage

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
    TARGET,
]

X = df.drop(columns=drop_cols, errors="ignore")

print("\nDropped columns:")
print(drop_cols)
print("\nRemaining features:", X.shape[1])


# 5. Split into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
    shuffle=True,
)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))
print(
    "Records in both sets:",
    len(set(X_train.index) & set(X_test.index)),
)


# 6. Identify numerical, ordinal, and nominal features

numerical_col_selector = selector(dtype_exclude=object)
categorical_col_selector = selector(dtype_include=object)

numerical_cols = numerical_col_selector(X_train)
categorical_cols = categorical_col_selector(X_train)

ordinal_cols = [
    "education_level",
    "accident_severity",
    "claim_history_risk",
]

missing_ordinal_cols = [col for col in ordinal_cols if col not in X_train.columns]
if missing_ordinal_cols:
    raise ValueError(
        "Expected ordinal columns are missing from the dataset: "
        f"{missing_ordinal_cols}"
    )

nominal_cols = sorted(set(categorical_cols) - set(ordinal_cols))

print("\nNumerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))
print("Ordinal features:", len(ordinal_cols))
print("Nominal features:", len(nominal_cols))


# 7. Build the shared preprocessing pipeline

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant")),
        ("scaler", StandardScaler()),
    ]
)

ordinal_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder()),
    ]
)

nominal_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "nominal",
            OneHotEncoder(
                drop="if_binary",
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_transformer, numerical_cols),
        ("ordinal", ordinal_transformer, ordinal_cols),
        ("nominal", nominal_transformer, nominal_cols),
    ]
)


# 8. Define the model

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model),
    ]
)

# 9. Train the model

print("\nTraining Logistic Regression...")
model_pipeline.fit(X_train, y_train)
print("Training complete!")


# 9.1 Identify the most important features

# Retrieve the trained Logistic Regression coefficients.
classifier = model_pipeline.named_steps["classifier"]
coefficients = classifier.coef_[0]

# Get the fitted preprocessing pipeline.
fitted_preprocessor = model_pipeline.named_steps["preprocessor"]

# Get the transformed feature groups.
feature_importance = {}

# Numerical features: one coefficient per original feature.
for i, col in enumerate(numerical_cols):
    feature_importance[col] = abs(coefficients[i])

# Ordinal features: one coefficient per original feature.
ordinal_start = len(numerical_cols)

for i, col in enumerate(ordinal_cols):
    coefficient_index = ordinal_start + i
    feature_importance[col] = abs(coefficients[coefficient_index])

# Nominal features: combine the coefficients of their
# one-hot encoded values into one overall importance score.
nominal_start = ordinal_start + len(ordinal_cols)

nominal_encoder = (
    fitted_preprocessor
    .named_transformers_["nominal"]
    .named_steps["nominal"]
)

current_index = nominal_start

for i, col in enumerate(nominal_cols):

    # Determine how many encoded columns belong to this feature.
    category_count = len(nominal_encoder.categories_[i])

    if nominal_encoder.drop_idx_[i] is not None:
        category_count -= 1

    # Get the absolute coefficients for this feature's categories.
    category_coefficients = abs(
        coefficients[current_index:current_index + category_count]
    )

    # Sum the absolute coefficients to calculate overall importance.
    feature_importance[col] = category_coefficients.sum()

    current_index += category_count

# Create a sorted DataFrame of feature importance.
importance_df = pd.DataFrame(
    list(feature_importance.items()),
    columns=["Feature", "Importance"]
)

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n" + "=" * 45)
print("Logistic Regression Feature Importance")
print("=" * 45)

print(importance_df.to_string(index=False))

# Save feature importance results.
importance_path = RESULTS_DIR / "logistic_regression_feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

print(f"\nFeature importance saved to: {importance_path}")

# Plot the top 10 most important features.
top_features = importance_df.head(10).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Importance (Sum of Absolute Coefficients)")
plt.ylabel("Feature")
plt.title("Top 10 Most Important Features - Logistic Regression")
plt.tight_layout()

importance_plot_path = IMAGES_DIR / "logistic_regression_feature_importance.png"
plt.savefig(importance_plot_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Feature importance chart saved to: {importance_plot_path}")


# 10. Make predictions on the unseen test set

y_pred = model_pipeline.predict(X_test)

# Use model scores for ROC-AUC and the ROC curve.
y_scores = model_pipeline.predict_proba(X_test)[:, 1]


# 11. Evaluate the model

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_scores)

print("\n" + "=" * 45)
print("Logistic Regression Results")
print("=" * 45)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Fraudulent"],
        zero_division=0,
    )
)

print("\nConfusion Matrix:")
con_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
print(con_matrix)


# 12. Save evaluation plots

matrix_path = IMAGES_DIR / "logistic_regression_con_matrix.png"
matrix_display = ConfusionMatrixDisplay(
    confusion_matrix=con_matrix,
    display_labels=["Legitimate", "Fraudulent"],
)
matrix_display.plot()
matrix_display.figure_.tight_layout()
matrix_display.figure_.savefig(matrix_path, dpi=300, bbox_inches="tight")
plt.close(matrix_display.figure_)

roc_path = IMAGES_DIR / "logistic_regression_Roc.png"
roc_display = RocCurveDisplay.from_predictions(y_test, y_scores)
roc_display.figure_.tight_layout()
roc_display.figure_.savefig(roc_path, dpi=300, bbox_inches="tight")
plt.close(roc_display.figure_)


# 13. Save test-set evaluation results

test_results = pd.DataFrame(
    [
        {
            "Algorithm": "Logistic Regression",
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
        }
    ]
)

results_path = RESULTS_DIR / "logistic_regression_results.csv"
test_results.to_csv(results_path, index=False)

print(f"\nResults saved to: {results_path}")
print(f"Confusion matrix saved to: {matrix_path}")
print(f"ROC curve saved to: {roc_path}")
