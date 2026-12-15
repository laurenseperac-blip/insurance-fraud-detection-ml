import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import make_column_selector as selector, ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestClassifier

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
# select ordinal and nominal features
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

forest_model = RandomForestClassifier(random_state=42)

forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", forest_model)
])

search_space = {
    "classifier__n_estimators": [10, 100],
    "classifier__max_depth": [50],
    "classifier__criterion": ["entropy"] 
}
#7.73 min
print("\nRandomized search cross validation in progress...")
forest_search = RandomizedSearchCV(forest_pipeline, param_distributions=search_space, cv=5, scoring='roc_auc')
forest_search.fit(X_train, y_train);

print("Randomized search complete!")
print("\nBest score", forest_search.best_score_)
print("Best hyperparameters", forest_search.best_params_)
forest_search_results = pd.DataFrame(forest_search.cv_results_)
print(forest_search_results)

best_forest_model = RandomForestClassifier(n_estimators=100, max_depth=50, criterion='entropy', random_state=42)

forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", best_forest_model)
])

print("\nTraining Random Forest Classifier...")
forest_pipeline.fit(X_train, y_train)
print("Training complete!")

# Make predictions on unseen test records
forest_pred = forest_pipeline.predict(X_test)

# Probability that each claim is fraudulent
forest_prob = forest_pipeline.predict_proba(X_test)[:, 1]

# Model Evaluation
accuracy = accuracy_score(y_test, forest_pred)
precision = precision_score(y_test, forest_pred, zero_division=0)
recall = recall_score(y_test, forest_pred, zero_division=0)
f1 = f1_score(y_test, forest_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, forest_prob)

print("\n" + "=" * 45)
print("Random Forest Classification Results")
print("=" * 45)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    forest_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
))

print("Confusion Matrix:")
con_matrix = confusion_matrix(y_test, forest_pred, labels=[0, 1])
print(con_matrix)

forest_con_matrix_path = IMAGES_DIR / "forest_con_matrix.png"
display_matrix = ConfusionMatrixDisplay(confusion_matrix=con_matrix, display_labels=best_forest_model.classes_)
display_matrix.plot().figure_.savefig(forest_con_matrix_path)

forest_Roc_path = IMAGES_DIR / "forest_Roc.png"
display_RocCurve = RocCurveDisplay.from_predictions(y_test, forest_prob)
display_RocCurve.plot().figure_.savefig(forest_Roc_path)

print(forest_pipeline.get_params)

# impurity-based feature importances
feature_names = forest_pipeline[:-1].get_feature_names_out()
feature_importances = pd.Series(forest_pipeline[-1].feature_importances_, index=feature_names)
feature_importances = feature_importances.sort_values(ascending=False)

importance_path = RESULTS_DIR / "random_forest_feature_importance.csv"
feature_importances.head(10).to_csv(importance_path)

importance_plot_path = IMAGES_DIR / "random_forest_feature_importance.png"
# impurity-based feature importances graph
fig = plt.figure()
ax = feature_importances.head(10).plot.barh()
ax.set_title("10 Most Important Features: Random Forest")
ax.set_xlabel("Importance")
ax.set_ylabel("Feature")
ax.figure.tight_layout()
plt.savefig(importance_plot_path)

# Save evaluation results
forest_test_results = pd.DataFrame([{
    "Algorithm": "Random Forest Classifier",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "ROC-AUC": roc_auc
}])

forest_search_results_path = RESULTS_DIR / "random_forest_randomized_search_results.csv"
forest_search_results.to_csv(forest_search_results_path, index=False)
results_path = RESULTS_DIR / "random_forest_results.csv"
forest_test_results.to_csv(results_path, index=False)

print(f"\nResults saved to: {results_path}")