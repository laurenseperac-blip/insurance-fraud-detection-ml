import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import make_column_selector as selector, ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import tree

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

tree_model = DecisionTreeClassifier(random_state=42)

tree_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", tree_model)
])

params = {}
params['classifier__criterion'] = ['entropy', 'gini']
params['classifier__max_depth'] = [10, 50]

#3.27 min
print("\nGrid search cross validation in progress...")
tree_search = GridSearchCV(tree_pipeline, params, cv=5, scoring='roc_auc')
tree_search.fit(X_train, y_train);

print("Grid search complete!")
print("\nBest score", tree_search.best_score_)
print("Best hyperparameters", tree_search.best_params_)

tree_grid_search_results = pd.DataFrame(tree_search.cv_results_)
print(tree_grid_search_results)

best_tree_model = DecisionTreeClassifier(criterion='entropy', max_depth=10, random_state=42)

tree_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", best_tree_model)
])

print("\nTraining Decision Tree Classifier...")
tree_pipeline.fit(X_train, y_train)
print("Training complete!")

# Make predictions on unseen test records
tree_pred = tree_pipeline.predict(X_test)

# Probability that each claim is fraudulent
tree_prob = tree_pipeline.predict_proba(X_test)[:, 1]


# Model Evaluation
accuracy = accuracy_score(y_test, tree_pred)
precision = precision_score(y_test, tree_pred, zero_division=0)
recall = recall_score(y_test, tree_pred, zero_division=0)
f1 = f1_score(y_test, tree_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, tree_prob)

print("\n" + "=" * 45)
print("Decision Tree Classification Results")
print("=" * 45)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    tree_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
))

print("Confusion Matrix:")
con_matrix = confusion_matrix(y_test, tree_pred, labels=[0, 1])
print(con_matrix)

tree_con_matrix_path = IMAGES_DIR / "tree_con_matrix.png"
display_matrix = ConfusionMatrixDisplay(confusion_matrix=con_matrix, display_labels=tree_pipeline.classes_)
display_matrix.plot().figure_.savefig(tree_con_matrix_path)

tree_Roc_path = IMAGES_DIR / "tree_Roc.png"
display_RocCurve = RocCurveDisplay.from_predictions(y_test, tree_prob)
display_RocCurve.plot().figure_.savefig(tree_Roc_path)

# impurity-based feature importances
feature_names = tree_pipeline[:-1].get_feature_names_out()
feature_importances = pd.Series(tree_pipeline[-1].feature_importances_, index=feature_names).sort_values(ascending=False)

importance_path = RESULTS_DIR / "decision_tree_feature_importance.csv"
feature_importances.head(10).to_csv(importance_path)

importance_plot_path = IMAGES_DIR / "decision_tree_feature_importance.png"
# impurity-based feature importances graph
fig = plt.figure()
ax = feature_importances.head(10).plot.barh()
ax.set_title("10 Most Important Features: Decision Tree")
ax.set_xlabel("Importance")
ax.set_ylabel("Feature")
ax.figure.tight_layout()
plt.savefig(importance_plot_path)

fig = plt.figure(figsize=(65,25))
_ = plot_tree(best_tree_model, fontsize=5,
                  feature_names=feature_names,
                  class_names = {0: 'no', 1:'yes'},
                  filled=True, rounded=True
                  )
tree_plot_path = IMAGES_DIR / "tree_plot.png"
plt.savefig(tree_plot_path)

plot_tree(best_tree_model, max_depth= 2, 
          feature_names= feature_names,
          class_names = {0: 'no', 1:'yes'}, 
          filled=True, rounded=True,
          fontsize=5)
plt.show()

# Save evaluation results
tree_test_results = pd.DataFrame([{
    "Algorithm": "Decision Tree Classifier",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "ROC-AUC": roc_auc
}])

tree_grid_search_results_path = RESULTS_DIR / "decision_tree_grid_search_results.csv"
tree_grid_search_results.to_csv(tree_grid_search_results_path, index=False)
results_path = RESULTS_DIR / "decision_tree_results.csv"
tree_test_results.to_csv(results_path, index=False)

print(f"\nResults saved to: {results_path}")