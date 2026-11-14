
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "insurance_claim_fraud_dataset.csv"
RESULTS_PATH = PROJECT_ROOT / "results"

RESULTS_PATH.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Convert target into binary values
df["fraudulent"] = (
    df["fraudulent"].str.lower().map({"yes": 1, "no": 0})
)

# 2. Remove excluded columns

excluded_columns = [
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
    "fraudulent"
]

X = df.drop(columns=excluded_columns)
y = df["fraudulent"]

print("Remaining features:", X.shape[1])

# 3. Identify numerical and categorical features

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

# 4. Split training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Preprocess features

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 6. Create SVM model

svm_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LinearSVC(
        random_state=42,
        max_iter=5000
    ))
])

# 7. Train model

print("\nTraining Support Vector Machine...")

svm_model.fit(X_train, y_train)

print("Training complete!")

# 8. Make predictions

y_pred = svm_model.predict(X_test)

# LinearSVC uses decision scores instead of
# predicted probabilities for ROC-AUC.
y_scores = svm_model.decision_function(X_test)

# 9. Evaluate model

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_scores)

print("\nSUPPORT VECTOR MACHINE RESULTS")
print("--------------------------------")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Save results

results = pd.DataFrame([{
    "Algorithm": "Support Vector Machine",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1,
    "ROC-AUC": roc_auc
}])

results.to_csv(
    RESULTS_PATH / "svm_results.csv",
    index=False
)

print("\nResults saved to results/svm_results.csv")
