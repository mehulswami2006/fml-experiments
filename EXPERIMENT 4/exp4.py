import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# Dataset is inside the exp4-loan-default subfolder of EXPERIMENT 4
exp_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    os.path.join(exp_dir, "exp4-loan-default", "credit_train.csv"),
    os.path.join(exp_dir, "credit_train.csv"),
]

train_file = next((path for path in possible_paths if os.path.isfile(path)), None)

if train_file is None:
    raise FileNotFoundError(
        "Cannot find credit_train.csv. "
        "Expected: EXPERIMENT 4/exp4-loan-default/credit_train.csv"
    )

df = pd.read_csv(train_file)
df.columns = df.columns.str.strip()

print("Dataset loaded:", train_file)
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Identify the target column used by the Bank Loan Status dataset.
target_candidates = [
    "Loan Status", "Loan_Status", "loan_status",
    "LoanStatus", "Default", "default", "Loan Default",
    "loan_default", "Loan Default Status"
]
target = next((col for col in target_candidates if col in df.columns), None)

if target is None:
    raise ValueError(
        "Could not identify the target column. The columns printed above "
        "will show the available names; update target_candidates accordingly."
    )

# Remove rows without a known target.
df = df.dropna(subset=[target]).copy()

# Remove identifiers if present; these are not useful predictive features.
id_candidates = [
    "Loan ID", "Customer ID", "Loan_ID", "Customer_ID",
    "ID", "id", "loan_id", "customer_id"
]
drop_ids = [col for col in id_candidates if col in df.columns and col != target]
df = df.drop(columns=drop_ids)

# Convert the target to numeric classes.
y_raw = df[target].astype(str).str.strip()
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)

if len(label_encoder.classes_) < 2:
    raise ValueError("The target column must contain at least two classes.")

X = df.drop(columns=[target])

# Remove columns that contain no useful values.
X = X.dropna(axis=1, how="all")

# Identify numerical and categorical columns.
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features),
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# Split the labelled data for training and evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nTarget column:", target)
print("Target classes:", list(label_encoder.classes_))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=list(range(len(label_encoder.classes_))),
    target_names=[str(c) for c in label_encoder.classes_],
    zero_division=0
))

print("Experiment 4 completed successfully.")
