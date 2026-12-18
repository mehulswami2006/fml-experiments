import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# Dataset is inside the exp8-disease-prediction subfolder of EXPERIMENT 8
exp_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    os.path.join(exp_dir, "exp8-disease-prediction", "Training.csv"),
    os.path.join(exp_dir, "exp8-disease-prediction", "dataset.csv"),
    os.path.join(exp_dir, "Training.csv"),
    os.path.join(exp_dir, "dataset.csv"),
]

file_path = next((p for p in possible_paths if os.path.isfile(p)), None)

if file_path is None:
    raise FileNotFoundError(
        "Training.csv not found inside exp8-disease-prediction. "
        "Ensure the folder structure is: EXPERIMENT 8/exp8-disease-prediction/Training.csv"
    )

df = pd.read_csv(file_path)
df.columns = [c.strip() for c in df.columns]

print("Dataset loaded:", file_path)
print("Dataset shape:", df.shape)

# Automatically detect the target (disease) column
target_candidates = ["Disease", "disease", "prognosis", "Prognosis", "target", "Target"]
target = next((c for c in target_candidates if c in df.columns), None)

if target is None:
    raise ValueError(
        "Could not identify the target column. Detected columns: " +
        str(df.columns.tolist()) +
        "\nAdd the correct target column name to target_candidates in the code."
    )

print("Target column detected:", target)
print("Number of disease classes:", df[target].nunique())

# Prepare features and labels
X = df.drop(columns=[target]).copy()
X = X.dropna(axis=1, how="all")
X = X.loc[:, ~X.columns.str.startswith("Unnamed")]
y = df[target].astype(str).str.strip()

# Convert any text/categorical columns to numeric dummies
X = pd.get_dummies(X, dummy_na=True)
X = X.replace([float("inf"), float("-inf")], float("nan"))

print("Total records:", len(df))
print("Features after encoding:", X.shape[1])

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Build k-NN pipeline with imputer and scaler
model = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
print("\nk-NN Disease Prediction Results")
print("--------------------------------")
print("Number of training records:", len(X_train))
print("Number of testing records:", len(X_test))
print("k (neighbours):", 5)
print("\nAccuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nActual diseases (first 10):", y_test.iloc[:10].tolist())
print("Predicted diseases (first 10):", predictions[:10].tolist())

# Plot accuracy bar chart across k values
k_values = list(range(1, 16))
accuracies = []

for k in k_values:
    km = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )
    km.fit(X_train, y_train)
    acc = accuracy_score(y_test, km.predict(X_test))
    accuracies.append(acc)

plt.figure(figsize=(9, 5))
plt.plot(k_values, accuracies, marker="o", color="steelblue")
plt.title("k-NN: Accuracy vs Number of Neighbours")
plt.xlabel("k (Number of Neighbours)")
plt.ylabel("Accuracy")
plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.show()
