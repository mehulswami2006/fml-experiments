import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from sklearn.metrics import accuracy_score

# Dataset is inside the exp9-digit-recognizer subfolder of EXPERIMENT 9
exp_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    os.path.join(exp_dir, "exp9-digit-recognizer", "train.csv"),
    os.path.join(exp_dir, "train.csv"),
]

file_path = next((p for p in possible_paths if os.path.isfile(p)), None)

if file_path is None:
    raise FileNotFoundError(
        "train.csv not found inside exp9-digit-recognizer. "
        "Ensure the folder structure is: EXPERIMENT 9/exp9-digit-recognizer/train.csv"
    )

df = pd.read_csv(file_path)

if "label" not in df.columns:
    raise ValueError(
        "Expected a 'label' column in train.csv. "
        "Ensure you are using the Kaggle Digit Recognizer dataset."
    )

print("Dataset loaded:", file_path)
print("Total rows in CSV:", len(df))
print("Digit class distribution:\n", df["label"].value_counts().sort_index().to_string())

# Use a sample of 700 images per digit (7 000 rows total) for faster execution
sample_size = min(700, df["label"].value_counts().min())
df = df.groupby("label").sample(n=sample_size, random_state=42).reset_index(drop=True)

print("\nRows used after sampling:", len(df))

# Prepare features and labels
X = df.drop(columns=["label"]).to_numpy(dtype=np.float32) / 255.0
y = df["label"].to_numpy()

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Standardise the pixel values
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Reduce dimensionality with PCA to speed up KDE training
n_components = min(40, X_train.shape[0] - 1, X_train.shape[1])
pca = PCA(n_components=n_components, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Original pixel features:", X.shape[1])
print("Features after PCA:", n_components)

# Train one KDE model per digit class
classes = np.unique(y_train)
kde_models = {}

print("\nTraining KDE models...")
for digit in classes:
    class_data = X_train_pca[y_train == digit]
    kde = KernelDensity(kernel="gaussian", bandwidth=3.0)
    kde.fit(class_data)
    kde_models[digit] = kde
    print("  Trained KDE for digit:", digit)

# Classify each test sample by choosing the class with the highest log-likelihood
print("\nClassifying test samples...")
scores = np.column_stack([
    kde_models[digit].score_samples(X_test_pca)
    for digit in classes
])
predictions = classes[np.argmax(scores, axis=1)]

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)
print("\nKDE Digit Recognition Results")
print("------------------------------")
print("Rows used for training:", len(X_train))
print("Rows used for testing:", len(X_test))
print("PCA components:", n_components)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nActual digits (first 20):", y_test[:20].tolist())
print("Predicted digits (first 20):", predictions[:20].tolist())

# Display sample digit images with actual and predicted labels
num_samples = min(10, len(X_test))
plt.figure(figsize=(14, 3))
for i in range(num_samples):
    pixel_values = scaler.inverse_transform(pca.inverse_transform(X_test_pca[i].reshape(1, -1)))
    plt.subplot(1, num_samples, i + 1)
    plt.imshow(pixel_values.reshape(28, 28), cmap="gray")
    plt.title(
        "A:" + str(y_test[i]) + "\nP:" + str(predictions[i]),
        fontsize=8,
        color="green" if y_test[i] == predictions[i] else "red"
    )
    plt.axis("off")

plt.suptitle("KDE Digit Recognition — Actual (A) vs Predicted (P)", fontsize=10)
plt.tight_layout()
plt.show()

# Bar chart of per-digit accuracy
digit_accuracies = []
for digit in sorted(classes):
    mask = y_test == digit
    digit_acc = accuracy_score(y_test[mask], predictions[mask])
    digit_accuracies.append(digit_acc)

plt.figure(figsize=(9, 5))
plt.bar(sorted(classes), digit_accuracies, color="steelblue")
plt.title("KDE: Per-Digit Accuracy")
plt.xlabel("Digit Class")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.xticks(sorted(classes))
plt.grid(axis="y")
plt.tight_layout()
plt.show()
