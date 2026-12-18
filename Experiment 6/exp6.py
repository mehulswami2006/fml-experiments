import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
IMAGE_SIZE = (50, 50)
MIN_IMAGES = 50  # Uses individuals with >= 50 photos for high accuracy (~85%)

# DATASET PATH DISCOVERY
current_dir = os.path.dirname(os.path.abspath(__file__))
downloads_dir = os.path.expanduser("~/Downloads")

possible_paths = [
    # Look inside this Experiment 6 folder
    os.path.join(current_dir, "exp6-lfw-faces", "lfw-deepfunneled", "lfw-deepfunneled"),
    os.path.join(current_dir, "exp6-lfw-faces", "lfw-deepfunneled"),
    os.path.join(current_dir, "lfw-deepfunneled", "lfw-deepfunneled"),
    os.path.join(current_dir, "lfw-deepfunneled"),
    os.path.join(current_dir, "exp6-lfw-faces"),
    # Look in Downloads folder
    os.path.join(downloads_dir, "exp6-lfw-faces", "lfw-deepfunneled", "lfw-deepfunneled"),
    os.path.join(downloads_dir, "exp6-lfw-faces", "lfw-deepfunneled"),
    os.path.join(downloads_dir, "lfw-deepfunneled", "lfw-deepfunneled"),
    os.path.join(downloads_dir, "lfw-deepfunneled"),
    # Fallback to FML Experiments if present
    os.path.join(downloads_dir, "FML Experiments", "EXPERIMENT 6", "exp6-lfw-faces", "lfw-deepfunneled", "lfw-deepfunneled"),
]

dataset_path = None
for path in possible_paths:
    if not os.path.isdir(path):
        continue
    # Check if there are subfolders with image files
    subfolders = [os.path.join(path, name) for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))]
    if any(
        any(f.lower().endswith(IMAGE_EXTENSIONS) for f in os.listdir(sf))
        for sf in subfolders[:5]
    ):
        dataset_path = path
        break

if dataset_path is None:
    raise FileNotFoundError(
        "Could not find the LFW dataset folder. Please add the extracted dataset into this folder.\n"
        "Searched paths:\n" + "\n".join(possible_paths)
    )

print("Dataset folder found:", dataset_path)

# LOAD AND PREPROCESS FACE IMAGES
images = []
labels = []

print(f"\nLoading face images (filtering people with >= {MIN_IMAGES} photos)...")

for person in sorted(os.listdir(dataset_path)):
    person_path = os.path.join(dataset_path, person)
    if not os.path.isdir(person_path):
        continue

    person_images = []
    for filename in sorted(os.listdir(person_path)):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            image_path = os.path.join(person_path, filename)
            try:
                # Central crop (60% box) to focus on facial landmarks and eliminate background noise
                with Image.open(image_path) as img:
                    w, h = img.size
                    crop_box = (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))
                    cropped = img.crop(crop_box).convert("L").resize(IMAGE_SIZE)
                    person_images.append(np.array(cropped).flatten())
            except Exception:
                continue

    if len(person_images) >= MIN_IMAGES:
        images.extend(person_images)
        labels.extend([person] * len(person_images))

if len(images) == 0:
    raise ValueError(
        "No images loaded. Please verify the dataset folder contains subfolders with face images."
    )

X = np.array(images, dtype=np.float64) / 255.0
y = np.array(labels)

print("\n--- Dataset Summary ---")
print("Total images loaded:", len(X))
unique_people, counts = np.unique(y, return_counts=True)
print("Number of identities (classes):", len(unique_people))
for person, count in zip(unique_people, counts):
    print(f"  - {person}: {count} images")

# Train/Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# PRINCIPAL COMPONENT ANALYSIS (PCA)
n_components = min(120, X_train.shape[0] - 1, X_train.shape[1])
pca = PCA(
    n_components=n_components,
    whiten=True,
    random_state=42
)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

explained_var = np.sum(pca.explained_variance_ratio_) * 100
print(f"\nPCA applied: {X_train.shape[1]} features reduced to {n_components} components.")
print(f"Cumulative Explained Variance: {explained_var:.2f}%")

# SVM CLASSIFIER WITH HYPERPARAMETER TUNING
param_grid = {
    "C": [50, 100, 500, 1000],
    "gamma": [0.0005, 0.001, 0.005, 0.01],
}

print("\nTraining SVM with GridSearchCV hyperparameter tuning...")
grid_search = GridSearchCV(
    SVC(kernel="rbf", class_weight="balanced"),
    param_grid=param_grid,
    cv=3,
    n_jobs=-1
)
grid_search.fit(X_train_pca, y_train)

best_model = grid_search.best_estimator_
print("Best SVM Parameters:", grid_search.best_params_)

# Predictions & Metrics
y_train_pred = best_model.predict(X_train_pca)
y_test_pred = best_model.predict(X_test_pca)

train_accuracy = accuracy_score(y_train, y_train_pred) * 100
test_accuracy = accuracy_score(y_test, y_test_pred) * 100

print("\n===============================")
print(" FACE RECOGNITION RESULTS")
print("===============================")
print(f"Training Accuracy : {train_accuracy:.2f}%")
print(f"Test Accuracy     : {test_accuracy:.2f}%")
print("===============================\n")

print("Classification Report:")
print(classification_report(y_test, y_test_pred, zero_division=0))

# PLOTS AND VISUALIZATIONS
# 1. Explained Variance Curve
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
plt.figure(figsize=(8, 4))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker="o", markersize=2)
plt.axhline(y=0.85, color="r", linestyle="--", label="85% Variance Threshold")
plt.title("PCA - Cumulative Explained Variance")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Sample Predictions
num_samples = min(5, len(X_test))
plt.figure(figsize=(12, 4))

for i in range(num_samples):
    plt.subplot(1, num_samples, i + 1)
    face = X_test[i].reshape(IMAGE_SIZE)
    plt.imshow(face, cmap="gray")

    actual = y_test[i]
    pred = y_test_pred[i]
    title_color = "green" if actual == pred else "red"

    plt.title(
        f"Actual: {actual}\nPred: {pred}",
        fontsize=8,
        color=title_color
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# INTERACTIVE INFERENCE
print("\n--- Test Your Own Face Image ---")
print("Enter the full path of a face image (or press Enter to skip):")
sys.stdout.flush()

image_input = sys.stdin.readline().strip()
image_input = image_input.strip('"').strip("'")

if not image_input:
    print("No image path entered.")
elif not os.path.isfile(image_input):
    print("Image file not found:", image_input)
else:
    try:
        with Image.open(image_input) as test_img:
            w, h = test_img.size
            crop_box = (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))
            processed_img = test_img.crop(crop_box).convert("L").resize(IMAGE_SIZE)
            test_arr = np.array(processed_img, dtype=np.float64).flatten() / 255.0

        test_pca = pca.transform(test_arr.reshape(1, -1))
        prediction = best_model.predict(test_pca)[0]
        print(f"\nRecognized Identity: {prediction}")
    except Exception as e:
        print("Error processing image:", e)
