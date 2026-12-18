# Experiment 5: Multivariate Naive Bayes Classifier
# Email/SMS Spam Detection

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Dataset is in the same EXPERIMENT 5 folder as this script
exp_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    os.path.join(exp_dir, "spam.csv"),
    os.path.join(exp_dir, "SMSSpamCollection"),
]

file_path = None

for path in possible_paths:
    if os.path.isfile(path):
        file_path = path
        break

if file_path is None:
    raise FileNotFoundError(
        "spam.csv not found. "
        "Ensure it is in the same EXPERIMENT 5 folder as exp5.py."
    )

# Step 2: Read the dataset
if os.path.basename(file_path) == "SMSSpamCollection":
    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"]
    )
else:
    df = pd.read_csv(file_path, encoding="latin-1")

# Step 3: Select and rename the required columns
if "v1" in df.columns and "v2" in df.columns:
    df = df.rename(columns={"v1": "label", "v2": "message"})
elif "label" in df.columns and "message" in df.columns:
    pass
elif "Category" in df.columns and "Message" in df.columns:
    df = df.rename(columns={"Category": "label", "Message": "message"})
else:
    raise ValueError(
        "Could not identify the label and message columns. "
        "Check the dataset column names."
    )

df = df[["label", "message"]].dropna()

# Step 4: Convert labels into numerical values
df["label"] = df["label"].astype(str).str.strip().str.lower()

df = df[df["label"].isin(["ham", "spam"])].copy()
df["label"] = df["label"].map({"ham": 0, "spam": 1})

print("Dataset loaded successfully.")
print("\nFirst five records:")
print(df.head())

print("\nClass distribution:")
print(df["label"].value_counts().rename(index={0: "HAM", 1: "SPAM"}))

# Step 5: Separate input and output
X = df["message"].astype(str)
y = df["label"]

# Step 6: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 7: Convert text into numerical features
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Step 8: Train the Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# Step 9: Make predictions on test data
y_pred = model.predict(X_test_vectorized)

# Step 10: Evaluate the model
print("\nModel Evaluation")
print("----------------")

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["HAM", "SPAM"],
        zero_division=0
    )
)

df["label"].value_counts().reindex([0, 1]).plot(
    kind="bar",
    rot=0
)

plt.title("HAM and SPAM Message Distribution")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")
plt.xticks([0, 1], ["HAM", "SPAM"])
plt.tight_layout()
plt.show()


print("\n--- Test Your Own Message ---")

while True:
    user_message = input("Enter a message to check: ")

    if not user_message.strip():
        print("Please enter a valid message.")
        continue

    user_vector = vectorizer.transform([user_message])
    prediction = model.predict(user_vector)[0]

    if prediction == 1:
        print("Result: SPAM")
    else:
        print("Result: HAM ")


