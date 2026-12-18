import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Dataset is inside the exp3-crop-yield subfolder of EXPERIMENT 3
exp_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(exp_dir, "exp3-crop-yield", "crop_yield_train.csv")

if not os.path.isfile(train_path):
    raise FileNotFoundError(
        "crop_yield_train.csv not found. Expected path: " + train_path +
        "\nEnsure the folder structure is: EXPERIMENT 3/exp3-crop-yield/crop_yield_train.csv"
    )

# Load Kaggle dataset
df = pd.read_csv(train_path)

# Target column
target = "yield_tpha"

if target not in df.columns:
    raise ValueError(
        "Expected target column 'yield_tpha'. "
        "Check the dataset column names."
    )

# Select numeric features
numeric = df.select_dtypes(include="number").copy()

# Remove ID columns if present
drop_cols = [
    c for c in numeric.columns
    if c.lower() in ("id", "index", "row_id", "field_id")
]
numeric = numeric.drop(columns=drop_cols, errors="ignore")

# Remove rows with missing target values
numeric = numeric.dropna(subset=[target])

# Separate input features and target
X = numeric.drop(columns=[target])
X = X.fillna(X.median())
y = numeric[target]

if X.shape[1] < 2:
    raise ValueError("At least two numeric predictor columns are required.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Multiple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict crop yield
predictions = model.predict(X_test)

# Display results
print("Multiple Linear Regression - Crop Yield Prediction")
print("Features used:", list(X.columns))
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Actual yield:", y_test.head(10).to_list())
print("Predicted yield:", predictions[:10].round(3))
print("Mean Squared Error:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Plot actual vs predicted crop yield
plt.scatter(y_test, predictions)
plt.xlabel("Actual Crop Yield")
plt.ylabel("Predicted Crop Yield")
plt.title("Multiple Linear Regression - Crop Yield Prediction")

# Reference line for perfect predictions
minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())
plt.plot([minimum, maximum], [minimum, maximum], "r--", label="Perfect Prediction")
plt.legend()
plt.tight_layout()
plt.show()
