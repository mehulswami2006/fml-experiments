import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Dataset is inside the exp2-house-price subfolder of EXPERIMENT 2
exp_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(exp_dir, "exp2-house-price", "train.csv")

if not os.path.isfile(train_path):
    raise FileNotFoundError(
        "train.csv not found. Expected path: " + train_path +
        "\nEnsure the folder structure is: EXPERIMENT 2/exp2-house-price/train.csv"
    )

# Load Kaggle dataset
df = pd.read_csv(train_path)

# Select input and target columns
X = df[["Super_Area_SqFt"]]
y = df["Price_INR_Lakhs"]

# Remove missing values
data = pd.concat([X, y], axis=1).dropna()
X = data[["Super_Area_SqFt"]]
y = data["Price_INR_Lakhs"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Simple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict house prices
y_pred = model.predict(X_test)

# Display model results
print("Simple Linear Regression - House Price Prediction")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Plot actual data and regression line
plt.scatter(X_test["Super_Area_SqFt"], y_test, label="Actual Prices")
plt.plot(
    X_test["Super_Area_SqFt"],
    y_pred,
    color="red",
    label="Regression Line"
)
plt.xlabel("Super Area (Sq Ft)")
plt.ylabel("Price (INR Lakhs)")
plt.title("House Price Prediction - Simple Linear Regression")
plt.legend()
plt.tight_layout()
plt.show()
