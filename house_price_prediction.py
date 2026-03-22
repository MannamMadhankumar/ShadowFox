# -------------------------------
# Boston House Price Prediction
# Advanced Version (Error-Free)
# -------------------------------

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# Load dataset
# -------------------------------
boston = fetch_openml(name="boston", version=1, as_frame=True)
data = boston.frame

# -------------------------------
# Features & Target
# -------------------------------
X = data.drop("MEDV", axis=1)
y = data["MEDV"]

# -------------------------------
# 🔥 IMPORTANT FIX (Datatype issue)
# -------------------------------
# Convert all columns to numeric
X = X.apply(pd.to_numeric, errors='coerce')

# Fill missing values with mean
X = X.fillna(X.mean())

# Convert target also to numeric (safe)
y = pd.to_numeric(y, errors='coerce')

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Model 1: Linear Regression
# -------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# -------------------------------
# Model 2: Random Forest
# -------------------------------
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------
print("----- Linear Regression -----")
print("MSE:", mean_squared_error(y_test, lr_pred))
print("R2 Score:", r2_score(y_test, lr_pred))

print("\n----- Random Forest -----")
print("MSE:", mean_squared_error(y_test, rf_pred))
print("R2 Score:", r2_score(y_test, rf_pred))

# -------------------------------
# Visualization
# -------------------------------
plt.figure()
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted (Random Forest)")
plt.show()

# -------------------------------
# Sample Prediction
# -------------------------------
sample = X_test.iloc[0].values.reshape(1, -1)
predicted_price = rf.predict(sample)

print("\nSample Predicted Price:", predicted_price[0])