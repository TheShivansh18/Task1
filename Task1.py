# ============================================
# House Price Predictor - Linear Regression
# California Housing Dataset
# ============================================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ============================================
# Step 2: Load Dataset
# ============================================

california = fetch_california_housing()

# Create DataFrame
df = pd.DataFrame(california.data, columns=california.feature_names)

# Add target column
df["HousePrice"] = california.target

# Display first 5 rows
print(df.head())

# ============================================
# Step 3: Basic Information
# ============================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ============================================
# Step 4: Exploratory Data Analysis (EDA)
# ============================================

# Histogram
df.hist(figsize=(12, 10))
plt.tight_layout()
plt.show()

# Correlation Matrix
correlation = df.corr()

plt.figure(figsize=(10, 8))
plt.imshow(correlation, cmap='coolwarm')
plt.colorbar()

plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Correlation Matrix")
plt.show()

# ============================================
# Step 5: Feature Selection
# ============================================

X = df.drop("HousePrice", axis=1)
y = df["HousePrice"]

# ============================================
# Step 6: Train-Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ============================================
# Step 7: Train Linear Regression Model
# ============================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ============================================
# Step 8: Predictions
# ============================================

y_pred = model.predict(X_test)

# ============================================
# Step 9: Model Evaluation
# ============================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n===== Model Evaluation =====")

print(f"Mean Absolute Error (MAE): {mae:.4f}")

print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

print(f"R² Score: {r2:.4f}")

# ============================================
# Step 10: Actual vs Predicted Plot
# ============================================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Prices")

plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.show()

# ============================================
# Step 11: Model Coefficients
# ============================================

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Coefficients:")
print(coefficients)

# ============================================
# Step 12: Save the Model
# ============================================

joblib.dump(model, "house_price_model.pkl")

print("\nModel Saved Successfully as house_price_model.pkl")

# ============================================
# Step 13: Test with New Data
# ============================================

sample_data = X.iloc[0:1]

prediction = model.predict(sample_data)

print("\nPredicted House Price:")
print(prediction)