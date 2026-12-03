# HOUSE PRICE PREDICTION USING MACHINE LEARNING

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# 2. Load Dataset
housing = fetch_california_housing(as_frame=True)

df = housing.frame

print("First Five Rows:")
print(df.head())

# 3. Understand Dataset
print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 4. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Separate Features and Target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 6. Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Create Machine Learning Model
model = LinearRegression()

# 8. Train Model
model.fit(X_train, y_train)

# 9. Make Predictions
predictions = model.predict(X_test)

# 10. Evaluate Model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

# 11. Compare Actual and Predicted Prices
results = pd.DataFrame({
    "Actual Price": y_test.values[:10],
    "Predicted Price": predictions[:10]
})

print("\nActual vs Predicted Prices:")
print(results)

# 12. Visualize Actual vs Predicted Prices
plt.figure(figsize=(8, 5))

plt.scatter(y_test, predictions, alpha=0.5)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()

# 13. Feature Importance using Model Coefficients
importance = pd.Series(
    model.coef_,
    index=X.columns
).sort_values()

importance.plot(kind="barh", figsize=(9, 5))

plt.title("Feature Coefficients")
plt.xlabel("Coefficient Value")
plt.show()

# 14. Predict a New House Price
new_house = pd.DataFrame([{
    "MedInc": 5.0,
    "HouseAge": 20.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 1000.0,
    "AveOccup": 3.0,
    "Latitude": 34.0,
    "Longitude": -118.0
}])

predicted_price = model.predict(new_house)

print("\nPredicted House Value:")
print("$", round(predicted_price[0] * 100000, 2))
