import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("="*70)
print("Feature Engineering, Model Optimization & Performance Comparison")
print("="*70)



housing = fetch_california_housing(as_frame=True)

df = housing.frame

print("\nDataset Loaded Successfully!\n")

print(df.head())


print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())


plt.figure(figsize=(10,8))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("correlation_heatmap.png")

plt.show()


X = df.drop("MedHouseVal", axis=1)

y = df["MedHouseVal"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed")


models = {

    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Decision Tree": DecisionTreeRegressor(random_state=42)

}

results = []

best_model = None

best_r2 = -100


for name, model in models.items():

    if name == "Decision Tree":

        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

    else:

        model.fit(X_train_scaled, y_train)

        prediction = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, prediction)

    rmse = np.sqrt(mean_squared_error(y_test, prediction))

    r2 = r2_score(y_test, prediction)

    results.append([name, mae, rmse, r2])

    print("\n", "="*40)

    print(name)

    print("="*40)

    print("MAE :", mae)

    print("RMSE :", rmse)

    print("R2 Score :", r2)

    if r2 > best_r2:

        best_r2 = r2

        best_model = model

        best_prediction = prediction


comparison = pd.DataFrame(

    results,

    columns=["Model", "MAE", "RMSE", "R2 Score"]

)

print("\nModel Comparison")

print(comparison)


comparison.to_csv("model_comparison.csv", index=False)


plt.figure(figsize=(8,5))

plt.bar(comparison["Model"], comparison["R2 Score"])

plt.title("Model Performance Comparison")

plt.ylabel("R2 Score")

plt.tight_layout()

plt.savefig("model_comparison.png")

plt.show()


plt.figure(figsize=(7,6))

plt.scatter(y_test, best_prediction)

plt.xlabel("Actual Values")

plt.ylabel("Predicted Values")

plt.title("Actual vs Predicted (Best Model)")

plt.tight_layout()

plt.savefig("actual_vs_predicted.png")

plt.show()


joblib.dump(best_model, "best_model.pkl")

print("\nBest Model Saved Successfully")

print("\nProject Completed Successfully")