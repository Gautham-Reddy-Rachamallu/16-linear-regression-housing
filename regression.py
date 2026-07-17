"""Simple linear regression demo predicting house price from size (sq ft)."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Synthetic housing data: size (sqft) -> price ($)
rng = np.random.default_rng(42)
size = rng.uniform(500, 3500, 200)
price = 50_000 + size * 150 + rng.normal(0, 20_000, 200)

X = size.reshape(-1, 1)
y = price

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Coefficient (price per sqft): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
print(f"R^2 score: {r2_score(y_test, y_pred):.3f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

plt.scatter(X_test, y_test, label="Actual", alpha=0.6)
plt.plot(sorted(X_test.flatten()), model.predict(np.sort(X_test, axis=0)), color="red", label="Predicted")
plt.xlabel("Size (sqft)")
plt.ylabel("Price ($)")
plt.title("Linear Regression: House Price vs Size")
plt.legend()
plt.tight_layout()
plt.savefig("regression_plot.png")
print("Plot saved to regression_plot.png")
