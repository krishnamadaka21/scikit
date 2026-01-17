import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error

# Sample dataset
data = {
    "x1": [-2, -1, 0, 1, 2],
    "x2": [2, 1, 0, -1, -2],
    "y":  [7, 3, 1, -1, -3]
}
df = pd.DataFrame(data)

X = df[["x1", "x2"]]
y = df["y"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Ridge regression model with alpha=1.0
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

# Predictions
y_pred = ridge.predict(X_test)

print("Coefficients:", ridge.coef_)
print("Intercept:", ridge.intercept_)
print("Predictions:", y_pred)
print("MSE:", mean_squared_error(y_test, y_pred))

# ---------------------------
# Hyperparameter tuning for best alpha
# ---------------------------
# params = {"alpha": [0.01, 0.1, 1, 10, 100]}
# grid = GridSearchCV(Ridge(), param_grid=params, scoring="neg_mean_squared_error", cv=5)
# grid.fit(X, y)
#
# print("Best alpha:", grid.best_params_["alpha"])

"""
most used params:
param_grid = {
    "alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
}
"""