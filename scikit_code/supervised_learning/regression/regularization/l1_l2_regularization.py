import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error

# Small dataset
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

# Elastic Net model
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5)  # 50% Lasso + 50% Ridge
elastic.fit(X_train, y_train)

# Predictions
y_pred = elastic.predict(X_test)

print("Coefficients:", elastic.coef_)
print("Intercept:", elastic.intercept_)
print("Predictions:", y_pred)
print("MSE:", mean_squared_error(y_test, y_pred))

# ---------------------------
# Hyperparameter tuning
# ---------------------------
params = {
    "alpha": [0.01, 0.1, 1, 10],
    "l1_ratio": [0.2, 0.5, 0.8, 1.0]  # mix of Ridge & Lasso
}
grid = GridSearchCV(ElasticNet(), param_grid=params, scoring="neg_mean_squared_error", cv=5)
grid.fit(X, y)

print("Best params:", grid.best_params_)

"""
most used params:
param_grid = {
    "alpha": [0.001, 0.01, 0.1, 1, 10],
    "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]
}

"""