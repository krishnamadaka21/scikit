"""
1. Classification Models

    For classifiers (like LogisticRegression, RandomForestClassifier, SVC, etc.):
        score = model.score(X_test, y_test)
        ➡️ It returns the accuracy = fraction of correctly predicted samples.
            Accuracy = Number of correct predictions / Total samples


2. Regression Models

        For regressors (like LinearRegression, RandomForestRegressor, etc.):
            score = model.score(X_test, y_test)
            ➡️ It returns the R² (coefficient of determination), which measures how well the regression predictions approximate the real data:
                R² = 1 - (Sum of squared errors / Total sum of squares)

            Interpretation of R²:
                    R² = 1 → perfect prediction
                    R² = 0 → predictions are as good as always predicting the mean
                    R² < 0 → worse than predicting the mean

            Sum of Squared Errors (SSE):
                    SSE = Σ (y_i - y_pred_i)²
            Total Sum of Squares (TSS):
                    TSS = Σ (y_i - y_mean)²
            Where:
                y_i = actual value
                y_pred_i = predicted value
                y_mean = mean of all actual values
"""

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split

# Classification
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = LogisticRegression(max_iter=200).fit(X_train, y_train)
print("Classification score (accuracy):", clf.score(X_test, y_test))

# Regression
X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
reg = LinearRegression().fit(X_train, y_train)
print("Regression score (R²):", reg.score(X_test, y_test))
