"""
🌱 1. What is cross_val_score?

    It is a Scikit-Learn function that performs cross-validation automatically for you.
    Instead of manually splitting into folds, training, and testing, you just call this function → it trains & evaluates your model on each fold and gives back the scores.

🌱 2. Function Signature
    sklearn.model_selection.cross_val_score(estimator, X, y=None, *, groups=None, scoring=None, cv=None, n_jobs=None)

    Key parameters:
        estimator → the model (e.g., LogisticRegression(), RandomForestClassifier()).
        X, y → features and labels.
        scoring → how to evaluate ('accuracy', 'f1', 'r2', etc.).
        cv → number of folds (default = 5).
        n_jobs → number of CPU cores to use (for faster training).
    Return:
        An array of scores (one for each fold).
"""
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Data
X, y = load_iris(return_X_y=True)

# Model
model = LogisticRegression(max_iter=200)

# 5-fold cross-validation
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print("Scores:", scores)
print("Average Score:", scores.mean())

# Scores: [0.97 0.93 0.97 0.97 1.00]
# Average Score: 0.968

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

X, y = load_diabetes(return_X_y=True)

model = LinearRegression()

scores = cross_val_score(model, X, y, cv=5, scoring='r2')

print("R2 scores:", scores)
print("Average R2:", scores.mean())

"""
5. Why Use cross_val_score?

    ✅ Saves time → no need to manually write training loops.
    ✅ Works with any Scikit-Learn model.
    ✅ Ensures fair model evaluation.
    ✅ Can try different scoring metrics.
"""

"""
K-fold is an example of cross validation 
cross_val_score is a method to perform cross validation

Exactly 💯 You got it! Let me refine and confirm your understanding:

✅ K-Fold

    Concept/Technique of cross-validation.
    Means splitting data into K folds → train on (K-1) folds, test on 1 fold, repeat K times.
    It’s just one type of cross-validation (others: stratified K-Fold, LOO, ShuffleSplit, etc.).

✅ cross_val_score

    A Scikit-Learn function that performs cross-validation for you.
    It can use KFold, StratifiedKFold, ShuffleSplit, etc. behind the scenes (based on what you pass in cv).
    Returns the evaluation scores for each fold → then you can average them.

🔑 The relationship

    KFold = The “how” (technique)
    cross_val_score = The “tool” (implementation in Scikit-Learn)
"""
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=200)

# Explicitly using KFold with 5 splits
kf = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')

print("Scores:", scores)
print("Average:", scores.mean())

"""
So yes, you’re right:

KFold = an example of cross-validation strategy.
cross_val_score = a method to perform cross-validation using that strategy.
"""