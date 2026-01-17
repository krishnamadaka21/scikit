"""
Step 1: What is Randomized Search?

    Definition:
        Randomized Search is a hyperparameter tuning method where you randomly sample a fixed number of hyperparameter combinations from a given range instead of trying every combination (like Grid Search).
    Why use it?
        When parameter space is large
        When trying all combinations is computationally expensive
        Usually finds a good enough solution faster

Step 2: Intuition Example

    Imagine you have a Decision Tree with these hyperparameters:
        max_depth: [2, 3, 4, 5, 6, 7, 8, 9, 10]
        min_samples_split: [2, 5, 10, 15, 20]
    Grid Search would test all 9 × 5 = 45 combinations.
    Randomized Search can pick, say, 10 random combinations like:
        (max_depth=7, min_samples_split=2)
        (max_depth=4, min_samples_split=10)
        (max_depth=9, min_samples_split=20) …
    This saves computation but still often gives near-optimal results.
"""
# Step 3: Sklearn Example
from sklearn.datasets import load_iris
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
import numpy as np

# Load dataset
X, y = load_iris(return_X_y=True)

# Define model
model = DecisionTreeClassifier()

# Parameter distributions
param_dist = {
    'max_depth': np.arange(2, 11),          # 2 to 10
    'min_samples_split': [2, 5, 10, 15, 20]
}

# Randomized search
random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=10,           # number of random combinations
    cv=5,                # 5-fold cross-validation
    scoring='accuracy',
    random_state=42
)

# Fit
random_search.fit(X, y)

print("Best Parameters:", random_search.best_params_)
print("Best Accuracy:", random_search.best_score_)
"""
Step 4: Output Example
    Best Parameters: {'max_depth': 4, 'min_samples_split': 5}
    Best Accuracy: 0.966
    The best parameters are chosen among the randomly sampled combinations.
    Accuracy is the mean across 5 folds.

Step 5: When to Use Randomized Search

    ✅ Large parameter space
    ✅ Continuous hyperparameter ranges  
    ✅ Faster than Grid Search
    ❌ Might miss the absolute best combination
    ❌ Less exhaustive than Grid Search

Step 6: Internal Working (Conceptual)
    Generate random combinations of hyperparameters (n_iter times)
    For each combination:
        Split data into cv folds
        Train on (cv-1) folds, validate on 1 fold
        Compute mean score
    Keep track of best mean score and best params

⚡ Analogy:
    Grid Search = Check every house in the city → guaranteed best
    Randomized Search = Check random 10 houses → faster, likely near-best
"""