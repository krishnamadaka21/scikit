"""
Step 1: What is Grid Search?

    Grid Search is a hyperparameter tuning method where you define a set (grid) of hyperparameters, and the algorithm tries every possible combination to see which performs best.
    It’s like checking all menu combinations in a restaurant to see which meal you like most.

Step 2: Example Intuition

    Suppose you train a Decision Tree. Two important hyperparameters are:
        max_depth (how deep the tree can go)
        min_samples_split (minimum samples to split a node)

    You define a grid:
        max_depth = [3, 5, 7]
        min_samples_split = [2, 5, 10]

    Grid Search will test:
        (3, 2), (3, 5), (3, 10)
        (5, 2), (5, 5), (5, 10)
        (7, 2), (7, 5), (7, 10)

    ➡️ Total 9 models will be trained and compared.
    The one with best accuracy (or lowest error) is chosen.
"""
# Step 3: Sklearn Code Example
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

# Load dataset
X, y = load_iris(return_X_y=True)

# Define model
model = DecisionTreeClassifier()

# Define parameter grid
param_grid = {
    'max_depth': [2, 3, 4, 5],
    'min_samples_split': [2, 5, 10]
}

# Grid search with cross-validation
grid = GridSearchCV(estimator=model,
                           param_grid=param_grid,
                           cv=5,          # 5-fold cross validation
                           scoring='accuracy')

# Fit grid search
grid.fit(X, y)

print("Best Parameters:", grid.best_params_)
print("Best Accuracy:", grid.best_score_)
best_model = grid.best_estimator_
print(best_model)
"""
Step 4: Output (example)
    Best Parameters: {'max_depth': 3, 'min_samples_split': 2}
    Best Accuracy: 0.966

    That means → among all tested hyperparameters,
    Decision Tree with max_depth=3 and min_samples_split=2 performed best.

Step 5: When to Use Grid Search
    ✅ When parameter space is small
    ✅ When you want to guarantee checking all combinations
    ❌ Not efficient for many parameters or large ranges (Randomized Search works better there)
"""
"""
        Attribute	                    What it gives
    grid.best_params_	        Best hyperparameter values found
    grid.best_score_	        Best CV score (avg accuracy of best model)
    grid.best_estimator_	    The complete model with best params 
    grid.cv_results_	        Full table of all tried params and scores
    grid.n_splits_	            Number of folds in CV
    grid.scorer_	            Which scoring metric was used
    grid.get_params_
"""