"""
🌱 1. What is Cross-Validation?

        Cross-validation is a model evaluation technique.
        Instead of training and testing on the same data, we split the dataset into multiple parts to test how well the model generalizes.

        It helps us answer:
            👉 “If I train my model on some data, how well will it perform on unseen data?”

🌱 2. Why not just Train/Test Split?

        In simple train/test split, you divide (say 80/20).
        But if the dataset is small, the split may give a biased evaluation (depends too much on which data ended up in test).
        Cross-validation reduces this bias by testing on all parts of the dataset.

🌱 3. K-Fold Cross-Validation

        Most common method.
        Steps:
            Split data into K equal folds.
                (e.g., K = 5 → 5 folds).
            For each fold:
                Use 1 fold as test,
                Use remaining K-1 folds as train.
            Repeat K times.
            Take the average performance across folds.

        📌 Example (K=5):
                Fold 1 → test, folds 2–5 → train
                Fold 2 → test, folds 1,3,4,5 → train
                … repeat till fold 5
        At the end → get 5 accuracy values → average them.

🌱 4. Other Cross-Validation Types

        Stratified K-Fold → Keeps class distribution same in each fold (useful in classification).
        Leave-One-Out (LOO) → Each data point is its own test set (very slow).
        ShuffleSplit → Random splits multiple times.
"""
# 🌱 5. Python Example (Scikit-Learn)
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LogisticRegression

# Load dataset
X, y = load_iris(return_X_y=True)

# Define model
model = LogisticRegression(max_iter=200)

# Perform 5-fold cross-validation
scores = cross_val_score(model, X, y, cv=5)

print("Scores for each fold:", scores)
print("Average score:", np.mean(scores))

# Example Output:
# Scores for each fold: [0.97 0.93 0.97 0.97 1.00]
# Average score: 0.968
"""
🌱 6. Why Cross-Validation is Important

        Reduces risk of overfitting evaluation to a single train/test split.
        Uses data efficiently (all points are tested once).
        Helps in model selection and hyperparameter tuning (via GridSearchCV).
"""

###################--- difference between cross validation and train_test_split ---#######################################
"""
train_test_split is based on random selection of test cases only once
but cross validation goes through each and every one as test case


train_test_split

    Splits data once into train and test sets.
    The split is usually random (but you can fix a random_state).
    Only some samples get tested, the rest are only used for training.
    Example: 80% train, 20% test.
    👉 So the evaluation depends heavily on that single random split.

Cross-Validation

    Doesn’t just rely on one random split.
    Instead, it systematically rotates which samples are in the test set.
    In K-Fold Cross-Validation, every sample gets to be in the test set exactly once (and in the training set K-1 times).
    This way → all data points are tested, no one is left out.

✅ Refined Summary

    train_test_split → single, random, fixed split.
    cross-validation → multiple splits, ensuring each data point is tested at least once → more reliable evaluation.

📌 Analogy:

    train_test_split → like testing a student with only one exam paper.
    cross-validation → like testing with K different papers so every question is covered.
"""