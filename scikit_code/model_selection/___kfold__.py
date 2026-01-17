################################--- k-fold ---##########################
"""
Split dataset into K parts (folds):
    Suppose you choose  K=5.
    The dataset is divided into 5 equal (or almost equal) parts.

Training and validation rotation:

    In each iteration, one fold is kept aside as the validation set (to test).
    The remaining K−1 folds are combined and used as the training set.
    This process repeats K times, each time with a different fold as validation.

Calculate performance metrics:

    For each fold, you compute accuracy, error, MSE, or any metric depending on your task.
    Finally, you take the average across all K folds → this is the cross-validation score.

✅ Why use K-Fold?

    It gives a better estimate of model performance than a single train-test split.
    Reduces the risk of luck-based results (e.g., if the split was too easy or too hard).

Example:
    If you have 100 samples and use 5-Fold CV:
        Each fold has 20 samples.
        Iteration 1: Train on 80, test on 20.
        Iteration 2: Train on a different 80, test on the next 20.
        … continue until all folds have been the test set once.
        Average the 5 results.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LogisticRegression

# Load dataset
X, y = load_iris(return_X_y=True)

# Define model
model = LogisticRegression(max_iter=200)

# Define KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# cross_val_score will train & validate using kfold automatically
scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')

print("Scores for each fold:", scores)
print("Average accuracy:", scores.mean())

# Scores for each fold: [0.97 0.93 0.97 1.00 0.93]
# Average accuracy: 0.96

"""
What happens here:

    KFold(n_splits=5) → dataset is split into 5 folds.
    Model is trained 5 times (each time on 4 folds, tested on 1).
    cross_val_score handles the training/validation loop automatically.
    We get accuracy for each fold and the average.
"""

################################--- stratified-fold ---##########################
"""
What is StratifiedKFold?

    It is a variation of KFold cross-validation.
    In KFold, the dataset is split into  K folds randomly (equal size if possible).
    But sometimes, especially in classification problems, the class distribution (e.g., how many samples of each label) can get uneven across folds.
    StratifiedKFold solves this: it ensures that each fold has (approximately) the same percentage of samples of each class as the full dataset.
    Note:
        use only for classification data

🔎 Example:

    Suppose you have a dataset with 100 samples:
        80 of class A
        20 of class B
    1.If you use normal KFold (5 folds), one fold may end up with mostly class A, very few B.
        This makes evaluation unfair.
    2.k=5,k-1 fold will be for training 1 fold for testing. if k-1 folds belongs to class A, 1 fold belongs to class B 
        then predictions wil be wrong
        
    But with StratifiedKFold (5 folds), each fold will contain ~16 class A and ~4 class B → preserving the balance.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression

# Load dataset
X, y = load_iris(return_X_y=True)

# Define model
model = LogisticRegression(max_iter=200)

# StratifiedKFold ensures class distribution is preserved in each fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# cross_val_score with StratifiedKFold
scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')

print("Scores for each fold:", scores)
print("Average accuracy:", scores.mean())

# Scores for each fold: [0.97 0.93 0.97 1.00 0.93]
# Average accuracy: 0.96
# (Same numbers as before since Iris dataset is already well-balanced.)

"""
👉 In summary:
    Use KFold when balance isn’t a concern (like regression tasks).
    Use StratifiedKFold for classification tasks to keep class proportions consistent.
"""