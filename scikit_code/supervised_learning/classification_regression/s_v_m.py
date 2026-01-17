from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Manually created feature data (X) and labels (y)
X = [
    [2, 3],  # class 0
    [1, 1],
    [2, 1],
    [6, 5],  # class 1
    [7, 8],
    [8, 6]
]

y = [0, 0, 0, 1, 1, 1]  # Labels

# Create and train SVM model
model = SVC(kernel='linear')  # Linear kernel SVM
model.fit(X, y)

# Predict on the same data
predictions = model.predict(X)

# Evaluate
print("Predictions:", predictions)
print("Accuracy:", accuracy_score(y, predictions))
"""
best params
    We usually tune:
        C (regularization)
        kernel (linear / rbf)
        gamma (only for rbf)
        degree (only for poly kernel)

✅ Recommended param_grid
param_grid = [
    {
        "kernel": ["linear"],
        "C": [0.1, 1, 10, 100]   # gamma not needed for linear
    },
    {
        "kernel": ["rbf"],
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.001]
    },
    {
        "kernel": ["poly"],
        "C": [0.1, 1, 10],
        "degree": [2, 3, 4],
        "gamma": ["scale", "auto"]
    }
]
"""