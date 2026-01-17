# https://chatgpt.com/c/6896bd8a-daec-8324-b918-dca3cc5d34e5
# for more clarity about internal process go to that link
# to calculate best weight and bias
import numpy as np

# Training data
x = np.array([1, 2, 3, 4, 5])  # Input (hours studied)
y = np.array([0, 0, 0, 1, 1])  # Output (pass/fail)

# Initialize parameters
w = 0.0  # slope
b = 0.0  # intercept
alpha = 0.1  # learning rate
epochs = 1000

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training loop
for epoch in range(epochs):
    z = w * x + b
    y_pred = sigmoid(z)

    # Gradients
    dw = np.mean((y_pred - y) * x)
    db = np.mean(y_pred - y)

    # Update parameters
    w -= alpha * dw
    b -= alpha * db

# Final values after training
print("Final weight (slope):", round(w, 3))
print("Final bias (intercept):", round(b, 3))


from sklearn.linear_model import LogisticRegression
import numpy as np

# Sample training data
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5]
])
y = np.array([0, 0, 1, 1])

# Create and train model
model = LogisticRegression()
model.fit(X, y)

# Parameters
print("Weights (coefficients):", model.coef_)
print("Bias (intercept):", model.intercept_)

# Predict on new data
X_test = np.array([[3, 3], [5, 6]])
pred_probs = model.predict_proba(X_test)  # probabilities
pred_classes = model.predict(X_test)     # class labels

print("Predicted probabilities:\n", pred_probs)
print("Predicted classes:", pred_classes)


"""
parameters
param_grid = [
    {   # For lbfgs (only l2)
        "penalty": ["l2"],
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["lbfgs"]
    },
    {   # For saga (supports l2 and l1)
        "penalty": ["l1", "l2"],
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["saga"]
    }
]

"""