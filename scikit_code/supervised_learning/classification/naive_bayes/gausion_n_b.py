"""
explanation is in book
"""
"""
Gaussian Naive Bayes
    Used when features are continuous and normally distributed (e.g., heights, weights).
"""
# Example: Predict if a person is Male or Female based on height and weight.

from sklearn.naive_bayes import GaussianNB

# Sample dataset
X = [[180, 80], [160, 60], [170, 70], [155, 50], [165, 65]]  # [height, weight]
y = ['Male', 'Female', 'Male', 'Female', 'Female']

# Model
model = GaussianNB()
model.fit(X, y)

# Predict
print(model.predict([[175, 75]]))  # Output: ['Male']
