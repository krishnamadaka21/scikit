from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

# Load dataset
iris = load_iris()
X = iris.data        # features
y = iris.target         # labels (0, 1, 2)

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)
print(predictions)
print(iris.target_names[predictions])
# Accuracy
accuracy = model.score(X_test, y_test)
print("Test Accuracy:", accuracy)

# Predict single flower
sample = [[5.1, 3.5, 1.4, 0.2]]
pred_label = model.predict(sample)
print("Predicted class:", iris.target_names[pred_label[0]])
accuracy = model.score(sample, pred_label)
print("Test Accuracy:", accuracy)

