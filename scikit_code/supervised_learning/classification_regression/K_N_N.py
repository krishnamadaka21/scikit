from networkx.classes import neighbors
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
# 1:
#######################################----- knn classification using normal data and iris dataset -----##########################################

###--- knn using normal data
# # Features: [weight, color]
# X = [[150, 0], [160, 1], [120, 2]]
# y = ['apple', 'orange', 'banana']
# model=KNeighborsClassifier(n_neighbors=1)
# model.fit(X,y)
# new_fruit = [[155, 1]]
# pred = model.predict(new_fruit)
# print(pred)
# distance,indices=model.kneighbors(new_fruit)
# print(distance)
# print(indices)

#
# X = [[150, 1], [155, 1], [160, 1], [165, 1]]
# y = ['apple', 'orange', 'orange', 'apple']
# model=KNeighborsClassifier(n_neighbors=4)
# model.fit(X,y)
# new_fruit = [[145, 1]]
# pred = model.predict(new_fruit)
# print(pred)
# print("Predicted Fruit:", pred[0])
# distance,indices=model.kneighbors(new_fruit)
# print(distance)
# print(indices)

##--follows alphabetical order
# X = [[150, 1], [150, 1], [150, 1], [150, 1]]
# y = ['banana', 'grapes', 'orange', 'mango']
# model=KNeighborsClassifier(n_neighbors=4)
# model.fit(X,y)
# new_fruit = [[145, 1]]
# pred = model.predict(new_fruit)
# print(pred)
# distance,indices=model.kneighbors(new_fruit)
# print(distance)
# print(indices)


"""
Example: Iris features
    Each flower (row) has:
            sepal length (cm)
            sepal width (cm)
            petal length (cm)
            petal width (cm)
    So each row is a point in 4D space.

A sample row from Iris dataset:
        Sepal Length	Sepal Width 	Petal Length	Petal Width
            5.1         	3.5	            1.4	            0.2

        We can think of this as a point in 4D:
                    (5.1, 3.5, 1.4, 0.2)

How to find "distance" between rows?
    We use Euclidean distance:
        For two points:
            A = (a₁, a₂, a₃, a₄)
            B = (b₁, b₂, b₃, b₄)

Distance =
√[(a₁ - b₁)² + (a₂ - b₂)² + (a₃ - b₃)² + (a₄ - b₄)²]

"""
####----using iris data
# Load dataset
# iris = load_iris()
# X = iris.data        # features
# y = iris.target         # labels (0, 1, 2)
#
# # Split data into training and test sets
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
# # Create KNN model
# model = KNeighborsClassifier(n_neighbors=3)
# model.fit(X_train, y_train)
#
# # Predict test data
# predictions = model.predict(X_test)
# print(predictions)
# print(iris.target_names[predictions])
# # Accuracy
# accuracy = model.score(X_test, y_test)
# print("Test Accuracy:", accuracy)
#
# # Predict single flower
# sample = [[5.1, 3.5, 1.4, 0.2]]
# pred_label = model.predict(sample)
# print("Predicted class:", iris.target_names[pred_label[0]])
# accuracy = model.score(sample, pred_label)
# print("Test Accuracy:", accuracy)

# 2:
#######################################----- knn regression using normal data and iris dataset -----##########################################
"""
lets assume that 5 different boxes has lengths 1.2,1.7,0.9,1.5,2.1 and has widths 0.5,0.9,0.2,0.7,1.4 respectively
lets find width of a 1.6 cm length box using knn regression
"""
###---normal data
# X=[[1.2],[1.7],[0.9],[1.5],[2.1]]
# y=[[0.5],[0.9],[0.2],[0.7],[1.4]]
# model=KNeighborsRegressor(n_neighbors=3)
# model.fit(X,y)
# l=[[1.6]]
# pred_wid=model.predict(l)
# print(pred_wid)


# X=[[1.2],[1.7],[0.9],[1.5],[2.0]]   #consider higher index point if two points have equal distance from new point
# y=[[0.5],[0.9],[0.2],[0.7],[1.4]]
# model=KNeighborsRegressor(n_neighbors=3)
# model.fit(X,y)
# l=[[1.6]]
# pred_wid=model.predict(l)
# print(pred_wid)
"""
distance calculation:
        new length   box length   difference
          1.6           1.2          |1.6-1.2|=0.4
          1.6           1.7          |1.6-1.7|=0.1
          1.6           0.9          |1.6-0.9|=0.7
          1.6           1.5          |1.6-1.5|=0.1
          1.6           2.1          |1.6-2.1|=0.5          
"""

###---iris data
# iris = load_iris()
# X = iris.data[:30, 2].reshape(-1, 1)   # petal length (first 30 samples)
# y = iris.data[:30, 3]                  # petal width
#
#
# model = KNeighborsRegressor(n_neighbors=3)
# model.fit(X, y)
#
# # Predict for a few values
# test_points = [[1.0], [1.4], [1.6], [2.0]]  #some more petal lenghts to predict petal widths
# predictions = model.predict(test_points)
# print(predictions)  #predicted petal widths
# print(predictions.round(2))




#3:
#######################################----- Learn About Feature Scaling (for KNN) -----##########################################

# iris = load_iris()
# X = iris.data[:30, 2].reshape(-1, 1)   # petal length (first 30 samples)
# y = iris.data[:30, 3]                  # petal width
# # 1. Create the scaler and fit it to X
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)  # X is training data
#
# # 2. Train the model on the scaled data
# model = KNeighborsRegressor(n_neighbors=3)
# model.fit(X_scaled, y)
#
# # 3. Scale the test point manually before predicting
# test_point =[[1.0], [1.4], [1.6], [2.0]]
# test_point_scaled = scaler.transform(test_point)
#
# # 4. Predict
# pred = model.predict(test_point_scaled)
# print(pred)
# print("Prediction with manual scaling:", pred[0])


# 4:
#######################################----- Practice with a Custom Dataset (KNN + Scaling) -----##########################################


# Step 1: Data
X = [[1000, 2], [1200, 3], [1500, 3], [1800, 4], [2000, 4]]
y = [50, 60, 70, 80, 90]  # Prices in ₹ Lakhs

# Step 2: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Train KNN
model = KNeighborsRegressor(n_neighbors=3)
model.fit(X_train_scaled, y_train)

# Step 5: Predict
new_house = [[1600, 3]]
new_house_scaled = scaler.transform(new_house)
pred = model.predict(new_house_scaled)
# print("Predicted Price (₹ Lakhs):", pred[0])

# Step 6: Evaluate on test set
test_pred = model.predict(X_test_scaled)
# print("Test Set Predictions:", test_pred)
# print("Actual Test Labels:   ", y_test)

"""
Meaning of n_samples_fit_:
    n_samples_fit_ is the number of samples (rows) the model  was fitted on using .fit().
"""
# print(model.n_samples_fit_)

# 5:
#######################################----- K-tuning on classifiers and regressors -----##########################################
"""
K-tuning:
        taking different K-values for model and identify which one is best among them using model evaluation metrics methods 
Why it matters:
    K Value                 	Model Behavior
    Small K (e.g., 1)	    Very sensitive (overfits)
    Large K (e.g., 10+) 	Too generalized (underfits)
    Best K              	Balanced: lowest error or highest accuracy ✅

Example:
    Let’s say you try:
        K=1 → MAE = 4.0
        K=2 → MAE = 3.1 ✅
        K=3 → MAE = 3.3
        K=4 → MAE = 3.5
    So, K=2 is best because it has the lowest Mean Absolute Error (MAE)

Metrics Used for Tuning:
    Task	                  Best K is the one that...
    Regression	            Has lowest MAE/MSE/RMSE
    Classification	        Has highest Accuracy/F1/Recall

Summary:
    Tuning K = Trying multiple K values → Evaluating → Picking the best
    This process is called hyperparameter tuning
"""

##############----- k tuning on classifier

# from sklearn.metrics import accuracy_score
# import matplotlib.pyplot as plt
#
# # Step 1: Load dataset
# iris = load_iris()
# X = iris.data[:, :2]  # sepal length & width
# y = iris.target
#
# # Step 2: Train-test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
# # Step 3: Scale
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)
#
# # Step 4: Try different K values
# k_values = range(1, 11)
# accuracies = []
#
# for k in k_values:
#     model = KNeighborsClassifier(n_neighbors=k)
#     model.fit(X_train_scaled, y_train)
#     y_pred = model.predict(X_test_scaled)
#     acc = accuracy_score(y_test, y_pred)
#     accuracies.append(acc)
#     print(f"K={k} → Accuracy = {acc:.2f}")
"""
output:
K=1 → Accuracy = 0.70
K=2 → Accuracy = 0.70
K=3 → Accuracy = 0.83
K=4 → Accuracy = 0.73
K=5 → Accuracy = 0.77
K=6 → Accuracy = 0.77
K=7 → Accuracy = 0.80
K=8 → Accuracy = 0.83
K=9 → Accuracy = 0.83
K=10 → Accuracy = 0.77

more accuracy means mostly model predicted correctly
for k=3,8,9 this trained model gives more accuracy i.e best predictions
"""
# Step 5: Plot
# plt.plot(k_values, accuracies, marker='o')
# plt.xlabel("K (Number of Neighbors)")
# plt.ylabel("Accuracy")
# plt.title("KNN Classifier: Tuning K")
# plt.grid(True)
# plt.show()

##############-----k tuning on regressor
# from sklearn.metrics import mean_absolute_error
# import matplotlib.pyplot as plt
#
# X = [[1000, 2], [1200, 3], [1500, 3], [1800, 4], [2000, 4]]
# y = [50, 60, 70, 80, 90]
#
# # Split
# from sklearn.model_selection import train_test_split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
# # Scale
# from sklearn.preprocessing import StandardScaler
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)
#
# # Try different K values
# errors = []
# k_values = range(1,5)
#
# for k in k_values:
#     model = KNeighborsRegressor(n_neighbors=k)
#     model.fit(X_train_scaled, y_train)
#     y_pred = model.predict(X_test_scaled)
#     mae = mean_absolute_error(y_test, y_pred)
#     errors.append(mae)
#     print(f"K={k} → MAE = {mae:.2f}")
"""
Output:
K=1 → MAE = 10.00
K=2 → MAE = 0.00
K=3 → MAE = 6.67
K=4 → MAE = 12.50
less error means mostly correct values predicted
for k=2 this trained model gives correct output
"""

# Plot
# plt.plot(k_values, errors, marker='o')
# plt.xlabel("K (Number of Neighbors)")
# plt.ylabel("Mean Absolute Error")
# plt.title("Tuning K in KNN")
# plt.grid(True)
# plt.show()

#######################################----- K is hyperparameter -----##########################################

"""
K is a Hyperparameter in KNN
    Definition:
            A hyperparameter is a setting you choose manually before training a model.
    So in KNN:
            K (number of neighbors) is not learned from the data
            You set it yourself
            That makes it a hyperparameter ✅
"""


"""
best params
param_grid = {
    'n_neighbors': [3, 5, 7, 9, 15, 21, 31],
    'weights': ['uniform', 'distance'],
    'metric': ['minkowski', 'manhattan'],
    'p': [1, 2]   # used only when metric='minkowski'
}
"""
