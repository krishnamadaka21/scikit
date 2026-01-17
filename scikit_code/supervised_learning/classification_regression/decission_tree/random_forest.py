"""
Imagine this:
    You're trying to decide what movie to watch. Instead of asking just one friend, you ask 10 friends and go with the majority vote. That’s more reliable, right?
What is Random Forest?
    Random Forest is like asking lots of decision trees for their opinion, then taking the majority answer (for classification) or the average (for regression).

It is:
    An ensemble method (uses multiple models together)
    Based on Decision Trees
    More accurate and less overfitting than a single tree

How does it work?
    Data is split into random parts (bootstrap samples).
    For each part, a decision tree is trained.
    At each tree node, only a few random features are considered (not all).

Final prediction:
    Classification → majority vote from trees
    Regression → average of all tree predictions

Simple example:
    Suppose we want to predict if a student will pass or fail based on "study hours" and "attendance".
    Random Forest creates, say, 5 trees, each trained on random parts of the data.
    Each tree gives its own "pass" or "fail" prediction.
    Final result = the majority of the 5 trees' answers.
"""
"""
In Random Forest Classification, if there's a tie in the majority vote from trees, then:
    By default in scikit-learn:
            If two or more classes get the same number of votes, 
            the classifier will break the tie by choosing the class with the smallest label (i.e., the one that appears first when sorted).

In Random Forest Regression, the final prediction is:
    The average (mean) of all predictions made by the individual decision trees.
    How does it work?
        Suppose we have 5 trees, and we want to predict the salary for 5.5 years of experience.
        Each tree gives a different prediction:
                Tree 1: 67000  
                Tree 2: 68000  
                Tree 3: 66000  
                Tree 4: 67500  
                Tree 5: 66500
    Final Prediction =
                    (67000+68000+66000+67500+66500)/5 = 335000/5 =67000
              So, 67000 is the final predicted salary.      
 
"""
###############################################---- classification ----##############################################

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load sample dataset
iris = load_iris()
X = iris.data         # Features
y = iris.target       # Labels (0, 1, 2 for species)

# 2. Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Create and train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Make predictions
y_pred = model.predict(X_test)

# 5. Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)  # Example output: Accuracy: 1.0 (100% on iris is common)
"""
Notes:
    n_estimators=100: number of trees in the forest
    random_state: keeps results reproducible
    iris: built-in dataset (easy for beginners)
    Accuracy usually high on this small clean dataset
"""

###############################################---- regression ----##############################################


"""
Let’s say you have a file called data.csv that looks like this:

    experience,salary
        1,40000
        2,45000
        3,50000
        4,60000
        5,65000
        6,70000
        7,75000
        8,80000
        9,85000
        10,90000

We will predict salary based on experience.
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1. Load CSV file
data={
    "experience":[1,2,3,4,5,6,7,8,9,10],
    "salary":[40000,45000,50000,60000,65000,70000,75000,80000,85000,90000]
}
df = pd.DataFrame(data)

# 2. Split features (X) and target (y)
X = df[["experience"]]  # input column should be in double brackets
y = df["salary"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Create Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Evaluate
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)  # Example output: MSE: 2500000.0

# 7. Predict for new data
print("Predicted salary for 5.5 years experience:", model.predict([[5.5]]))

"""
best params

param_grid = {
    "n_estimators": [50, 100, 200, 300],            # number of trees
    "max_depth": [None, 5, 10, 20, 30],             # depth of trees
    "min_samples_split": [2, 5, 10],                # min samples to split
    "min_samples_leaf": [1, 2, 4],                  # min samples at leaf
    "max_features": ["sqrt", "log2"],               # features per split
    "bootstrap": [True, False]                      # sampling method
}
"""

