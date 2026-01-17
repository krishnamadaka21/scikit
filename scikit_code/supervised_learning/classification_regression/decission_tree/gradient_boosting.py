"""
Imagine You're a Student Trying to Improve Your Test Score
    Let’s say you took a test and scored 60 out of 100. You want to improve your score.
    First Attempt (First Model):
        You review your test, find your weak topics, and fix the biggest mistakes. Now your score improves to 75.
    Second Attempt (Second Model):
        You focus only on mistakes you still made (not the ones already fixed). You fix more errors and score 85.
    Third Attempt (Third Model):
        Again, you target only the remaining errors, and now score 92.

    Each step improves the previous attempt, mainly by fixing what was wrong last time.

In Machine Learning Terms
    Each "test attempt" = a model (called a weak learner, usually a small decision tree).
    The goal = reduce the errors made by the previous model.
    "Focusing on mistakes" = using gradient (direction of error) to guide what to fix next.
    Boosting = combining all the models together to form a strong final model.

Gradient Boosting Process:
    Start with a simple model (e.g., a small tree).
    Check where it made mistakes (calculate error).
    Train a new model to fix just those mistakes.
    Repeat steps 2–3 for many rounds.
    Final prediction = combine all models’ outputs (usually by adding them up).

Formula (basic idea, no math needed to understand):
    Final Prediction = Model1 + Model2 + Model3 + ...
    Each new model fixes the errors of the combined previous ones.

Why It's Powerful:
    Focuses learning where the model is weak.
    Works well for both classification and regression.
    Builds an ensemble (team of models) that’s much better than any one model alone.

Real-life Use
    Gradient Boosting is used in many top ML tools like:
        XGBoost
        LightGBM
        CatBoost

They’re extremely powerful in winning Kaggle competitions and real-world business problems.
"""
"""
Summary:
    Feature	                  Description
    Type of base model	    Decision Trees (usually shallow, like max_depth=3)
    Number of models	    Multiple (you set it using n_estimators)
    Order of training	    Sequential (each model improves the previous)
    Final prediction	    Sum (regression) or weighted votes (classification) of all trees
    Goal	                Reduce error step by step

So yes:
    ✅ All models used in Gradient Boosting are decision trees.
    ✅ They are trained one after another, not in parallel (unlike Random Forest).
    ✅ Each new tree improves the performance by focusing on what's still wrong.
"""
###############################################---- classification ----##############################################

# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import GradientBoostingClassifier
# from sklearn.metrics import accuracy_score
#
# # Load dataset
# iris = load_iris()
# X = iris.data
# y = iris.target
#
# # Split data
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#
# # Create Gradient Boosting model
# model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
#
# # Train the model
# model.fit(X_train, y_train)
#
# # Predict on test data
# y_pred = model.predict(X_test)
#
# # Evaluate the model
# accuracy = accuracy_score(y_test, y_pred)
# print("Accuracy:", accuracy)
"""
Explanation of Key Parameters:
    n_estimators=100: Use 100 trees (models).
    learning_rate=0.1: How much each tree contributes (smaller = slower but more precise).
    max_depth=3: Each tree is small (not too complex).
    random_state: For consistent results.
"""

###############################################---- regression ----##############################################


# from sklearn.datasets import fetch_california_housing
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import GradientBoostingRegressor
# from sklearn.metrics import mean_squared_error
#
# # Load dataset
# data = fetch_california_housing()
# X = data.data
# y = data.target
#
# # Split data
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
# # Create Gradient Boosting Regressor
# model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
#
# # Train the model
# model.fit(X_train, y_train)
#
# # Predict on test data
# y_pred = model.predict(X_test)
#
# # Evaluate the model
# mse = mean_squared_error(y_test, y_pred)
# print("Mean Squared Error:", mse)
"""
Notes:
    This is a regression task because the target is a continuous value (price).
    Gradient Boosting works great here by building trees that correct the previous errors.
    You can try tuning:
        n_estimators = number of trees
        learning_rate = step size for each correction
        max_depth = depth of each small tree
"""
"""
best params
param_grid = {
    'n_estimators': [200, 500, 800],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [2, 3, 4],
    'subsample': [0.6, 0.8, 1.0],
    'max_features': ['sqrt', None]
}
"""