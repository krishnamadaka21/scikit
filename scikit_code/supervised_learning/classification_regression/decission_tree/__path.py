"""
1. Basic Concepts
    What is a Decision Tree?
        Types of Decision Trees:
            Classification Tree
            Regression Tree
    Terminologies:
        Root Node, Internal Node, Leaf Node
        Parent/Child nodes
        Depth of the tree
        Path, Split, Branch

2. Splitting Criteria
    Understand how the tree decides where to split:
        For Classification:
            Gini Impurity
            Entropy & Information Gain
            Gain Ratio
        For Regression:
            Mean Squared Error (MSE)
            Mean Absolute Error (MAE)
            Reduction in Variance

3. Tree Building Algorithms
    ID3 (uses entropy and information gain)
    C4.5 (uses gain ratio)
    CART (used in scikit-learn, supports classification and regression, uses Gini or MSE)

4. Stopping Criteria (Pre-Pruning)
    max_depth
    min_samples_split
    min_samples_leaf
    max_leaf_nodes

5. Pruning (Post-Pruning)
    To prevent overfitting:
    Cost Complexity Pruning
    Reduced Error Pruning
    alpha (ccp_alpha) in sklearn

6. Overfitting vs Underfitting
    High depth tree → overfit
    Shallow tree → underfit
    Pruning helps generalization

7. Feature Importance
    How Decision Trees can be used to calculate the importance of features

8. Handling Categorical vs Numerical Features
    How splits are handled for:
    Numerical: <= or >
    Categorical: equality match (e.g., color == red)
9. Advantages and Disadvantages
    ✅ Pros:
        Easy to understand
        Handles both types of features
        No need for feature scaling

    ❌ Cons:
        Overfitting
        Unstable with small changes in data
        Biased with imbalanced datasets

10. Ensemble Methods Related to Trees
    Random Forests
    Gradient Boosting Trees (XGBoost, LightGBM, CatBoost)
    Bagging vs Boosting

11. Practical Use in Scikit-Learn
    DecisionTreeClassifier
    DecisionTreeRegressor
    Important parameters: criterion, max_depth, min_samples_split, etc.
    Visualization: plot_tree, export_text

12. Evaluation Metrics
    Classification:
            Accuracy, Precision, Recall, F1-Score,Confusion Matrix
    Regression:
            RMSE, MAE, R² Score

13. Miscellaneous
    Decision Boundaries
    Handling Missing Values
    How trees deal with outliers
    How Decision Trees perform with imbalanced datasets
"""