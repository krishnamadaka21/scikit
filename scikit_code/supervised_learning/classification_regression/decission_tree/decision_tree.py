"""
is scaling use in decision trees?
    No, scaling of data is generally not useful or necessary in decision trees (and tree-based models like Random Forest, Gradient Boosted Trees, etc.).
    Summary Table
    Model	                Needs Scaling?
    Decision Tree	        ❌ No
    Random Forest	        ❌ No
    XGBoost/LightGBM	    ❌ No (optional with hist-based)
    k-NN	                ✅ Yes
    SVM                 	✅ Yes
    Logistic/Linear Reg 	✅ Yes
    Neural Network      	✅ Yes


    Splitting is based on thresholds, not distance that's why scaling is not useful

is encoding use in decision trees?
    Yes, encoding is required for categorical features in decision trees.
    Use Ordinal Encoding for ordered data.
    Use One-Hot Encoding for unordered data.
    No scaling is needed.
"""


#########################################################----- classification -----##########################################################
# import pandas as pd
# from sklearn.tree import DecisionTreeClassifier, plot_tree
# import matplotlib.pyplot as plt
# from sklearn.preprocessing import OrdinalEncoder
# from sklearn.preprocessing import MinMaxScaler
# 1. Data
# data = {
#     'Age': [22, 25, 47, 52, 46, 56],
#     'Income': ['Low', 'Medium', 'High', 'Medium', 'Low', 'High'],
#     'Buys': ['No', 'Yes', 'Yes', 'No', 'No', 'Yes']
# }
# df = pd.DataFrame(data)
#
# # 2. Encode categorical values
# df['Income'] = df['Income'].map({'Low': 0, 'Medium': 1, 'High': 2})
# df['Buys'] = df['Buys'].map({'No': 0, 'Yes': 1})
# print(df)
#
#
# # 3. Features and Target
# X = df[['Age', 'Income']]
# y = df['Buys']
#
# # 4. Train the Decision Tree
# model = DecisionTreeClassifier(criterion='entropy')  # using entropy for better splits
# model.fit(X, y)
#
# # 5. Visualize the Tree
# plt.figure(figsize=(10, 6))
# plot_tree(model, feature_names=['Age', 'Income'], class_names=['No', 'Yes'], filled=True)
# plt.show()

# data = {
#     'Age': [22, 25, 47, 52, 46, 56],
#     'Income': ['Low', 'Medium', 'High', 'Medium', 'Low', 'High'],
#     'Buys': ['No', 'Yes', 'Yes', 'No', 'No', 'Yes']
# }
# df = pd.DataFrame(data)
#
# order=[['Low','Medium','High']]
# ohe=OrdinalEncoder(categories=order)
# df['Income']=ohe.fit_transform(df[['Income']])
#
# order=[['No','Yes']]
# ohe=OrdinalEncoder(categories=order)
# df['Buys']=ohe.fit_transform(df[['Buys']])
# print(df)
# # 3. Features and Target
# X = df[['Age', 'Income']]
# y = df['Buys']
#
# # 4. Train the Decision Tree
# model = DecisionTreeClassifier(criterion='entropy')  # using entropy for better splits
# model.fit(X, y)
#
##5. Visualize the Tree
# plt.figure(figsize=(10, 6))
# plot_tree(model, feature_names=['Age', 'Income'], class_names=['No', 'Yes'], filled=True)
# plt.show()


#######################################################--- example
"""
condition: if rank<8 and income!=high then scholarship yes
"""
# data={'rank':[20,1,7,8,10,6,11,5],
# 'income':["medium","low","low","low","medium","high","high",'medium'],
# 'scholarship':["No","yes","yes","No","No","No","No",'yes']
# }
#
# df=pd.DataFrame(data)
# print(df)
# scaler=MinMaxScaler()
# df['rank']=scaler.fit_transform(df[['rank']])
#
# order=[['low','medium','high']]
# oe1=OrdinalEncoder(categories=order)
# df['income']=oe1.fit_transform(df[['income']])
#
# order=[['No','yes']]
# oe2=OrdinalEncoder(categories=order)
# df['scholarship']=oe2.fit_transform(df[['scholarship']])
# print(df)

# x=df[['rank','income']]
# y=df[['scholarship']]
# model=DecisionTreeClassifier()
# model.fit(x,y)
#
# new_data={
#     'rank':[3],
#     'income':'medium',
# }
# df1=pd.DataFrame(new_data)
# df1['rank']=scaler.transform(df1[['rank']])
# df1['income']=oe1.transform(df1[['income']])
# pred=model.predict(df1)
# print(pred)

#########################################################----- regression -----##########################################################
# predict salary
# Creating a simple dataset
# from sklearn.tree import DecisionTreeRegressor
# data = {
#     'YearsExperience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 11 ],
#     'Salary': [30000, 35000, 40000, 45000, 50000, 60000, 65000, 70000, 75000, 80000]
# }
#
# df = pd.DataFrame(data)
# X=df[['YearsExperience']]
# y=df[['Salary']]
# model=DecisionTreeRegressor()
# model.fit(X,y)
# test=[[0],[4],[4.5],[4.5001],[5],[9],[10],[10.000001],[11],[14]]
# test=pd.DataFrame(test,columns=['YearsExperience'])
# pred=model.predict(test)
# print(pred)

# Plotting the results
# import numpy as np
#
# X_grid = np.arange(min(X['YearsExperience']), max(X['YearsExperience']) + 0.01, 0.01)
# X_grid = X_grid.reshape((len(X_grid), 1))
# print(X_grid)
#
# plt.scatter(X, y, color='red', label='Actual')
# plt.plot(X_grid, model.predict(X_grid), color='blue', label='Predicted')
# plt.xlabel('Years of Experience')
# plt.ylabel('Salary')
# plt.title('Decision Tree Regression')
# plt.legend()
# plt.show()



#########################################################----- example using inbuilt da data set -----##########################################################
# from sklearn.datasets import load_iris
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
# iris = load_iris()
# X = iris.data
# y = iris.target

# 2. Train-test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#
# 3. Create and train model (tuned manually)
# model = DecisionTreeClassifier(
#     criterion='gini',         # or 'entropy'
#     max_depth=3,              # limit depth to avoid overfitting
#     min_samples_split=2,      # minimum samples to split
#     min_samples_leaf=1,       # minimum samples in a leaf
#     random_state=42
# )
# model.fit(X_train, y_train)
#
# 4. Prediction and evaluation
# y_pred = model.predict(X_test)
#
#
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
# print("Classification Report:\n", classification_report(y_test, y_pred))
#
"""
best params
for classification
    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [3, 5, 10, 15, None],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 5, 10],
        'max_features': ['sqrt', 'log2', None]
    }
for regression    
    param_grid = {
        'criterion': ['squared_error', 'friedman_mse', 'absolute_error'],
        'max_depth': [3, 5, 10, 15, None],
        'min_samples_split': [2, 5, 10, 20],
        'min_samples_leaf': [1, 2, 5, 10],
        'max_features': ['sqrt', 'log2', None]
    }
"""


