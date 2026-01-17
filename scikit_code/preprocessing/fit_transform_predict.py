from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

"""
1. fit()
    Purpose:
        To learn from the data. It calculates or trains based on input data.
        For preprocessors like StandardScaler: it computes mean and std.
        For models like LinearRegression: it learns the weights (coefficients) from training data.
"""

# scaler = StandardScaler()
# scaler.fit([[1], [2], [3]])  # Learns mean and std


"""
2. transform()
    Purpose:
        To apply the transformation learned during fit().
        It uses the learned parameters to modify the input data.
        Used with transformers like StandardScaler, OneHotEncoder, etc.
"""

# scaler.transform([[4], [5]])
# Uses the learned mean and std to scale new data
# without fit transform will raise an error,because before it transform it should learn
"""
3. fit_transform()
    Purpose:
        Shortcut for doing fit() and transform() together on the same data.
"""
# scaler.fit_transform([[1], [2], [3]])
# First learns from data, then applies transformation"""




# scaling=MinMaxScaler()
# res_fit=scaling.fit([[1],[2],[3]])  # learning
# #min=1 and max=3
# print(res_fit)
# # res_trans=scaling.transform([[1],[2],[3]]) #transforming
# # print(res_trans)
# res_trans=scaling.transform([[4],[5],[6]]) #transforming
# print(res_trans)
"""
When fitted on [1, 2, 3]:
    Min = 1
    Max = 3

Now transforming [4, 5, 6]:
       Xscaled= (X-Xmin)/(Xmax-Xmin)
        
        (4-1)/(3-1)=3/2=1.5
        (5-1)/(3-1)=4/2=2.0
        (6-1)/(3-1)=5/2=2.5

"""

# res_fit_trans=scaling.fit_transform([[1],[2],[3]])
# print(res_fit_trans)

# print(scaling.fit_transform([[1], [2], [3]], [2, 4, 6]))
"""
What is y in fit(X, y) or fit_transform(X, y)?
        X → Input features (independent variables)
        y → Target labels (dependent variable / output)
y Usage in Machine Learning:
    Type	                                                         Uses y?	Explanation
        Supervised models	                                            ✅ Yes	They learn from input-output mapping (X → y). Example: LinearRegression, DecisionTreeClassifier, RandomForestClassifier
        Preprocessors / Transformers (e.g., scalers, encoders)	        ❌ No	They only transform X, and ignore y. Example: StandardScaler, MinMaxScaler, OneHotEncoder
        Unsupervised models                                            	❌ No	These learn from structure in X only. Example: PCA, KMeans, DBSCAN
        Supervised Transformers / Feature selectors	                    ✅ Yes	They use y to select features or modify data. Example: SelectKBest, RFE
"""


"""
4. predict()
    Purpose:
        Used with trained models to make predictions.
        After a model is trained using fit(), predict() gives output on new data
"""
# from sklearn.linear_model import LinearRegression
#
# model = LinearRegression()
# model.fit([[1], [2], [3]], [2, 4, 6])  # Fit with X and y
# print(model.predict([[4], [5]]))  # Predict for new X


##--fit and transform using rows
# scaling=MinMaxScaler()
# scaling.fit([[1,2,3]])
# print(scaling.transform([[1,2,3]]))


"""
Meaning of n_samples_seen_:
    n_samples_seen_ is the number of samples (rows) the model or transformer was seen.
"""
from sklearn.preprocessing import StandardScaler
import numpy as np

X = np.array([[1, 2], [3, 4], [5, 6]])
scaler = StandardScaler().fit(X)

print(scaler.n_samples_seen_)  # Output: 3
"""
Difference Between n_samples_fit_ and n_samples_seen_
Attribute	            Used In	Meaning
n_samples_fit_	        Some estimators (e.g., KMeans, PCA)	Number of samples model was fitted on
n_samples_seen_	        Incremental transformers (e.g., StandardScaler)	Number of samples seen (for partial_fit, or streaming)

Estimator/Transformer	    Attribute you should use
StandardScaler          	n_samples_seen_ ✅
PCA, KMeans, etc.	        n_samples_fit_ ✅
"""


