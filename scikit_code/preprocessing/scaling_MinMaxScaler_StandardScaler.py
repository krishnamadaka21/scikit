"""
Topics under Normalization & Standardization
            *.Basic Concepts
            *.Normalization (Min-Max Scaling)
            *.Standardization (Z-score Scaling)
"""

"""
*.Basic Concepts
    1.What is scaling?
    2.Why scaling is needed in machine learning
    3.Difference between normalization and standardization
    4.When to use normalization vs standardization

1.What is Scaling?
    Scaling means changing the size of something — usually numbers — so they are easier to work with or compare.

    In Machine Learning
        Your data might look like this:
                Age 	Income
                 18	     10,000
                 45	     80,000
                 30    	 50,000
        Here, Age is small (18–45), but Income is large (10,000–80,000).
        This confuses the model because it thinks big numbers are more important.
        So we scale all values to be in a similar range:

            Age (scaled)	Income (scaled)
                0.0	            0.0
                1.0	            1.0
                0.5	            0.5

2.Why scale?
    Helps ML model learn faster and better.
    Makes all features (columns) equal in importance.

3.Main Differences
    Feature                   Normalization	                        Standardization
        Range	                0 to 1 (or other fixed range)	Not fixed (can be -∞ to ∞)
        Use when	            You want to bound data      	Data is normally distributed
        Affected by outliers?	✅ Yes                       	✅ Less affected
4.when to use
     Normalization:
          Very useful for ML algorithms like KNN, Neural Networks, SVM
          use it when you want values between 0 and 1.
     standardization:
          Normally distributed data, algorithms like Logistic Regression, SVM, PCA
          Use it when data has positive and negative values and you want mean = 0.

"""

"""
*.Normalization (Min-Max Scaling)
    Min-Max formula
            X_scaled = (X - X_min) / (X_max - X_min)
    Scaling data between 0 and 1
    Scaling to a different range (e.g., -1 to 1)
    Effect of normalization on outliers
    Using MinMaxScaler in scikit-learn
"""
# import numpy as np
#
# data = np.array([
#     [10, 200],
#     [20, 800],
#     [30, 400]
# ])
# from sklearn.preprocessing import MinMaxScaler
# Scaler=MinMaxScaler()
# Normalized_data=Scaler.fit_transform(data)
# print(Normalized_data)

# import pandas as pd
# data=pd.read_csv(r"C:\Users\madak\Desktop\python_libraries\excel_and_csv_files\500hits.csv",encoding='latin-1')
# print(data)
# print(data.columns)
# data=data.drop(columns=['PLAYER'])
from sklearn.preprocessing import MinMaxScaler

##Scaling data between 0 and 1

# Scaler=MinMaxScaler()
# Normalized_data=Scaler.fit_transform(data)   ##returns an array
# # print(Normalized_data)
# Normalised_data_dataframe=pd.DataFrame(Normalized_data,columns=['YRS', 'G', 'AB', 'R', 'H', '2B', '3B', 'HR', 'RBI', 'BB','SO', 'SB', 'CS', 'BA', 'HOF'])
# print(Normalised_data_dataframe.describe()) #check min and max

##Scaling to a different range (e.g., 0 to 10)

# Scaler=MinMaxScaler(feature_range=(0,10))
# Normalized_data=Scaler.fit_transform(data)   ##returns an array
# # print(Normalized_data)
# Normalised_data_dataframe=pd.DataFrame(Normalized_data,columns=['YRS', 'G', 'AB', 'R', 'H', '2B', '3B', 'HR', 'RBI', 'BB','SO', 'SB', 'CS', 'BA', 'HOF'])
# print(Normalised_data_dataframe.describe()) #check min and max

"""
What is an Outlier?
    An outlier is a value that is much higher or lower than the rest of the data.
    Example:
        [10, 12, 14, 16, 100] → 100 is an outlier
        
Problem with Outliers in Normalization:
        Outliers stretch the range, so normal data gets squeezed into a small space.

    Example:
        Original data:
            [10, 12, 14, 16, 100]
             Min = 10, Max = 100

        Value	    Scaled Value
         10	    (10−10)/(100−10) = 0.00
         12	    (12−10)/(100−10) = 0.022
         14	    0.044
         16	    0.067
         100	1.0

        Most values are between 0.0 and 0.07, while the outlier becomes 1.0.
        The normal values are now very close together, which can make the model perform poorly.

        What to Do Instead?
            If your data has outliers:
                Use Standardization instead of Normalization
                Or use RobustScaler (ignores outliers using median & IQR)
            
        Summary:
            Scaling Method	        Effect of Outliers
                Normalization	        ❌ Very sensitive to outliers
                Standardization	        ✅ Less sensitive
                RobustScaler	        ✅ Best for outliers
"""
##RobustScaler
"""
RobustScaler transforms the data so that the median becomes 0
This helps reduce the effect of outliers
formula:
       X_scaled = (X - median) / IQR

"""
import pandas as pd
from sklearn.preprocessing import RobustScaler

data = [[10], [12], [14], [16], [100]]
scaler = RobustScaler()
scaled = scaler.fit_transform(data)
scaled_dataframe=pd.DataFrame(scaled,columns=['age'])
print(scaled_dataframe.median())

"""
*.Standardization (Z-score Scaling)
    Z-score formula
            X_scaled = (X - mean) / standard_deviation
    Mean=0 and standard deviation=1
    When to use standardization (e.g., linear models, PCA)
    Using StandardScaler in scikit-learn
    
"""

# import numpy as np
#
# data = np.array([
#     [10, 200],
#     [20, 800],
#     [30, 400]
# ])
# from sklearn.preprocessing import StandardScaler
# Scaler=StandardScaler()
# Standardized_data=Scaler.fit_transform(data)
# print(Standardized_data)
# print('mean',np.mean(Standardized_data[:,0]))
# print('std',np.std(Standardized_data[:,0]))

# import pandas as pd
# data=pd.read_csv(r"C:\Users\madak\Desktop\python_libraries\excel_and_csv_files\500hits.csv",encoding='latin-1')
# # print(data)
# # print(data.columns)
# data=data.drop(columns=['PLAYER'])
# from sklearn.preprocessing import StandardScaler
# Scaler=StandardScaler()
# Standardized_data=Scaler.fit_transform(data)
# # print(Standardized_data)
# Standardized_data_dataframe=pd.DataFrame(Standardized_data,columns=['YRS', 'G', 'AB', 'R', 'H', '2B', '3B', 'HR', 'RBI', 'BB','SO', 'SB', 'CS', 'BA', 'HOF'])
# print(Standardized_data_dataframe.head())
# print(Standardized_data_dataframe.describe().round(3))


"""
When is scaling needed?
    Scaling is useful for models that rely on distance or gradient:
        k-NN
        SVM
        Logistic Regression
        Linear Regression
        Neural Networks
        PCA
"""