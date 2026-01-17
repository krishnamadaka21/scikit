"""
For Regression (e.g. predicting price):
    Metrics:
            Metric	                                            Meaning
               Mean Absolute Error (MAE)    	            Average of absolute errors
               Mean Squared Error (MSE)     	            Average of squared errors
               Root Mean Squared Error (RMSE)	            Square root of MSE
               R² Score (Coefficient of Determination)  	1 - (error of model / error of baseline)
"""
################################------ Mean Absolute Error(MAE) -------################################
"""
1. Mean Absolute Error (MAE)
    Definition:
            MAE is the average of the absolute differences between the actual and predicted values.
    Formula: 
            in notes
    Interpretation:
            MAE gives the average magnitude of errors in a set of predictions, without considering their direction.
            Lower MAE = better model performance.
            It treats all errors equally (no squaring), making it less sensitive to outliers than MSE.     
    Notes:  
        MAE is in the same unit as the target variable (e.g., rupees, dollars).
        Good for situations where all errors are equally important. 
           
Optional but Valuable Concepts for MAE:
    Comparison with Other Metrics:
        MAE vs MSE: MAE is less sensitive to outliers, MSE penalizes larger errors more.
    When to Prefer MAE:
        Use MAE when all errors should be treated equally.
        Good when your data doesn't have large outliers.
    Drawbacks of MAE:
        MAE is not differentiable at 0, which can make it harder to use as a loss function in some optimization algorithms (like gradient descent).But most libraries handle this.
    MAE as a Loss Function:
        In neural networks, it is known as L1 Loss.                     
"""
from sklearn.metrics import mean_absolute_error

# Actual vs Predicted
# y_true = [100, 150, 200, 250]
# y_pred = [110, 140, 210, 240]
# mae = mean_absolute_error(y_true, y_pred)
# print("MAE:", mae)


################################------ Mean Squared Error(MSE) -------################################

"""
2. Mean Squared Error (MSE)
    Definition:
            MSE is the average of the squared differences between actual and predicted values
    Formula:
            in notes
    Interpretation:
        Measures the average squared error.
        Larger errors are penalized more than smaller ones because of squaring.
        Good when you want your model to strongly avoid large errors.                
    Property	                MAE	            MSE
    Penalizes large errors?	    No	            Yes (heavily)
    Sensitive to outliers?  	Less	        More
    Units	                    Same as target	Squared units of target
    Differentiable?	            Not everywhere	Yes (smoother for gradient descent)   
    
     When to Use MSE:
        When large errors are more costly or risky.
        In training ML models (e.g. in linear regression, neural networks) where smooth loss functions are preferred     
"""
# from sklearn.metrics import mean_squared_error
#
# # Actual vs Predicted
# y_true = [100, 150, 200, 250]
# y_pred = [110, 140, 210, 240]
#
# mse = mean_squared_error(y_true, y_pred)
# print("MSE:", mse)


################################------ Root Mean Squared Error(RMSE) -------################################

"""
3. Root Mean Squared Error (RMSE)
    Definition:
        RMSE is the square root of the Mean Squared Error (MSE).
        It brings the error back to the same unit as the target variable.
    Formula:
            in notes        
    Interpretation:
        RMSE gives an idea of how far off predictions are on average, like MAE, but penalizes large errors more (since it's based on MSE).
        Same units as target variable, which makes it more interpretable than MSE.    
    Comparison:
        Metric	      Units	    Penalizes Outliers	Easy to Interpret
        MAE	            Same	    No	                Yes
        MSE	            Squared	    Yes      	        No
        RMSE	        Same	    Yes             	Yes (and common!)    
    When to Use RMSE:
        When you want a single-number summary of error with real-world units.
        Often used to evaluate regression models.
        More sensitive to outliers than MAE.    
"""
# from sklearn.metrics import mean_squared_error
# import numpy as np
#
# # Actual vs Predicted
# y_true = [100, 150, 200, 250]
# y_pred = [110, 140, 210, 240]
#
# mse = mean_squared_error(y_true, y_pred)
# rmse = np.sqrt(mse)
#
# print("MSE:", mse)
# print("RMSE:", rmse)

################################------ R² Score (R-Squared Score)-------################################
"""
4. R² Score (Coefficient of Determination)
    Definition:
        R² (R-squared) measures how well your model explains the variability of the target variable compared to a simple baseline (mean of actual values).
    Formula:
            in notes        
    Interpretation:  
        R² = 1 → perfect model (predictions = actual values)
        R² = 0 → model is no better than just predicting the mean of the actual values
        R² < 0 → model is worse than predicting the mean
    In Simple Words:
        It tells you what percentage of the variance in the target variable is explained by your model.    
     Important Points:
            R² is unitless.
            Doesn’t directly show how large the errors are (use MAE/RMSE for that).
            Can be misleading if used alone, especially on small or imbalanced datasets.
            Best used along with MAE/RMSE.     

  
"""
from sklearn.metrics import r2_score

y_true = [100, 150, 200, 250]
y_pred = [110, 140, 210, 240]

r2 = r2_score(y_true, y_pred)
print("R² Score:", r2)
# Output:
#   R² Score: 0.96
#   This means 96% of the variation in the actual prices is explained by your model.

""""
Summary Table of All 4 Metrics:
    Metric  	Meaning         	Sensitive to Outliers	    Units	    Best Value
    MAE 	Avg. absolute error	        No	                Same as target	    0
    MSE	    Avg. squared error	        Yes	                Squared         	0
    RMSE	Square root of MSE	        Yes	                Same as target  	0
    R²	    % variance explained	    No	                Unitless        	1
"""



