"""
Model Evaluation in Machine Learning:
        Model Evaluation is the process of measuring how well your machine learning model performs.
        It helps you understand if your model is learning correctly and making good predictions.

Why Evaluate a Model?
    To answer:
        Is the model accurate?
        Is it underfitting or overfitting?
        Is it better than a baseline or another model?

Depends on Model Type:
    1. For Classification (e.g. spam vs not spam):
        Metrics:
            Metric	                    Meaning
              Accuracy	            Correct predictions / Total predictions
              Precision	            How many predicted positives are actually positive
              Recall (Sensitivity)	How many actual positives were correctly predicted
              F1-score	            Harmonic mean of precision and recall
              Confusion Matrix	    Table of TP, FP, FN, TN
              ROC-AUC	            How well model distinguishes between classes

    Use sklearn.metrics for all these.

2. For Regression (e.g. predicting price):
    Metrics:
            Metric	                                            Meaning
               Mean Absolute Error (MAE)    	            Average of absolute errors
               Mean Squared Error (MSE)     	            Average of squared errors
               Root Mean Squared Error (RMSE)	            Square root of MSE
               R² Score (Coefficient of Determination)  	1 - (error of model / error of baseline)
"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
