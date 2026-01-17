"""
Cross-Validation (Manual Example)

    Step 1: Take a simple dataset
        Suppose we have a dataset of 10 samples with one feature (X) and one target (y):
        Sample	X	y
            1	1	2
            2	2	4
            3	3	6
            4	4	8
            5	5	10
            6	6	12
            7	7	14
            8	8	16
            9	9	18
            10	10	20
    This is a perfect linear dataset: y = 2x.

    Step 2: What is cross-validation?

        Instead of training and testing once (train/test split), cross-validation repeatedly splits the data into training and testing sets so that every sample gets tested at least once.
        The most common type is k-fold cross-validation.

    Step 3: Example with 5-Fold Cross Validation
        We split the dataset into 5 equal parts (folds):
            Fold 1: samples 1–2
            Fold 2: samples 3–4
            Fold 3: samples 5–6
            Fold 4: samples 7–8
            Fold 5: samples 9–10

        Now we do 5 rounds of training/testing:
            Round 1: Train on Folds 2–5, test on Fold 1
            Round 2: Train on Folds 1,3–5, test on Fold 2
            Round 3: Train on Folds 1–2,4–5, test on Fold 3
            Round 4: Train on Folds 1–3,5, test on Fold 4
            Round 5: Train on Folds 1–4, test on Fold 5

    Step 4: Training & Testing (manually thinking)
        Suppose we fit a linear regression model on each round.
        Since the data is perfectly linear (y = 2x), the model will always predict perfectly.
        So, in each fold, when we test, the predictions match exactly with the real y.
        ✅ Error in each fold = 0

    Step 5: Final Result
        Cross-validation takes the average error across all folds:
                CV_Error = (Error(Fold1) + Error(Fold2) + Error(Fold3) + Error(Fold4) + Error(Fold5)) / 5
        Here:
            CV_Error = (0 + 0 + 0 + 0 + 0) / 5
            CV_Error = 0
        This means our model generalizes perfectly.

Why is this useful?

        If we only did one train/test split, we might get lucky or unlucky depending on which samples were in test.
        Cross-validation ensures that every data point is tested.
        The average error gives a more reliable measure of how well the model generalizes.
"""
#####################--- cross validation on regression ---###################
"""
Step 1: Choose an error metric

    Common ones are:
        Mean Absolute Error (MAE):
            MAE = (1/n) * Σ | y_i - y_pred_i |
        Mean Squared Error (MSE):
            MSE = (1/n) * Σ (y_i - y_pred_i)²
        Root Mean Squared Error (RMSE):
            RMSE = √MSE
    For clarity, let’s use MSE.

Step 2: Example with noisy data

    Let’s modify the earlier dataset slightly (add some noise so error appears):
    Sample	X	y (True)
       1	1	2.1 
       2	2	3.9
       3	3	6.2
       4	4	7.8
       5	5	10.1
       6	6	12.2
       7	7	13.9
       8	8	16.3
       9	9	18.2
      10	10	20.4

        Now the relationship is still approx y ≈ 2x, but not perfect.

Step 3: Perform one fold manually
    Say we’re in Fold 1:
        Test = samples [1,2]
        Train = samples [3–10]
    We fit a simple linear regression model on training data.
        Suppose the model learns:
            y_pred = 2.02x - 0.05
    Now test it on Fold 1:
        For sample 1 (x=1, y=2.1):
            y_pred = 2.02(1) - 0.05 = 1.97
            Error = (2.1 - 1.97)² = 0.0169
        For sample 2 (x=2, y=3.9):
            y_pred = 2.02(2) - 0.05 = 3.99
            Error = (3.9 - 3.99)² = 0.0081
    
    MSE (Fold 1):
            MSE = (0.0169 + 0.0081) / 2 = 0.0125


Step 4: Repeat for other folds

    Each fold will give an MSE like:
        Fold 1 → 0.0125
        Fold 2 → 0.0200
        Fold 3 → 0.0154
        Fold 4 → 0.0102
        Fold 5 → 0.0180


Step 5: Average the errors
    CV_Error = (0.0125 + 0.0200 + 0.0154 + 0.0102 + 0.0180) / 5
    CV_Error = 0.0152


✅ That’s how you calculate error for each fold → then take the average for cross-validation performance.
"""

#####################--- cross validation on classification ---###################

"""
Cross-Validation for Classification (Manual Example)

Step 1: Choose metrics for classification

    Common error/accuracy measures:
    Accuracy:
        Accuracy = Correct Predictions / Total Predictions
    Error Rate:
        Error = 1 - Accuracy
    Other useful metrics (especially when classes are imbalanced):
        Precision
        Recall
        F1-score

Step 2: Example Dataset

    Suppose we have 10 samples with features (X) and labels (y = class 0 or 1):
    Sample	X	y (True Class)
        1	1	0
        2	2	0
        3	3	0
        4	4	0
        5	5	0
        6	6	1
        7	7	1
        8	8	1
        9	9	1
        10	10	1

    So it’s a simple dataset:
        Low X → class 0
        High X → class 1

Step 3: Do 5-Fold Cross Validation

    We split into 5 folds:
        Fold 1 = samples [1,2]
        Fold 2 = samples [3,4]
        Fold 3 = samples [5,6]
        Fold 4 = samples [7,8]
        Fold 5 = samples [9,10]

Step 4: Train & Test (Example with Fold 1)
    Train on samples [3–10]
    Suppose we use a simple rule classifier:
    If X < 5.5 → predict class 0  
        Else       → predict class 1


    Now test on Fold 1:
        Sample 1: True=0, Pred=0 ✅ Correct
        Sample 2: True=0, Pred=0 ✅ Correct

    Accuracy (Fold 1) = 2/2 = 100%
    Error (Fold 1) = 0


Step 5: Continue for Fold 2

    Test = samples [3,4]
    Both True=0, classifier predicts 0 ✅✅
    Accuracy = 100%, Error = 0


Step 6: Fold 3

    Test = samples [5,6]
    Sample 5 → True=0, Pred=0 ✅
    Sample 6 → True=1, Pred=1 ✅
    Accuracy = 100%, Error = 0


Step 7: Fold 4

    Test = samples [7,8]
    Both True=1, classifier predicts 1 ✅✅
    Accuracy = 100%, Error = 0


Step 8: Fold 5

    Test = samples [9,10]
    Both True=1, classifier predicts 1 ✅✅
    Accuracy = 100%, Error = 0


Step 9: Final Result

    Fold Accuracies = [1.0, 1.0, 1.0, 1.0, 1.0]
    Average Accuracy = 1.0
    Cross-validation Error = 0
"""