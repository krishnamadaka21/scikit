"""
    For Classification (e.g. spam vs not spam):
        Metrics:
            Metric	                    Meaning
              Accuracy	            Correct predictions / Total predictions
              Precision	            How many predicted positives are actually positive
              Recall (Sensitivity)	How many actual positives were correctly predicted
              F1-score	            Harmonic mean of precision and recall
              Confusion Matrix	    Table of TP, FP, FN, TN
              ROC-AUC	            How well model distinguishes between classes

    Use sklearn.metrics for all these.
"""
################################------ Accuracy -------################################
"""
1.Accuracy
    Meaning:
        How many predictions were correct
    Formula:
        Accuracy= CorrectPredictions/TotalPredictions
        
    accuracy_score() is the main and standard function in sklearn to calculate accuracy.   
     
    Method	                            Type	        Accuracy Calculation
     accuracy_score(y_true, y_pred)	    Direct	        ✔ Best and simplest
     classification_report()	        Indirect	    ✔ Shows accuracy + more
     confusion_matrix()	                Manual	        ❌ You calculate it
     model.score(X_test, y_test)	    Model method	 ✔ Gives accuracy
"""
#####---- accuracy_score(y_true, y_pred) ----####
from sklearn.metrics import accuracy_score

# y_true = [1, 0, 1, 1]
# y_pred = [1, 0, 0, 1]
# print(accuracy_score(y_true, y_pred))  # Output: 0.75

# y_true = [0, 1, 2, 2]
# y_pred = [0, 0, 2, 1]
# print(accuracy_score(y_true, y_pred))

################################------ Precision -------################################

"""
2.Precision
    Meaning: 
            Of all predicted positives, how many were actually correct
    Formula:
            
            Precision(i) = True Positives(i)/(True Positives(i) + False Positives(i))

    precision_score() is the main function in sklearn.metrics for calculating precision.
    
    True Positives(TP), True Negatives(TN), False Positives(FP), False Negatives(FN)
    y_true        y_pred       result
     0              0          True Negatives(TN) for class 0
     1              1          True Positives(TP) for class 1
     2              2          True Positives(TP) for class 2
     0              1          False Positives(FP) for class 0,FN for class 1
     1              0          False Negatives(FN)  for class 1,FP for class 0
     2              1          FN for class 2,FP for class 1
       
    Method	                    Gives Precision?	Notes
    precision_score()	            ✅ Yes	        ✔ Main method
    classification_report()        	✅ Yes	        ✔ With other metrics
    confusion_matrix() + manual	    ✅ Yes	        ❌ Manual
    Model .score()	                ❌ No	        Only gives accuracy
    
"""

#####---- precision_score(y_true, y_pred) ----####
# Syntax: precision_score(y_true, y_pred, average=None or 'macro' or 'micro')
# average = 'binary' | 'micro' | 'macro' | 'weighted' | None
from sklearn.metrics import precision_score

# y_true = [1, 0, 1, 1, 0]
# y_pred = [1, 0, 0, 1, 1]
# precision = precision_score(y_true, y_pred)
# print("Precision:", precision)
"""
Actual:     1   0   1   1   0
Predicted:  1   0   0   1   1

→ True Positives (TP) = 2 (correct 1's)
→ False Positives (FP) = 1 (wrong 1 for actual 0)
Precision = 2 / (2 + 1) = 0.666...

"""


# y_true = [0, 1, 2, 2]
# y_pred = [0, 0, 2, 1]
# print("Per class (no average):", precision_score(y_true, y_pred, average=None))  # [0.5, 0. , 1. ]
# print("Macro average:", precision_score(y_true, y_pred, average='macro'))        # 0.5
# print("Micro average:", precision_score(y_true, y_pred, average='micro'))        # 0.5
# print("weighted average:", precision_score(y_true, y_pred, average='weighted'))
# print(precision_score(y_true, y_pred))
"""
Final Precision Scores (Per Class):
    Precision for class 0 = 0.5
    Precision for class 1 = 0.0
    Precision for class 2 = 1.0
    
Macro average (mean of per-class precisions):
        (0.5 + 0.0 + 1.0) / 3 = 0.5
Micro average (total TP / total (TP + FP)):
        Total TP = 1 (class 0) + 0 (class 1) + 1 (class 2) = 2
        Total FP = 1 (class 0) + 1 (class 1) + 0 (class 2) = 2
                    2 / (2 + 2) = 0.5
weight average:                    
            weighted(prevision)=summation(precision(i)*support(i)) / total support
            Support = How many times a class appears in y_true (actual labels)  
            y_true = [0, 1, 2, 2]
            Then:
                Class	Support
                0	        1
                1	        1
                2	        2
            
            (0.5*2 + 0.0*1 + 1.0*2)/4 = 0.625                  

"""


################################------ Recall -------################################

"""
3.Recall
     Recall (also called Sensitivity or True Positive Rate) tells you:
        "Out of all actual positives for a class, how many did the model correctly predict?"
    Formula:
            Recall(i) = True Positives(i)/(True Positives(i) + False Negatives(i))
        
    recall_score() is the main function in sklearn.metrics for calculating precision.

    Method	                        What It Gives
    recall_score()	                Main recall function
    classification_report()	        Full table with recall
    confusion_matrix() + manual	    Calculate recall yourself
    .score() on models	            ❌ Only gives accuracy (not recall)
"""
#####---- recall_score() ----####
# Syntax: recall_score(y_true, y_pred, average=None or 'macro' or 'micro')
# average = 'binary' | 'micro' | 'macro' | 'weighted' | None
from sklearn.metrics import recall_score

# y_true = [1, 0, 1, 1, 0]
# y_pred = [1, 0, 0, 1, 1]
# recall = recall_score(y_true, y_pred)
# print("Precision:", recall)

# y_true = [0, 1, 2, 2]
# y_pred = [0, 0, 2, 1]
#
# print("Recall per class:", recall_score(y_true, y_pred, average=None))     # [1. , 0. , 0.5]
# print("Macro average recall:", recall_score(y_true, y_pred, average='macro'))  # 0.5
# print("Micro average recall:", recall_score(y_true, y_pred, average='micro'))  # 0.5
# print("weighted average:", recall_score(y_true, y_pred, average='weighted'))
# print(recall_score(y_true, y_pred))
"""
Step-by-step Index Table
Index	y_true	y_pred	  Explanation
0	       0	   0	✅ TP for class 0
1	       1	   0	❌ FN for class 1
2	       2	   2	✅ TP for class 2
3	       2	   1	❌ FN for class 2

class     TP     FN   Recall
0          1      0     1 / (1+0) = 1
1          0      1     0 / (0+1) = 0
1          1      1     1 / (1+1) = 0.5

Final Recall Scores (Per Class):
    Recall for class 0 = 1.0
    Recall for class 1 = 0.0
    Recall for class 2 = 0.5

Macro average (mean of per-class precisions):
        (1.0 + 0.0 + 0.5) / 3 = 0.5
Micro average (total TP / total (TP + FP)):
        Total TP = 1 (class 0) + 0 (class 1) + 1 (class 2) = 2
        Total FN = 0 (class 0) + 1 (class 1) + 1 (class 2) = 2
                    2 / (2 + 2) = 0.5
weight average:                    
            weighted(recall)=summation(recall(i)*support(i)) / total support
            Support = How many times a class appears in y_true (actual labels)                    
"""
################################------ F1 score -------################################

"""
What is F1 Score?
    F1-score is the harmonic mean of precision and recall.
    It is especially useful when:
        You care equally about precision and recall.
        Your data is imbalanced (like 90% class 0, 10% class 1).
    Formula:
        F1 = 2 * (precision * recall) / (precision + recall) 

    Method	                        Gives F1?	       Notes
    f1_score()	                    ✅ Yes	        Best direct method
    classification_report()	        ✅ Yes	        Summary of all metrics
    Manual formula	                ✅ Yes	        Use when you know precision/recall
    From confusion matrix (manual)	✅ Yes	        More effort, good for learning          
"""
#####---- f1_score() ----####

from sklearn.metrics import f1_score
# Syntax:f1_score(y_true, y_pred, average=None or 'macro' or 'micro' or 'weighted')
# average = 'binary' | 'micro' | 'macro' | 'weighted' | None

# y_true = [1, 0, 1, 1, 0]
# y_pred = [1, 0, 0, 1, 1]
# f1 = f1_score(y_true, y_pred)
# print("f1-score:", f1)


# y_true = [0, 1, 2, 2]
# y_pred = [0, 0, 2, 1]
# print("F1 per class:", f1_score(y_true, y_pred, average=None))      # [0.666, 0.0, 0.666]
# print("F1 macro:", f1_score(y_true, y_pred, average='macro'))       # 0.444
# print("F1 micro:", f1_score(y_true, y_pred, average='micro'))       # 0.5
# print("Micro average:", f1_score(y_true, y_pred, average='weighted'))
# print(f1_score(y_true, y_pred))


#####----- find accuracy,precision,recall,f1-score using classification_report -----#####
"""
What is classification_report()?
        It prints a full table of precision, recall, F1-score, and support for each class.
        It’s super useful when you want a quick summary of your model’s performance across multiple classes.
"""
from sklearn.metrics import classification_report

# y_true = [0, 1, 2, 2]
# y_pred = [0, 2, 2, 1]
#
# print(classification_report(y_true, y_pred))

# # With Class Names
# target_names = ['Class A', 'Class B', 'Class C']
# print(classification_report(y_true, y_pred, target_names=target_names))

# # As Dictionary
# report = classification_report(y_true, y_pred, output_dict=True)
# print(report['weighted avg']['f1-score'])  # Access any value
# report = classification_report(y_true, y_pred, output_dict=False)
# print(report['weighted avg']['f1-score'])

# y_true = [0,1,2,1,2,0]
# y_pred = [2,1,2,1,0,0]
# print(classification_report(y_true, y_pred))

# y_true = [0, 0, 1, 1, 2, 2, 2, 2]
# y_pred = [1, 2, 2, 1, 0, 0, 1, 2]
# print("Micro average:", precision_score(y_true, y_pred, average='micro'))        # 0.5
# print(classification_report(y_true,y_pred))

################################------ confusion matrix -------################################

"""What is a Confusion Matrix?
    A confusion matrix is a summary table that shows how well a classification model’s predictions match the actual classes.
    For multiclass, it becomes an N×N table:
        Rows → actual classes (y_true)
        Columns → predicted classes (y_pred)
        Each cell (i,j) = how many times class i was predicted as class j
"""
from sklearn.metrics import confusion_matrix

# y_true = [0, 1, 2, 2]
# y_pred = [0, 0, 2, 1]b
# cm = confusion_matrix(y_true, y_pred)
# print(cm)
"""
            Predicted 0	    Predicted 1	    Predicted 2
Actual 0	    1 (TP)      	0           	0
Actual 1	    1 (FN)	        0           	0
Actual 2	    0	            1 (FN)	        1 (TP)

Note: more about it in notes
"""

# y_true = [0,1,2,1,2,0]
# y_pred = [2,1,2,1,0,0]
# cm = confusion_matrix(y_true, y_pred)
# print(cm)

# y_true = [0, 0, 1, 1, 2, 2, 2, 2]
# y_pred = [1, 2, 2, 1, 0, 0, 1, 2]
# cm=confusion_matrix(y_true,y_pred)

# print(cm)

################################------ ROC-AUC -------################################

###---you didn't learn this topic
"""
ROC-AUC — one of the most powerful metrics for evaluating binary classifiers.

What is ROC-AUC?
    ROC = Receiver Operating Characteristic curve
    AUC = Area Under the Curve
    It shows how well a classifier separates two classes (e.g., 0 and 1).

What Does ROC Curve Do?
    The ROC curve plots:
        True Positive Rate (TPR) = Recall = TP / (TP + FN)
        False Positive Rate (FPR) = FP / (FP + TN)
        We compute TPR and FPR at various threshold values.

    📉 Example:
    If your model predicts probabilities like:
             y_true = [0, 0, 1, 1]
             y_scores = [0.1, 0.4, 0.35, 0.8]
             As you increase the threshold from 0 → 1:
             More values are predicted as class 0
             TPR and FPR change
             These (FPR, TPR) points are plotted into the ROC curve

AUC (Area Under Curve):
    AUC is the area under the ROC curve
    It tells how good the model is at distinguishing between classes
    AUC Score	Meaning
    1.0	        Perfect classifier
    0.5     	No skill (random)
    < 0.5	    Worse than random (inverted)

"""

# from sklearn.metrics import roc_curve, auc, roc_auc_score
# import matplotlib.pyplot as plt
#
# y_true = [0, 0, 1, 1]
# y_scores = [0.1, 0.4, 0.35, 0.8]
#
# fpr, tpr, thresholds = roc_curve(y_true, y_scores)
# roc_auc = roc_auc_score(y_true, y_scores)

# Plot ROC
# plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
# plt.plot([0, 1], [0, 1], 'k--')  # random line
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title('ROC Curve')
# plt.legend()
# plt.grid()
# plt.show()

"""
Important:
        ROC-AUC needs probabilities, not class labels
        Use .predict_proba() or .decision_function()
        Use only for binary or 1-vs-rest multiclass problems
        Works well even on imbalanced datasets

Summary Table:
    Metric	        Description
    ROC 	    Curve of TPR vs FPR over thresholds
    AUC 	    Area under the ROC curve (score)
    AUC = 1	    Perfect model
    AUC = 0.5	Random guessing
"""
