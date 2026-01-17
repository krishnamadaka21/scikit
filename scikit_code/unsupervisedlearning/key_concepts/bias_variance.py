#######################--- Bias
"""
Bias (in ML models):

    Bias refers to the error introduced by approximating a real-world problem (which may be complex) with a simplified model.

    Think of it like this:
        A high bias model makes strong assumptions about the data and may miss important patterns.

        Example:
            A linear regression model trying to predict a curved pattern will likely perform poorly because it assumes the relationship is linear — this is high bias.

    Bias-Variance Tradeoff:

        In ML, we often talk about the bias-variance tradeoff:
            Term	        Meaning	Result
            High Bias	Model is too simple, underfits data	Low training & test accuracy
            Low Bias	Model can learn complex patterns (but might overfit if variance is high)	Can fit data well

In short:
    Bias means how much your model’s prediction is off from the actual value due to wrong assumptions.
"""
#######################--- Variance

"""
Variance (in Machine Learning)
    Variance refers to how much a model's predictions change when it's trained on different subsets of the training data.

In Simple Words:

    Variance measures how sensitive a model is to small changes in the training data.

    If a model has high variance, it means:
        It learns noise in the training data.
        It overfits: performs well on training data, but poorly on unseen/test data.

    Example:
        Imagine training a decision tree on 3 different samples of the same dataset:
        A high variance model will produce very different trees.
        A low variance model will produce similar trees.

Bias vs Variance (Quick Comparison):
    Term	    Meaning	Problem Type	            Result
    Bias	    Error from wrong assumptions	    Underfitting	Model too simple
    Variance	Error from being too sensitive	    Overfitting	Model too complex

Ideal Goal:
    A balance between low bias and low variance – this is called the Bias-Variance Tradeoff.
✅ Summary (in one line):
    Variance = How much your model's output changes when the training data changes    
"""

#######################--- more about Variance
"""
Imagine This:
    You’re learning how to throw darts at a dartboard. 🎯
    You practice 3 times, each time with a slightly different dartboard.

Now observe your throws:

    High Variance:
        One time you hit top-left, next time bottom-right, next time somewhere else.
        👉 Your throws are all over the place — you’re not consistent.
        ➤ This is high variance: your output changes a lot with small changes.

    Low Variance:
        Every time you throw, your darts land close together, even if not on the bullseye.
        👉 Your output is consistent, not jumping around.
        ➤ This is low variance.

    In Machine Learning Terms:
        Let’s say you're training a model on data.
        If the model changes a lot when the training data changes a little, it has high variance.
        If the model stays stable even with different data samples, it has low variance.
"""

"""
Example: Decision Tree
    
    A deep decision tree (many branches):
        Learns every small detail.
        If you give slightly different data, it builds a completely different tree.
        ➤ High Variance (overfits)
    A shallow decision tree (few branches):
        Doesn't change much with new data.
        ➤ Low Variance (but may have high bias)
"""