"""
🌳 1. Bagging (Bootstrap Aggregating)

    Idea: Reduce variance by averaging many models.
    How it works:
        Take random samples (with replacement = bootstrap) from the training data.
        Train a base learner (usually a decision tree) on each sample.
        Aggregate predictions:
            Classification → majority voting.
            Regression → average.
    ✅ Good for: High-variance, unstable models (like decision trees).
    ❌ Not good for: Very biased models (like linear regression).
    Famous example: Random Forest (bagging + randomness in feature selection).

🚀 2. Boosting

    Idea: Reduce bias by combining weak learners sequentially.
    How it works:
        Train a weak learner (e.g., shallow tree).
        Focus more on the samples that were misclassified (increase their weight).
        Train the next learner to fix those mistakes.
        Combine learners with weighted voting.

    ✅ Good for: Improving weak learners step by step.
    ❌ Bad for: Very noisy data (can overfit).

    Famous examples:
        AdaBoost → reweights misclassified points.
        Gradient Boosting → learns from residual errors.
        XGBoost, LightGBM, CatBoost → efficient, scalable implementations.

    🔑 Differences Between Bagging & Boosting

        Feature	            Bagging 🛡️	            Boosting ⚡
        Training style	    Parallel	            Sequential
        Goal	            Reduce variance	        Reduce bias
        Weak learner	    Usually deep trees	    Usually shallow trees
        Aggregation	        Simple average/vote	    Weighted sum/vote
        Overfitting	        Less prone	            More prone (but stronger learners)
📌 3. Related Concepts

    Stacking (Stacked Generalization)
    Combine predictions of multiple different models (e.g., SVM + Random Forest + NN) using a meta-learner.
    Bagging vs Random Subspace
    Bagging = sample rows (data points).
    Random Subspace = sample columns (features).
    Random Forest = both together.
    Gradient Boosting vs AdaBoost
        AdaBoost adjusts weights of misclassified samples.
        Gradient Boosting fits next learner on residual errors.

✅ In FAANG context (interviews + real work):
    Be very clear about variance vs bias tradeoff.
    Know Random Forest (bagging) and XGBoost (boosting).
    Be able to write the difference table quickly.
    If asked coding: sklearn has all (BaggingClassifier, RandomForest, AdaBoostClassifier, GradientBoosting).
"""