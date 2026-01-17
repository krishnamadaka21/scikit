"""
Here is a clean checklist for scaling & encoding need for each model:

✅ Classification Models
    Model	            Needs Scaling?	Needs Encoding for categorical? 	Notes
    KNN	                ✅ Yes           	✅ Yes	                    Distance-based → must scale
    SVM             	✅ Yes	            ✅ Yes	                    Margin-based → scaling affects boundary
    Logistic Regression	✅ Yes	            ✅ Yes                   	Gradient-based → scaling improves convergence
    Naive Bayes     	❌ No (usually)	    ✅ Yes                   	Based on probabilities; scaling not required
    Decision Tree	    ❌ No	            ✅ Yes                     	Tree splits are unaffected by feature scale
    Random Forest	    ❌ No	            ✅ Yes                   	Ensemble of trees
    Gradient Boosting	❌ No	            ✅ Yes                   	Tree-based boosting does not need scaling
    XGBoost         	❌ No (for trees)	✅ Yes                   	Scaling only needed if using linear booster

✅ Regression Models
    Model	                    Needs Scaling?	Needs Encoding?	    Notes
    Linear Regression       	✅ Yes	        ✅ Yes	            Feature scale affects weights
    Polynomial Regression	    ✅ Yes       	✅ Yes           	Polynomials explode without scaling
    Lasso Regression	        ✅ Yes       	✅ Yes           	L1 penalty needs scale normalization
    Ridge Regression	        ✅ Yes       	✅ Yes           	L2 penalty needs scale normalization
    Elastic Net	                ✅ Yes       	✅ Yes           	Hybrid penalty needs scaling

✅ Summary Rules

    Need Scaling:
        Distance-based (KNN)
        Margin-based (SVM)
        Gradient-based (Logistic, Linear, Lasso, Ridge, ElasticNet)
        Polynomial features (always scale)

    Do NOT Need Scaling:
        Tree-based models (Decision Tree, Random Forest, Gradient Boosting, XGBoost trees)
"""