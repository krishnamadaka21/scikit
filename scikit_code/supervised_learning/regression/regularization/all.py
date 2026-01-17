"""
1. Problem with Linear Regression
    In ordinary linear regression, if we have too many features (or correlated ones), the model can overfit.
    To avoid this, we use regularization → adding a penalty to large coefficients (slopes/weights).

2. Ridge Regression (L2 Regularization)
    Ridge adds a penalty proportional to the square of the coefficients.
    Cost function:
        L2 Regularization (Ridge):
            J(θ) = MSE + λ Σ θj²
    Effect:
        Coefficients shrink, but usually not to zero.
        Keeps all features, just reduces their effect.
        Good when many features contribute a little.
3. Lasso Regression (L1 Regularization)
    Lasso adds a penalty proportional to the absolute value of coefficients.
    Cost function:
        L1 Regularization (Lasso):
            J(θ) = MSE + λ Σ |θj|
    Effect:
        Some coefficients become exactly zero → performs feature selection.
        Useful when only a few features are important.
4. Key Differences

    | Aspect            | Ridge (L2)              | Lasso (L1)                      |
    | ----------------- | ----------------------- | ------------------------------- |
    | Penalty term      | Squares of coefficients | Absolute values of coefficients |
    | Coefficients      | Shrinks, but rarely 0   | Some shrink to exactly 0        |
    | Feature selection | ❌ No                    | ✅ Yes                           |
    | Best when         | Many small effects      | Few strong effects              |

5. Elastic Net (Mix of Both)
    Combines L1 + L2 penalties.
    Useful when data has many correlated features.
    Cost function:
        Elastic Net (L1 + L2):
            J(θ) = MSE + λ1 Σ |θj| + λ2 Σ θj²

In short:
    Ridge → keep all features, reduce their effect.
    Lasso → automatically select important features.
    Elastic Net → balance between both.
"""