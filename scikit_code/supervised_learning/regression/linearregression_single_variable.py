"""
1. What it is
    Linear regression is like drawing the best straight line through a bunch of points on a graph so that it can predict future values.

2. The idea
    You have some input x and output y.
    You believe y changes in a straight-line way with x.
    The line equation is:
                    y=mx+b
                m = slope (how steep the line is)
                b = intercept (where the line hits the y-axis)
3. How the line is found
    We choose  m and b so that:
        The line is as close as possible to all data points.
        "Closeness" is measured by cost function:
                Cost=average of (Ypredicted −Yactual)2
    We minimize this cost — smaller cost means a better fit.
4. How we minimize cost
    Method 1: Use a formula (called the Normal Equation) — direct calculation.
    Method 2: Use Gradient Descent — start with random 𝑚,𝑏
    m,b, adjust step-by-step until cost is smallest.
5. Why we use it
    To predict continuous values (price, temperature, height, etc.)
    To understand how variables are related (e.g., “If study hours go up, how does score change?”)
"""
from sklearn.linear_model import LinearRegression
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
d={
    "areas":[2600,3000,3200,3600,4000],
    "prices":[550000,565000,610000,680000,785000]
}
df=pd.DataFrame(d)
# print(df)
model=LinearRegression()
model.fit(df[["areas"]],df[["prices"]])
slope=model.coef_
intercept=model.intercept_
print(slope,intercept)
k=np.array([[1000],[2000],[3000],[3500],[4000],[5000]])
pred=model.predict(k)
print(pred)
print(slope*k+intercept) #prediction and this gives same output because internally prediction follows this one
plt.scatter(df["areas"],df["prices"])
plt.plot(k,pred)
plt.show()


#finding best slope and constant
import numpy as np

# Example data
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

# Initialize
w = 0
b = 0
alpha = 0.01
n = len(x)

for i in range(10000):
    y_pred = w * x + b

    # Gradients (y_pred - y)
    dw = (2 / n) * np.sum((y_pred - y) * x)
    db = (2 / n) * np.sum(y_pred - y)

    # Update
    w = w - alpha * dw
    b = b - alpha * db

    # Stop if cost change is negligible
    cost = np.mean((y_pred - y) ** 2)
    if cost < 1e-10:
        break

print(f"Best slope (w): {w}")
print(f"Best intercept (b): {b}")

"""
What parameters does LinearRegression have?

    LinearRegression(fit_intercept=True, copy_X=True, n_jobs=None, positive=False)
    Only fit_intercept and positive sometimes change results:

    Parameter	        Meaning	                    Common Use
    fit_intercept	whether to add bias term	keep True if data not centered
    positive	    forces all coefficients ≥ 0	used in some physical/economic constraints
    n_jobs	        parallelization	            optional for spee
"""

"""
best params:
param_grid = {
    "fit_intercept": [True, False],
    "positive": [True, False]
}

"""
