from sklearn.linear_model import LinearRegression
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
d={
    "areas":[2600,3000,3200,3600,4000],
    "bedrooms":[3,4,3,3,5],
    "age":[20,15,18,30,8],
    "prices":[550000,565000,610000,595000,760000]
}
df=pd.DataFrame(d)
# print(df)
model=LinearRegression()
model.fit(df[["areas","bedrooms","age"]],df[["prices"]])
slopes=model.coef_
# print(slopes)
intercept=model.intercept_
pred=model.predict([[3000,4,40]])
expect=slopes[0][0]*3000+slopes[0][1]*4+slopes[0][2]*40+intercept[0]
print(pred,expect)
