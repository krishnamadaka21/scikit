"""
What is make_column_transformer?
    make_column_transformer is a helper function in scikit-learn that lets you apply different transformations to specific columns of your dataset at the same time.
Why It's Needed
    Real-world datasets often contain:
            Numerical features → Need scaling
            Categorical features → Need encoding
    Applying a single transformation to the entire DataFrame would break or make no sense.
    make_column_transformer allows clean, parallel processing of the right transformation to the right column.
Syntax:
make_column_transformer(
    (transformer1, [columns_for_1]),
    (transformer2, [columns_for_2]),
    ...
)

Parameters

    Parameter	        Description
     transformer	Any scikit-learn transformer (e.g., StandardScaler, OneHotEncoder, SimpleImputer)
     columns	    List of column names or indices you want that transformer to be applied to

useful in pipelines
"""

import pandas as pd
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder

#basic code

data = pd.DataFrame({
    'age': [25, 32, 47],
    'city': ['Delhi', 'Mumbai', 'Chennai']
})
print(data)

# ct=make_column_transformer(
#     (StandardScaler(),['age']),
#     (OneHotEncoder(),['city'])
# )
# transformed=ct.fit_transform(data)
# print(transformed)
# print(ct.transformers_)   #array
# print(ct.named_transformers_)# dictionary
# print(ct.transformers_[1][1])
# print(ct.named_transformers_['onehotencoder'])

"""
How It Works Internally
  ct.transformers_
    is a list of tuples:
      [('standardscaler', StandardScaler(), ['age']),
        ('onehotencoder', OneHotEncoder(), ['city'])]
  ct.named_transformers_  
    is a dictionary:
      {'standardscaler': StandardScaler(), 'onehotencoder': OneHotEncoder()}    
  Access fitted transformers using:
        By name: ct.named_transformers_['onehotencoder'] 
        By index: ct.transformers_[1][1]


"""

# Scaler=StandardScaler()
# ohe=OneHotEncoder(sparse_output=False)
# ct=make_column_transformer(
#     (Scaler,['age']),
#     (ohe,['city'])
# )
# transformed=ct.fit_transform(data)

# print(transformed)
# print(ohe.get_feature_names_out(['city'])) # this will raise an error
# transformed_dataframe=pd.DataFrame(transformed,columns=['ss']+ohe.get_feature_names_out(['city'])) # this will raise an error

# fitted_ohe=ct.transformers_[1][1]
# print(fitted_ohe)
# c_names=fitted_ohe.get_feature_names_out(['city'])
# print(c_names)
# std=np.array(['std_age'])
# print(std)
# cols=np.concatenate((std,c_names))
# transformed_dataframe=pd.DataFrame(transformed,columns=cols)
# print(transformed_dataframe)
