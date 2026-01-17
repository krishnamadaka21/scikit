"""
go and understand make_column_transformer and then start this page
make_column_transformer concept in make&column&transformer.py
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_transformer


##scaling and encoding of data without ColumnTransformer
data = {
    'age': [25, 32, 47],
    'salary': [50000, 60000, 70000],
    'gender': ['male', 'female', 'female'],
    'city': ['delhi', 'mumbai', 'delhi'],
    'rank': [1, 2, 1]
}
df=pd.DataFrame(data)

##scaling
Scaler=StandardScaler()
# print(df[['age','salary']])
df1=pd.DataFrame(df[['age','salary']])
standardized_data=Scaler.fit_transform(df1)
# print(standardized_data)
# print(Scaler.get_feature_names_out())
standardized_dataframe=pd.DataFrame(standardized_data,columns=Scaler.get_feature_names_out())
# print(standardized_dataframe)

##encoding
# ohe=OneHotEncoder(sparse_output=False)
# df2=pd.DataFrame(df[['gender','city']])
# print(df2)
# encoded_ohe=ohe.fit_transform(df2)
# print(encoded_ohe)
# encoded_dataframe=pd.DataFrame(encoded_ohe,columns=ohe.get_feature_names_out(['gender','city']))
# print(encoded_dataframe)

# ##final dataframe
# transform_data=pd.concat((df,standardized_dataframe,encoded_dataframe),axis=1)
# print(transform_data)


# #scaling and encoding using ColumnTransformer
# ct=ColumnTransformer(
#     transformers=[
#         ('scaling',StandardScaler(),['age','salary']),
#         ('encoding',OneHotEncoder(sparse_output=False),['gender','city'])
#     ]
# )
# transform_ct=ct.fit_transform(df)
# print(transform_ct)

# fitted_scaling=ct.transformers_[0][1]
# scal_col=fitted_scaling.get_feature_names_out()
#
# fitted_ohe=ct.transformers_[1][1]
# ohe_col=fitted_ohe.get_feature_names_out()
#
# transform_df=pd.DataFrame(transform_ct,columns=np.concatenate((scal_col,ohe_col)))
# # print(transform_df)
#
# final_df=pd.concat((df,transform_df),axis=1)
# print(final_df)



##direct pandas output after transform
# ct=ColumnTransformer(
#     transformers=[
#         ('scaling',StandardScaler(),['age','salary']),
#         ('encoding',OneHotEncoder(sparse_output=False),['gender','city'])
#     ],
#
# )

# ct.set_output(transform='pandas')
# transform_ct=ct.fit_transform(df)
# print(transform_ct)
#
# final_df=pd.concat((df,transform_ct),axis=1)
# print(final_df)


##transformation using column indices DataFrame
# ct=ColumnTransformer(
#     transformers=[
#         ('scaling',StandardScaler(),[0,1]),
#         ('encoding',OneHotEncoder(sparse_output=False),[2,3])
#     ],
#
# )
#
# ct.set_output(transform='pandas')
# transform_ct=ct.fit_transform(df)
# print(transform_ct)

# final_df=pd.concat((df,transform_ct),axis=1)
# print(final_df)



#one of the transformer is passthrough
# ct=make_column_transformer(
#         (StandardScaler(),[0,1]),
#         ('passthrough',[2,3])
# )
#
# ct.set_output(transform='pandas')
# transform_ct=ct.fit_transform(df)
# # print(transform_ct)
#
# final_df=pd.concat((df,transform_ct),axis=1)
# print(final_df)





##  remainder concept
"""
The remainder parameter controls what happens to the columns that are NOT explicitly mentioned in the ColumnTransformer.
Options for remainder
        Value       	    Meaning
        'drop' (default)	    Drops the unlisted columns (not transformed, not included in output)
        'passthrough'	        Keeps unlisted columns unchanged and passes them into the output
        Transformer object	    Apply a custom transformer (e.g., StandardScaler()) to all remaining columns

When to use remainder='passthrough'?
    Use it when:
        You want to keep all features in the final dataset
        But you don’t need to transform some of them
When to use remainder=StandardScaler()  
    Use it when:
        You want to get scaled All remaining columns 
"""

##remainder=passthrough
# ct=ColumnTransformer(
#     transformers=[
#         ('scaling',StandardScaler(),['age','salary']),
#         ('encoding',OneHotEncoder(sparse_output=False),['gender','city'])
#     ],
#     remainder="passthrough"
# )
# transform_ct=ct.fit_transform(df)
# # print(transform_ct)
#
# fitted_scaling=ct.transformers_[0][1]
# scal_col=fitted_scaling.get_feature_names_out()
#
# fitted_ohe=ct.transformers_[1][1]
# ohe_col=fitted_ohe.get_feature_names_out()
#
# transform_df=pd.DataFrame(transform_ct,columns=np.concatenate((scal_col,ohe_col,['rank'])))
# # print(transform_df)
#
# final_df=pd.concat((df,transform_df),axis=1)
# print(final_df)


##reminder=StandardScaler()

# ct=ColumnTransformer(
#     transformers=[
#         ('encoding',OneHotEncoder(sparse_output=False),['gender','city'])
#     ],
#     remainder=StandardScaler()
# )
# transform_ct=ct.fit_transform(df)
# # print(transform_ct)
#
# fitted_scaling=ct.transformers_[1][1]
# scal_col=fitted_scaling.get_feature_names_out()
#
# fitted_ohe=ct.transformers_[0][1]
# ohe_col=fitted_ohe.get_feature_names_out()
#
# transform_df=pd.DataFrame(transform_ct,columns=np.concatenate((scal_col,ohe_col)))
# # print(transform_df)
#
# final_df=pd.concat((df,transform_df),axis=1)
# print(final_df)


"""
Difference between make_column_transformer and ColumnTransformer
    Feature         	    ColumnTransformer                       	                            make_column_transformer
        What it is  	        A full class (you customize everything)                             	A helper function (simplifies code)
        Custom names	        You must give names manually(otherwise it raises an error )	            Names are auto-generated(if you provide it raises an error)
        Flexibility	            More flexible and powerful	                                            Faster and cleaner for simple use cases
        Named access            easy,because manually given 	                                        harder to access,because Names are auto-generated
        Ideal for pipelines	    for Complex pipelines	                                                for Simple pipelines
"""




