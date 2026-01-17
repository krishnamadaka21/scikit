"""
Missing values:
        1.what are missing values
        2.why are missing values a problem
        3.Handle missing values

1.what are mising values
            In real-world datasets, sometimes data is not recorded. This is called a missing value.
            For example:
                "Name": ["Hari", "Chandu", None, "Krishna"]
            Note: None(python) is not similar np.nan(numpy)
                  None may raise issues  while handling missing values in categorical data
2.Why are missing values a problem?
        Machine learning models can't handle missing data directly.
        They may crash, or produce wrong results.
3.Handle Missing Values
        Replace Missing Values (Imputation)
        With SimpleImputer from sklearn.impute
        from sklearn.impute import SimpleImputer
        You choose a strategy for replacing the missing values.
         A. For numerical columns (like Marks):
                Mean: Replace with average
                Median: Middle value (better if outliers exist)
                Most Frequent (Mode): Most common number
                constant
         B. For categorical columns (like Name):
                Use: 'most_frequent' or 'constant'
                Not allowed: 'mean' or 'median' (they are for numbers)
         What is add_indicator=True?
            Add a new column that shows which values were originally missing!
             Why?
                Sometimes, the fact that data is missing is important.
                For example, if someone didn’t report age,
                that could signal something meaningful (like privacy concern or fraud).
"""


import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
data={
    "Name": ["Hari", "Chandu", None, "Krishna", "Hari", None],
    "Marks": [10,30,40, None, 30, None]
}
df=pd.DataFrame(data)
print(df)
# print(df.isna().sum())
# df.dropna(inplace=True)
# print(df)
# df.fillna(0,inplace=True)
# print(df)

####--impute on numerical data

# print(df['Marks'].mean())
# imp=SimpleImputer(strategy='mean')
# df[['Marks']]=imp.fit_transform(df[['Marks']])
# print(df)



# print(df['Marks'].median())
# imp=SimpleImputer(strategy='median')
# df[['Marks']]=imp.fit_transform(df[['Marks']])
# print(df)


# print(df['Marks'].mode())
# imp=SimpleImputer(strategy='most_frequent')
# df[['Marks']]=imp.fit_transform(df[['Marks']])
# print(df)

#
# imp=SimpleImputer(strategy='constant',fill_value=15)
# df[['Marks']]=imp.fit_transform(df[['Marks']])
# print(df)


# imp=SimpleImputer(strategy='constant',fill_value=15,add_indicator=True)
# df[['Marks',"indicator"]]=imp.fit_transform(df[['Marks']])
# print(df)


####--impute on categorical data

# print(df['Name'].mode())
# imp=SimpleImputer(strategy='most_frequent')
# df[['Name']]=imp.fit_transform(df[['Name']])
# print(df)


# df.replace({None:np.nan},inplace=True)  #python None is not similar to np.nan
# print(df['Name'].mode())
# imp=SimpleImputer(strategy='most_frequent')
# df[['Name']]=imp.fit_transform(df[['Name']])
# print(df)


# imp=SimpleImputer(strategy='most_frequent',add_indicator=True)
# df[['Name',"indicator"]]=imp.fit_transform(df[['Name']])
# print(df)

# imp=SimpleImputer(strategy='constant',fill_value='unknown')
# df[['Name']]=imp.fit_transform(df[['Name']])
# print(df)


# df.replace({None:np.nan},inplace=True)   #python None is not fit here use numpy None(np.nan)
# imp=SimpleImputer(strategy='constant',fill_value='unknown',add_indicator=True)
# name_imputed=imp.fit_transform(df[['Name']])
# res_df=pd.DataFrame(name_imputed,columns=['Name','Name_Missing'])
# print(res_df)