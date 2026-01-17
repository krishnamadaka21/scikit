"""
encoding:
        1.What is Encoding in ML?
        2.Why is Encoding Needed?
        3.Types of Encoding
1.What is Encoding in ML?
        Encoding is the process of converting categorical (text) data into numerical data,
        so that machine learning models can understand and use it.
2.Why is Encoding Needed?
        ML models don’t understand text like 'Red', 'Male', or 'Small'.
        They need numbers like 0, 1, or 2 to process data.
        For example:
            Gender
            Male
            Female
        Needs to become:
            Gender
            1
            0
3.Types of Encoding
    LabelEncoder
    OneHotEncoder
    OrdinalEncoder
    (Bonus) Target/Mean Encoding (used in advanced models)


"""

"""
LabelEncoder:
    What It Does:
         Assigns a unique number to each category.
         Works on 1 column.
         Follows alphabetical order by default.
     Use When:
         Your column has only 2 categories (like 'Male', 'Female')
         You want a quick numerical conversion
         Be cautious with models that think 2 > 1 > 0 has meaning     
"""
# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# data={'colors':['red','green','blue','yellow','green','red']}
# df=pd.DataFrame(data)
# le=LabelEncoder()
# df['color_label']=le.fit_transform(df['colors'])
# print(df)

"""
OneHotEncoder:
    What It Does:
        Creates a new column for each category
        Each row has 1 for the matching category, and 0 for others  
        Solves the "fake order" problem of Label Encoding
    Use When:
        Data has no natural order
        Categories are nominal (e.g., color, city, brand)
        Be careful: if there are too many categories, it creates many columns    
"""
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

##output with sparse_output=True
# data={'colors':['red','green','blue','yellow','green','red']}
# df=pd.DataFrame(data)
# print(df)
# ohe=OneHotEncoder()
# encoded=ohe.fit_transform(df[['colors']])
# print(encoded)

##output with sparse_output=False i.e output is dense
# data={'colors':['red','green','blue','yellow','green','red']}
# df=pd.DataFrame(data)
# print(df)
# ohe=OneHotEncoder(sparse_output=False)
# encoded=ohe.fit_transform(df[['colors']])
# print(encoded)

##custom columns names
# data={'colors':['red','green','blue','yellow','green','red']}
# df=pd.DataFrame(data)
# print(df)
# ohe=OneHotEncoder(sparse_output=False)
# encoded=ohe.fit_transform(df[['colors']])
# print(encoded)
# encoded_df=pd.DataFrame(encoded,columns=['la_blue','la_green','la_red','la_yellow'])
# # print(encoded_df)
# final = pd.concat([df, encoded_df], axis=1)
# print(final)
#
#
# ##columns names internally created
# data={'colors':['red','green','blue','yellow','green','red']}
# df=pd.DataFrame(data)
# print(df)
# ohe=OneHotEncoder(sparse_output=False)
# encoded=ohe.fit_transform(df[['colors']])
# print(encoded)
# encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(['colors']))
# # print(encoded_df)
# final = pd.concat([df, encoded_df], axis=1)
# print(final)
#
#
#
# data={'colors':['low','medium','high']}
# df=pd.DataFrame(data)
# print(df)
# ohe=OneHotEncoder()
# encoded=ohe.fit_transform(df[['colors']])
# print(encoded)
# encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(['colors']))
# # print(encoded_df)
# final = pd.concat([df, encoded_df], axis=1)
# print(final)


"""
OrdinalEncoder:
    What It Does:
        Assigns numbers to categories based on a given or default order
        Default is alphabetical
        You can set your own custom order
    Use When:
        Data has natural order (e.g., Small < Medium < Large, Low < High)
        Helps model understand ranking

"""
# import pandas as pd
# from sklearn.preprocessing import OrdinalEncoder
# ## un ordinal data
# data={'colors':['red','green','blue','yellow','green','red']}
# df=pd.DataFrame(data)
# oe=OrdinalEncoder()
# df['color_label']=oe.fit_transform(df[['colors']])
# print(df)

##ordinal data
# data={'size':['small','large','medium']}
# df=pd.DataFrame(data)
# oe=OrdinalEncoder()
# df['size_label']=oe.fit_transform(df[['size']])
# print(df)

##ordinal data with specified order
# data={'size':['small','large','medium']}
# df=pd.DataFrame(data)
# size_order=[['small','medium','large']]
# oe=OrdinalEncoder(categories=size_order)
# df['size_label']=oe.fit_transform(df[['size']])
# print(df)


"""
Summary Table
    Encoder	               Output Type	    Best Use	                        Alphabetical Order?
        Label Encoding	    Single column	 Binary or simple categories        	✅ Yes
        One Hot Encoding	Many columns	 No order in categories             	✅ Yes
        Ordinal Encoding	Single column	 Ordered categories	                    ✅ (or custom)
        Target Encoding 	Single column	 High-cardinality, tree models	        ❌ (based on target)
"""