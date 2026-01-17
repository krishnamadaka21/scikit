"""
✅ What is a Dataset?
    A dataset is a table of data. It has:
            Rows = each data point (also called samples or observations)
            Columns = features (the things we measure)
            Sometimes an extra column = label or target (what we want to predict)

🗂️ Common Dataset Formats You’ll See
Format	    Example File Name	         How to Load it
.csv	       students.csv	            Using pandas.read_csv()
.xlsx	       marks.xlsx	            Using pandas.read_excel()
Built-in	   iris, digits dataset 	Scikit-learn's load_*()
"""

# Example 1:Load EXCEL file

# import pandas as pd
# data=pd.read_excel(r"C:\Users\madak\Downloads\students_updated.xlsx",engine='openpyxl')
# print(data)
# df=pd.DataFrame(data)
# print(df)

# Example 2:Load CSV file

# import pandas as pd
# data=pd.read_csv(r"C:\Users\madak\Downloads\students_updated.csv")
# print(data)
# df=pd.DataFrame(data)
# print(df)

# Example 3: Load Built-in Dataset (Iris)

from sklearn.datasets import load_iris
"""
🌸 What is the Iris dataset?
    It contains 150 flower samples from 3 species:
        Setosa
        Versicolor
        Virginica
    Each sample has 4 features:
        sepal length
        sepal width
        petal length
        petal width        
A sample row from Iris dataset:
        Sepal Length	Sepal Width 	Petal Length	Petal Width
            5.1         	3.5	            1.4	            0.2

        We can think of this as a point in 4D:
                    (5.1, 3.5, 1.4, 0.2)  
Why is it used?
    Great for learning classification algorithms
    Easy to visualize (only 4 features)
    Often used to practice KNN, Logistic Regression, SVM, Decision Trees, etc.                          
"""
import pandas as pd
# iris=load_iris()
# print(iris)
# print(iris.data)
# print(iris.feature_names)
# print(iris.target)
# print(iris.target_names)
# print(iris.target.size)
# df=pd.DataFrame(iris.data,columns=iris.feature_names)
# print(df)
# df['target']=iris.target
# df['target_names']=iris.target_names[iris.target]
# print(df)
# print(df.head())

# Example 4: Load Built-in Dataset (digits)

# from sklearn.datasets import load_digits
# import pandas as pd
# digits=load_digits()
# # print(digits)
# # print(digits.data)
# # print(digits.feature_names)
# # print(digits.target)
# print(digits.target.size)
# df=pd.DataFrame(digits.data,columns=digits.feature_names)
# print(df)
# df['target']=digits.target
# print(df)
# # print(df.head())