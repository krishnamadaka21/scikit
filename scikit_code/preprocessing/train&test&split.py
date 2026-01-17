from sklearn.model_selection import train_test_split
import pandas as pd
# df = pd.read_csv(r"C:\Users\madak\Downloads\500hits.csv")   #because it is looks like excel file and usee .csv extension that's why encoding is required
# df = pd.read_csv(r"C:\Users\madak\Downloads\500hits.csv", encoding = 'latin-1')  #try to make chatgpt 3 and 4 lines
# print(df)
#
# x=df.drop(columns=['PLAYER','HOF']).head()
# y=df['HOF'].head()
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)
# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

# print("x_train:\n", x_train)
# print("\nx_test:\n", x_test)
# print("\ny_train:\n", y_train)
# print("\ny_test:\n", y_test)
# # Sample dataset
# data = {
#     'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eva'],
#     'Age': [25, 30, 35, 40, 45],
#     'Salary': [50000, 60000, 70000, 80000, 90000]
# }
#
# df = pd.DataFrame(data)
#
# # Features (X) and Target (y)
# X = df[['Age']]          # feature
# y = df['Salary']         # target
#
# # Split the data into training and test sets (80% train, 20% test)
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=11)
#
# # Output the results
# print("X_train:\n", X_train)
# print("\nX_test:\n", X_test)
# print("\ny_train:\n", y_train)
# print("\ny_test:\n", y_test)
"""
train_test_split() is a helper function used to split source data into training and testing parts.
Remember: train_test_split() does not train or test any model — it only divides the source data based on parameters like test_size and random_state.
"""
"""
What does this mean?
    train_test_split(X, y, test_size=0.2, random_state=42)
         test_size=0.2
                 Take 20% of the data for testing
                 Take 80% of the data for training
         random_state=42
                The split is done randomly
                But by setting a random_state, you make sure the same random split happens every time
                So yes: it randomly picks 80% for training and 20% for testing from the original data — but in a fixed way
"""
