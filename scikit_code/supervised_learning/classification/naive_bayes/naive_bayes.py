"""
Naive Bayes

1.Mandatory Topics:
    What is Naive Bayes
        A probabilistic classifier based on Bayes’ Theorem
        Assumes independence between features (this is the “naive” part)

2.Bayes’ Theorem

            p(A|B)=(P(B|A).P(A))/P(B)
        Used to compute the probability of a class given feature values

3.Types of Naive Bayes
    Gaussian NB: For continuous data (assumes normal distribution)
    Multinomial NB: For count data (e.g., text data, word counts)
    Bernoulli NB: For binary/boolean features (e.g., presence/absence of a word)

4.Where it Works Well
    Text classification (spam detection, sentiment analysis)
    When features are mostly independent

5.Advantages & Disadvantages
    ✅ Fast, works well with high-dimensional data
    ❌ Assumption of independence often unrealistic

6.Log Probability
    Naive Bayes usually works in log-space to avoid numerical underflow

7.Laplace Smoothing
    Helps avoid zero probability when a word/feature never appears in training data for a class

*Code to Practice:
Use:
    GaussianNB from sklearn.naive_bayes
    MultinomialNB (for text/count)
    BernoulliNB (binary features)
Apply .fit(), .predict(), .predict_proba()

"""


# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.naive_bayes import CategoricalNB
#
# # Step 1: Create the dataset
# data = {
#     'Color':  ['Red', 'Red', 'Yellow', 'Yellow', 'Orange', 'Orange', 'Yellow', 'Red', 'Orange'],
#     'Size':   ['Small', 'Medium', 'Medium', 'Large', 'Medium', 'Small', 'Small', 'Small', 'Large'],
#     'Shape':  ['Round', 'Round', 'Long', 'Long', 'Round', 'Round', 'Long', 'Round', 'Round'],
#     'Fruit':  ['Apple', 'Apple', 'Banana', 'Banana', 'Orange', 'Orange', 'Banana', 'Apple', 'Orange']
# }
#
# df = pd.DataFrame(data)
#
# # Step 2: Encode categorical features
# le_color = LabelEncoder()
# le_size = LabelEncoder()
# le_shape = LabelEncoder()
# le_fruit = LabelEncoder()
#
# df['Color'] = le_color.fit_transform(df['Color'])   # Red=2, Yellow=3, Orange=1 (example)
# df['Size'] = le_size.fit_transform(df['Size'])      # Small=2, Medium=1, Large=0
# df['Shape'] = le_shape.fit_transform(df['Shape'])   # Round=1, Long=0
# df['Fruit'] = le_fruit.fit_transform(df['Fruit'])   # Apple=0, Banana=1, Orange=2
#
# # Step 3: Separate features and target
# X = df[['Color', 'Size', 'Shape']]
# y = df['Fruit']
#
# # Step 4: Train the Naive Bayes model
# model = CategoricalNB()
# model.fit(X, y)
#
# # Step 5: Predict for new input
# # Test input: Color=Yellow, Size=Small, Shape=Round
# test = [[le_color.transform(['Yellow'])[0],
#          le_size.transform(['Small'])[0],
#          le_shape.transform(['Round'])[0]]]
#
# predicted = model.predict(test)
# predicted_fruit = le_fruit.inverse_transform(predicted)
#
# print("Predicted Fruit:", predicted_fruit[0])



# import pandas as pd
# from sklearn.naive_bayes import CategoricalNB
# from sklearn.preprocessing import LabelEncoder
#
# # Sample dataset
# data = pd.DataFrame({
#     'Taste': ['Sweet', 'Sweet', 'Sour', 'Sweet'],
#     'Color': ['Red', 'Yellow', 'Green', 'Orange'],
#     'Size': ['Small', 'Medium', 'Small', 'Medium'],
#     'Texture': ['Smooth', 'Soft', 'Rough', 'Juicy'],
#     'Fruit': ['Apple', 'Banana', 'Lime', 'Orange']
# })
#
# # Encode categorical features
# le = LabelEncoder()
# for column in data.columns:
#     data[column] = le.fit_transform(data[column])
#
# X = data[['Taste', 'Color', 'Size', 'Texture']]
# y = data['Fruit']
#
# # Train model
# model = CategoricalNB()
# model.fit(X, y)
#
# # Predict a new fruit
# new_sample = [[le.transform(['Sweet'])[0],
#                le.transform(['Red'])[0],
#                le.transform(['Small'])[0],
#                le.transform(['Smooth'])[0]]]
#
# pred = model.predict(new_sample)
# print("Predicted fruit:", le.inverse_transform(pred))
#
# import pandas as pd
# from sklearn.naive_bayes import CategoricalNB
# from sklearn.preprocessing import LabelEncoder



# # Sample dataset
# data = pd.DataFrame({
#     'Taste': ['Sweet', 'Sweet', 'Sour', 'Sweet'],
#     'Color': ['Red', 'Yellow', 'Green', 'Orange'],
#     'Size': ['Small', 'Medium', 'Small', 'Medium'],
#     'Texture': ['Smooth', 'Soft', 'Rough', 'Juicy'],
#     'Fruit': ['Apple', 'Banana', 'Lime', 'Orange']
# })
#
# # Use separate encoders for each column
# encoders = {}
# for column in data.columns:
#     le = LabelEncoder()
#     data[column] = le.fit_transform(data[column])
#     encoders[column] = le  # Save the encoder
#
# # Train model
# X = data[['Taste', 'Color', 'Size', 'Texture']]
# y = data['Fruit']
# model = CategoricalNB()
# model.fit(X, y)
#
# # Encode a new input using the correct encoders
# new_sample = [[
#     encoders['Taste'].transform(['Sweet'])[0],
#     encoders['Color'].transform(['Red'])[0],
#     encoders['Size'].transform(['Small'])[0],
#     encoders['Texture'].transform(['Smooth'])[0]
# ]]
#
# # Predict
# pred = model.predict(new_sample)
# print("Predicted fruit:", encoders['Fruit'].inverse_transform(pred)[0])


