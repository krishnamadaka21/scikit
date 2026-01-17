"""
1. Why it’s important

    Machine learning models learn from features.
    Better features → better model performance.
    Poorly designed features → underperforming models even with lots of data.

2. Types of feature engineering

    a) Feature Creation:

        Deriving new features from existing ones.
        Example: From date_of_birth, create age.
        Example: From text, create word_count.

    b) Feature Transformation:

        Changing the scale or representation of features.
        Examples:
            Normalization / Standardization
            Log-transform skewed data
            One-hot encoding categorical variables

    c) Feature Selection:

        Choosing the most important features to reduce noise and improve efficiency.
        Examples:
            Removing correlated features
            Using algorithms like Lasso or tree-based feature importance

    d) Handling Missing Values:

        Imputation or creating a “missing” indicator feature.

    e) Encoding Categorical Variables:

        Converting categories into numbers that models can understand:
            One-hot encoding, label encoding, target encoding.
3. Example

    Suppose you have a dataset for predicting house prices with these columns:
        ['date_built', 'square_feet', 'num_rooms', 'zipcode']
        Feature creation: house_age = current_year - date_built
        Feature transformation: log_square_feet = log(square_feet)
        Feature encoding: zipcode → one-hot encoded
    These steps often make the data more predictive and suitable for a machine learning algorithm.
"""
