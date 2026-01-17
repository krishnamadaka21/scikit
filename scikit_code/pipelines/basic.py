"""
🔹 What is a Pipeline?

    A Pipeline in Machine Learning is a way to connect multiple steps (like preprocessing + training) into one single object — just like a pipeline of water flow.
    Instead of doing:
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        model = RandomForestClassifier()
        model.fit(X_train_scaled, y_train)
    You put both steps in one pipeline:
        pipe = Pipeline([
                    ('scaler', MinMaxScaler()),
                    ('model', RandomForestClassifier())
                        ])
        pipe.fit(X_train, y_train)

🔹 Why do we use Pipelines?

    Because pipelines:
        Prevent data leakage (same transform on train & test)
        Make code cleaner & shorter
        Make GridSearch easier (tune preprocessing + model together)
        Reusable and production-ready

🔹 Basic Skeleton of a Pipeline

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression())
    ])


    You can now do:
        pipe.fit(X_train, y_train)
        pipe.score(X_test, y_test)
        pipe.predict(new_data)

"""
"""
Key Note:
parameters will not be taken like this while using pipelines:
param_grid = [
    {
        "kernel": ["linear"],
        "C": [0.1, 1, 10, 100]   # gamma not needed for linear
    },
    {
        "kernel": ["rbf"],
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.001]
    },
    {
        "kernel": ["poly"],
        "C": [0.1, 1, 10],
        "degree": [2, 3, 4],
        "gamma": ["scale", "auto"]
    }
]

you should take like this:

param_grid = [
    {
        "SVR__kernel": ["linear"],
        "SVR__C": [0.1, 1, 10, 100]
    },
    {
        "SVR__kernel": ["rbf"],
        "SVR__C": [0.1, 1, 10, 100],
        "SVR__gamma": ["scale", "auto", 0.01, 0.001]
    },
    {
        "SVR__kernel": ["poly"],
        "SVR__C": [0.1, 1, 10],
        "SVR__degree": [2, 3, 4],
        "SVR__gamma": ["scale", "auto"]
    }
]

"""
"""
what ever the name you given to model in pipeline it should be prefix of params which are present in params_grid in a formate modelName__parms
example:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("k", SVR())
    ])
    param_grid = [
        "k__kernel": ["linear"],
        "k__C": [0.1, 1, 10, 100]   # gamma not needed for linear
    ]
"""
###-- wrong way
import pandas as pd
from sklearn.svm import SVR
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

data = pd.read_csv(r"C:\Users\madak\Desktop\python_libraries\scikitlearn\learning_with_datasets\regression_based\basic\boston_house\BostonHousing.csv")
data.dropna(inplace=True)

X = data.drop("medv", axis=1)
y = data["medv"]

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("SVR", SVR())
])

param_grid = [
    {
        "kernel": ["linear"],
        "C": [0.1, 1, 10, 100]   # gamma not needed for linear
    },
    {
        "kernel": ["rbf"],
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.001]
    },
    {
        "kernel": ["poly"],
        "C": [0.1, 1, 10],
        "degree": [2, 3, 4],
        "gamma": ["scale", "auto"]
    }
]
kf = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    cv=kf
)

grid.fit(X, y)

print("Best Params:", grid.best_params_)
print("Error:", -grid.best_score_)


####--- correct way
import pandas as pd
from sklearn.svm import SVR
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

data = pd.read_csv(r"C:\Users\madak\Desktop\python_libraries\scikitlearn\learning_with_datasets\regression_based\basic\boston_house\BostonHousing.csv")
data.dropna(inplace=True)

X = data.drop("medv", axis=1)
y = data["medv"]

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("SVR", SVR())
])

param_grid = [
    {
        "SVR__kernel": ["linear"],
        "SVR__C": [0.1, 1, 10, 100]
    },
    {
        "SVR__kernel": ["rbf"],
        "SVR__C": [0.1, 1, 10, 100],
        "SVR__gamma": ["scale", "auto", 0.01, 0.001]
    },
    {
        "SVR__kernel": ["poly"],
        "SVR__C": [0.1, 1, 10],
        "SVR__degree": [2, 3, 4],
        "SVR__gamma": ["scale", "auto"]
    }
]

kf = KFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    cv=kf
)

grid.fit(X, y)

print("Best Params:", grid.best_params_)
print("Error:", -grid.best_score_)