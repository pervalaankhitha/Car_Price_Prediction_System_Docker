
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from src.data_preprocessing import build_preprocessor


RANDOM_STATE = 42


def get_models():

    models = {
        "LinearRegression": LinearRegression(),

        "KNN": KNeighborsRegressor(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1
        ),

        "SVR": SVR(
            kernel="rbf",
            C=100,
            epsilon=0.1
        ),

        "DecisionTree": DecisionTreeRegressor(
            max_depth=15,
            random_state=RANDOM_STATE
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    }

    return models


def train_models(X_train, y_train):

    models = get_models()

    trained_models = {}

    for model_name, estimator in models.items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor()
                ),
                (
                    "model",
                    estimator
                )
            ]
        )

        pipeline.fit(X_train, y_train)

        trained_models[model_name] = pipeline

        print(f"{model_name} training completed.")

    return trained_models
