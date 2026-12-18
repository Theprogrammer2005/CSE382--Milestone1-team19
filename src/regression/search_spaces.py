# Settings to try for each model. Optimization metric: RMSE (lower is better).
# "model__" means "a setting of the model step inside the pipeline".

SEARCH_SPACES = {
    "linear": {          # tuned version of linear = Ridge regression
        "model__alpha": [0.1, 1, 10, 100, 300],
    },
    "random_forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [10, 20, 30, None],
        "model__min_samples_leaf": [1, 2, 5],
    },
    "xgboost": {
        "model__n_estimators": [200, 400, 600],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_depth": [4, 6, 8, 10],
        "model__subsample": [0.7, 0.85, 1.0],
    },
}

N_ITER = {"linear": 5, "random_forest": 15, "xgboost": 20}