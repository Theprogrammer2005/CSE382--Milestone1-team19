"""PLACEHOLDER models so the CLI and Streamlit app can be tested before the
tuned models exist. They reuse the team's features, cleaning, split and
preprocessor, with plain Linear / Logistic Regression.

Saved as artifacts/{regression,classification}/demo.joblib - never 'selected'.
"""
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import load_config
from src.data.splitter import get_test_data, get_train_data
from src.features.selection import get_features, get_target
from src.inference.artifacts import save_artifact
from src.preprocessing.pipelines import build_supervised_preprocessor


def build_demo_models(df):
    cfg = load_config()
    saved = []
    for task, model in [("regression", LinearRegression()),
                        ("classification", LogisticRegression(max_iter=2000,
                                                              random_state=cfg["seed"]))]:
        numeric, categorical = get_features(task)
        train, test = get_train_data(df, task), get_test_data(df, task)
        X, y = train[numeric + categorical], train[get_target(task)]
        pipe = Pipeline([("prep", build_supervised_preprocessor(numeric, categorical)),
                         ("model", model)]).fit(X, y)
        score = pipe.score(test[numeric + categorical], test[get_target(task)])
        key = "test_r2" if task == "regression" else "test_accuracy"
        target = save_artifact(pipe, task, "demo", X_train=X,
                               model_name="DEMO placeholder (%s, not tuned)" % type(model).__name__,
                               metrics={key: round(float(score), 4)})
        saved.append((target, key, score))
    return saved
