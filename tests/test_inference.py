"""Tests for saving/loading models and predicting one booking (application part).

Uses small synthetic data and a temporary artifacts folder, so real models are never touched.
"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.inference import artifacts, predict


@pytest.fixture(autouse=True)
def temp_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("CSE382_ARTIFACTS", str(tmp_path))
    return tmp_path


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({
        "LeadTime": rng.integers(0, 300, n),
        "Adults": rng.integers(1, 4, n),
        "MarketSegment": rng.choice(["Online TA", "Groups", "Direct"], n),
        "Agent": rng.choice(["9", "14", None], n),
    })
    y_reg = 50 + 0.2 * X["LeadTime"] + 10 * X["Adults"] + rng.normal(0, 5, n)
    y_clf = (X["LeadTime"] > 150).astype(int)
    return X, y_reg, y_clf


def make_pipe(model):
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", StandardScaler(), ["LeadTime", "Adults"]),
                             ("cat", cat, ["MarketSegment", "Agent"])])
    return Pipeline([("pre", pre), ("model", model)])


def test_schema_types(data):
    X, _, _ = data
    schema = {f["name"]: f for f in artifacts.build_input_schema(X)}
    assert schema["LeadTime"]["type"] == "integer"
    assert schema["MarketSegment"]["type"] == "categorical"
    assert schema["Agent"]["allows_missing"] is True
    assert schema["MarketSegment"]["allows_missing"] is False


def test_save_load_roundtrip(data):
    X, y, _ = data
    pipe = make_pipe(LinearRegression()).fit(X, y)
    artifacts.save_artifact(pipe, "regression", "selected", X_train=X,
                            model_name="Linear", metrics={"test_rmse": np.float64(5.1)})
    loaded, meta = artifacts.load_artifact("regression")
    assert meta["model_name"] == "Linear"
    assert meta["metrics"]["test_rmse"] == pytest.approx(5.1)
    np.testing.assert_allclose(loaded.predict(X), pipe.predict(X))
    assert artifacts.list_artifacts()["regression"] == ["selected"]


def test_missing_model_message():
    with pytest.raises(FileNotFoundError, match="demo-models"):
        artifacts.load_artifact("classification")


def test_predict_matches_pipeline(data):
    X, y, _ = data
    pipe = make_pipe(LinearRegression()).fit(X, y)
    artifacts.save_artifact(pipe, "regression", "selected", X_train=X)
    booking = {"LeadTime": 100, "Adults": 2, "MarketSegment": "Groups", "Agent": "9"}
    out = predict.predict("regression", booking)
    assert out["prediction"] == pytest.approx(pipe.predict(pd.DataFrame([booking]))[0])
    assert out["warnings"] == []


def test_missing_category_becomes_nan(data):
    X, _, y = data
    pipe = make_pipe(LogisticRegression()).fit(X, y)
    artifacts.save_artifact(pipe, "classification", "selected", X_train=X)
    out = predict.predict("classification", {"LeadTime": 290, "Agent": predict.MISSING})
    assert pd.isna(out["input"]["Agent"])
    assert out["warnings"] == []
    assert out["prediction"] == int(out["probability"] >= 0.5)


def test_unknown_values_warn_not_crash(data):
    X, y, _ = data
    artifacts.save_artifact(make_pipe(LinearRegression()).fit(X, y), "regression", "selected", X_train=X)
    out = predict.predict("regression", {"LeadTime": 5000, "MarketSegment": "Aviation"})
    assert len(out["warnings"]) == 2


def test_day_of_week_is_derived():
    schema = [
        {"name": "ArrivalDateYear", "type": "integer", "min": 2015, "max": 2017, "default": 2016},
        {"name": "ArrivalDateMonth", "type": "categorical", "options": ["August"], "default": "August"},
        {"name": "ArrivalDateDayOfMonth", "type": "integer", "min": 1, "max": 31, "default": 15},
        {"name": "ArrivalDayOfWeek", "type": "integer", "min": 0, "max": 6, "default": 3},
    ]
    assert "ArrivalDayOfWeek" not in [f["name"] for f in predict.input_fields(schema)]
    row = predict.build_row(schema, {"ArrivalDateYear": 2016, "ArrivalDateMonth": "August",
                                     "ArrivalDateDayOfMonth": 1})
    assert row["ArrivalDayOfWeek"].iloc[0] == 0  # 1 Aug 2016 was a Monday


def test_read_input_json_string_and_file(tmp_path):
    booking = {"LeadTime": 10}
    assert predict.read_input(json.dumps(booking)) == booking
    f = tmp_path / "b.json"
    f.write_text(json.dumps(booking))
    assert predict.read_input(str(f)) == booking


def test_model_saved_with_plain_joblib_still_works(data, temp_artifacts, monkeypatch):
    """Teammates may save with joblib.dump only; the schema is rebuilt from training data."""
    import os
    import joblib

    X, y, _ = data
    pipe = make_pipe(LinearRegression()).fit(X, y)
    os.makedirs(temp_artifacts / "regression")
    joblib.dump(pipe, temp_artifacts / "regression" / "selected.joblib")
    monkeypatch.setattr(artifacts, "_training_frame", lambda task: X)
    meta = artifacts.load_metadata("regression")
    assert [f["name"] for f in meta["input_schema"]] == list(X.columns)
    assert meta["model_name"] == "LinearRegression"
    out = predict.predict("regression", {"LeadTime": 100, "Adults": 2})
    assert out["prediction"] == pytest.approx(
        pipe.predict(predict.build_row(meta["input_schema"], {"LeadTime": 100, "Adults": 2}))[0])


def test_clustering_bundle_metadata(temp_artifacts):
    """Clustering models are saved as a dict bundle by their owner."""
    import os
    import joblib
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=2, n_init=1, random_state=0).fit(np.array([[0.0], [1.0], [10.0], [11.0]]))
    os.makedirs(temp_artifacts / "clustering")
    joblib.dump({"preprocessor": None, "model": model, "features": ["LeadTime"],
                 "metrics": {"algorithm": "kmeans", "clusters": 2, "silhouette": np.float64(0.9)}},
                temp_artifacts / "clustering" / "selected.joblib")
    meta = artifacts.load_metadata("clustering")
    assert meta["model_name"] == "KMeans"
    assert meta["metrics"]["silhouette"] == pytest.approx(0.9)
