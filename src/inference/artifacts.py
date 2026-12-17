"""Saving and loading trained pipelines for the application.

Naming:  artifacts/{task}/{name}.joblib  and  artifacts/{task}/{name}.meta.json
  task : regression | classification | clustering
  name : e.g. linear_regression_baseline, xgboost_tuned, selected

How to save the model the app should use (regression and classification owners),
right after fitting the final pipeline on the training data:

    from src.inference.artifacts import save_artifact
    save_artifact(pipe, task="regression", name="selected", X_train=X,
                  model_name="XGBoost (tuned)",
                  metrics={"cv_rmse": 18.2, "test_rmse": 19.0, "test_r2": 0.71},
                  params=best_params)

The pipeline must contain all preprocessing (imputer, encoder, scaler, PCA ...),
so it accepts the same columns as X.
"""
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import path

TASKS = ("regression", "classification", "clustering")


def artifact_dir(task):
    if task not in TASKS:
        raise ValueError("Unknown task '%s'. Use one of %s." % (task, TASKS))
    # CSE382_ARTIFACTS lets the tests write to a temporary folder.
    root = os.environ.get("CSE382_ARTIFACTS") or path("artifacts")
    return os.path.join(root, task)


def artifact_path(task, name):
    return os.path.join(artifact_dir(task), name + ".joblib")


def meta_path(task, name):
    return os.path.join(artifact_dir(task), name + ".meta.json")


def build_input_schema(X):
    """Describe every input column so the CLI and the GUI can ask for it.

    numeric     -> min, max, median (default)
    categorical -> allowed values, most frequent as default,
                   and whether the column had missing values in training
    """
    schema = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            is_int = len(clean) > 0 and bool(np.all(np.mod(clean, 1) == 0))
            schema.append({
                "name": col,
                "type": "integer" if is_int else "float",
                "min": float(clean.min()) if len(clean) else 0.0,
                "max": float(clean.max()) if len(clean) else 0.0,
                "default": float(clean.median()) if len(clean) else 0.0,
            })
        else:
            values = s.dropna().astype(str).str.strip()
            counts = values.value_counts()
            schema.append({
                "name": col,
                "type": "categorical",
                "options": sorted(counts.index.tolist()),
                "default": counts.index[0] if len(counts) else "",
                "allows_missing": bool(s.isna().any()),
            })
    return schema


def save_artifact(obj, task, name, X_train=None, model_name=None, metrics=None,
                  params=None, extra=None):
    """Save a fitted pipeline and a metadata JSON next to it."""
    os.makedirs(artifact_dir(task), exist_ok=True)
    joblib.dump(obj, artifact_path(task, name))
    meta = {
        "task": task,
        "name": name,
        "model_name": model_name or type(obj).__name__,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "metrics": _jsonable(metrics or {}),
        "params": _jsonable(params or {}),
        "input_schema": build_input_schema(X_train) if X_train is not None else None,
    }
    if extra:
        meta.update(_jsonable(extra))
    with open(meta_path(task, name), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return artifact_path(task, name)


def load_artifact(task, name="selected"):
    """Load a saved pipeline and its metadata. Never retrains."""
    target = artifact_path(task, name)
    if not os.path.exists(target):
        raise FileNotFoundError(
            "No saved %s model called '%s' (%s).\n"
            "Train and save it first, or use --name demo after running "
            "'python main.py demo-models'." % (task, name, target))
    meta = load_metadata(task, name)
    obj = joblib.load(target)
    saved_version = meta.get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        print("[warning] model saved with scikit-learn %s, running %s. "
              "Re-train if predictions fail." % (saved_version, sklearn.__version__))
    return obj, meta


def load_metadata(task, name="selected"):
    """Metadata of a saved model.

    Models saved with plain joblib.dump (no .meta.json) still work for
    regression/classification: the input schema is rebuilt from the team's
    training split, using the columns the pipeline was fitted on.
    """
    target = meta_path(task, name)
    if os.path.exists(target):
        with open(target, encoding="utf-8") as f:
            return json.load(f)
    if task == "clustering" and os.path.exists(artifact_path(task, name)):
        return _clustering_metadata(name)
    if task in ("regression", "classification") and os.path.exists(artifact_path(task, name)):
        meta = _infer_metadata(task, name)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return meta
    return {}


def _clustering_metadata(name):
    """Clustering models are saved by their owner as a dict bundle
    {"preprocessor", "model", "features", "metrics"}; read what is useful for display."""
    bundle = joblib.load(artifact_path("clustering", name))
    if not isinstance(bundle, dict):
        return {"task": "clustering", "name": name, "model_name": type(bundle).__name__, "metrics": {}}
    model = bundle.get("model")
    metrics = bundle.get("metrics") or {}
    keep = ("algorithm", "clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "params")
    return {
        "task": "clustering",
        "name": name,
        "model_name": type(model).__name__ if model is not None else "clustering bundle",
        "features": _jsonable(bundle.get("features", [])),
        "metrics": _jsonable({k: metrics[k] for k in keep if k in metrics}),
    }


_TRAIN_CACHE = {}


def _training_frame(task):
    """Cleaned, feature-engineered training split (same as the model owners use)."""
    if task not in _TRAIN_CACHE:
        from src.data.loader import clean_data, load_raw
        from src.data.splitter import get_train_data
        from src.features.engineering import add_features

        cleaned, _ = clean_data(load_raw())
        _TRAIN_CACHE[task] = get_train_data(add_features(cleaned), task)
    return _TRAIN_CACHE[task]


def _infer_metadata(task, name):
    from src.features.selection import get_features

    obj = joblib.load(artifact_path(task, name))
    numeric, categorical = get_features(task)
    columns = list(getattr(obj, "feature_names_in_", numeric + categorical))
    model = obj.steps[-1][1] if hasattr(obj, "steps") else obj
    return {
        "task": task,
        "name": name,
        "model_name": type(model).__name__,
        "saved_at": None,
        "sklearn_version": None,
        "metrics": {},
        "params": {},
        "input_schema": build_input_schema(_training_frame(task)[columns]),
        "note": "metadata rebuilt from the training split (model saved without save_artifact)",
    }


def list_artifacts():
    """Return {task: [names]} for everything saved so far."""
    found = {}
    for task in TASKS:
        folder = artifact_dir(task)
        names = []
        if os.path.isdir(folder):
            names = sorted(f[:-7] for f in os.listdir(folder) if f.endswith(".joblib"))
        found[task] = names
    return found


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
