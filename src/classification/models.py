import os
import time
import joblib
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import load_config, path
from src.evaluation.plots import plot_confusion, plot_pr, plot_roc
from src.features.selection import get_features
from src.preprocessing.pipelines import build_supervised_preprocessor


def get_scoring():
    return {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }


def make_pipe(model, numeric, categorical, reducer=None):
    steps = [("prep", build_supervised_preprocessor(numeric, categorical, scale=True))]
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("model", model))
    return Pipeline(steps)


def evaluate_on_test(pipe, X_test, y_test):
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "f1": round(f1_score(y_test, preds, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
    }, preds, proba


def run_classification_full(train, test):
    cfg = load_config()
    seed = cfg["seed"]
    numeric, categorical = get_features("classification")
    X_train, y_train = train[numeric + categorical], train["IsCanceled"]
    X_test, y_test = test[numeric + categorical], test["IsCanceled"]
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    scoring = get_scoring()

    baselines = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=seed),
    }

    rows = []
    for name, model in baselines.items():
        print(f"Running baseline: {name}...")
        t0 = time.time()
        pipe = make_pipe(model, numeric, categorical)
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name, "stage": "baseline", "train_time_s": round(time.time() - t0, 2)}
        for m in scoring:
            row[m + "_mean"] = round(scores["test_" + m].mean(), 4)
            row[m + "_std"] = round(scores["test_" + m].std(), 4)
        rows.append(row)

    search_spaces = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=seed),
            {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {"model__n_estimators": [100, 150], "model__max_depth": [12, 20, None], "model__class_weight": [None, "balanced"]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=seed),
            {"model__max_iter": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [5, 10, None]},
        ),
    }

    tuned_pipes = {}
    best_params_list = []
    for name, (model, params) in search_spaces.items():
        print(f"Tuning: {name}...")
        t0 = time.time()
        pipe = make_pipe(model, numeric, categorical)
        search = RandomizedSearchCV(
            pipe, param_distributions=params, n_iter=3, scoring="f1",
            cv=cv, random_state=seed,
        )
        search.fit(X_train, y_train)
        tuned_pipes[name] = search.best_estimator_
        best_params_list.append({"model": name, "best_params": str(search.best_params_)})

        scores = cross_validate(search.best_estimator_, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name, "stage": "tuned", "train_time_s": round(time.time() - t0, 2)}
        for m in scoring:
            row[m + "_mean"] = round(scores["test_" + m].mean(), 4)
            row[m + "_std"] = round(scores["test_" + m].std(), 4)
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(path("outputs", "tables", "classification_results.csv"), index=False)
    pd.DataFrame(best_params_list).to_csv(path("outputs", "tables", "classification_best_params.csv"), index=False)

    tuned_only = results_df[results_df["stage"] == "tuned"]
    best_name = tuned_only.sort_values("f1_mean", ascending=False).iloc[0]["model"]
    best_pipe = tuned_pipes[best_name]

    print(f"Evaluating selected model ({best_name}) on test set...")
    test_metrics, test_preds, test_proba = evaluate_on_test(best_pipe, X_test, y_test)
    test_row = {"selected_model": best_name, **test_metrics}
    pd.DataFrame([test_row]).to_csv(path("outputs", "tables", "classification_test_selected.csv"), index=False)

    cm = confusion_matrix(y_test, test_preds)
    plot_confusion(cm, "classification_test_confusion.png", f"{best_name}: Confusion Matrix (Test)")
    plot_roc(y_test, test_proba, "classification_test_roc.png", f"{best_name}: ROC Curve (Test)")
    plot_pr(y_test, test_proba, "classification_test_pr.png", f"{best_name}: PR Curve (Test)")

    os.makedirs(path("artifacts", "classification"), exist_ok=True)
    joblib.dump(best_pipe, path("artifacts", "classification", "selected.joblib"))

    lda_rows = []
    variants = [
        ("Original", None),
        ("PCA (95% variance)", PCA(n_components=0.95, random_state=seed)),
        ("LDA (1 component)", LinearDiscriminantAnalysis(n_components=1)),
    ]
    base_estimator = best_pipe.named_steps["model"]
    for label, reducer in variants:
        print(f"Running comparison: {label}...")
        t0 = time.time()
        var_pipe = make_pipe(base_estimator, numeric, categorical, reducer=reducer)
        scores = cross_validate(var_pipe, X_train, y_train, cv=cv, scoring=scoring)
        r = {"representation": label, "model": best_name, "cv_time_s": round(time.time() - t0, 2)}
        for m in scoring:
            r[m + "_mean"] = round(scores["test_" + m].mean(), 4)
        lda_rows.append(r)

    lda_df = pd.DataFrame(lda_rows)
    lda_df.to_csv(path("outputs", "tables", "classification_lda_comparison.csv"), index=False)

    return results_df, test_row, lda_df