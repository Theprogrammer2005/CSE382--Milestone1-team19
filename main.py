import argparse

import joblib
import pandas as pd

from src.config import ensure_dirs, path
from src.data.eda import run_eda
from src.data.loader import clean_data, download_data, load_raw, verify_h2
from src.data.splitter import get_test_data, get_train_data, make_split
from src.features.engineering import add_features
from src.features.leakage import run_leakage_checks
from src.features.selection import DECISIONS
from src.classification.baseline import run_classification_baseline
from src.clustering.baseline import run_clustering_baseline
from src.regression.baseline import run_regression_baseline


def load_clean():
    raw = load_raw()
    cleaned, log = clean_data(raw)
    return raw, add_features(cleaned), log


def cmd_download(args):
    print("saved to", download_data())


def cmd_analyze(args):
    raw, df, log = load_clean()
    checks = verify_h2(raw)
    checks.to_csv(path("outputs", "tables", "verification.csv"), index=False)
    print(checks.to_string(index=False))
    run_eda(raw, df, log)
    decisions = pd.DataFrame(DECISIONS, columns=["column", "classification", "regression", "clustering", "reason"])
    decisions.to_csv(path("outputs", "tables", "feature_decisions.csv"), index=False)
    print(log.to_string(index=False))
    print("EDA tables and figures saved in outputs/")


def cmd_split(args):
    raw, df, log = load_clean()
    train_idx, test_idx = make_split(df)
    joblib.dump({"train_idx": train_idx, "test_idx": test_idx}, path("artifacts", "split_indices.joblib"))
    rows = []
    for task in ["classification", "regression"]:
        train = get_train_data(df, task)
        test = get_test_data(df, task)
        for name, part in [("train", train), ("test", test)]:
            rows.append({
                "task": task,
                "set": name,
                "rows": len(part),
                "canceled_share_pct": round(100 * part["IsCanceled"].mean(), 2) if name == "train" else "not inspected",
            })
    table = pd.DataFrame(rows)
    table.to_csv(path("outputs", "tables", "split_summary.csv"), index=False)
    print(table.to_string(index=False))


def cmd_leakage(args):
    raw, df, log = load_clean()
    evidence, cls, reg, dup = run_leakage_checks(raw, df)
    for t in [evidence, cls, reg, dup]:
        print(t.to_string(index=False))
        print()


def cmd_train(args):
    from src.classification.models import run_classification_full

    raw, df, log = load_clean()
    if args.task in ["regression", "all"]:
        results, coefs = run_regression_baseline(get_train_data(df, "regression"))
        print(results.to_string(index=False))
        print(coefs.to_string(index=False))
    if args.task in ["classification", "all"]:
        train_df = get_train_data(df, "classification")
        test_df = get_test_data(df, "classification")
        results, coefs, cm = run_classification_baseline(train_df)
        full_res, test_res, lda_res = run_classification_full(train_df, test_df)
        print("\n=== Classification Baseline vs Tuned (CV) ===")
        print(full_res.to_string(index=False))
        print("\n=== Selected Model Test Results ===")
        print(test_res)
        print("\n=== Original vs PCA vs LDA (CV) ===")
        print(lda_res.to_string(index=False))


def cmd_cluster(args):
    raw, df, log = load_clean()
    baseline, sweep, profile, best_k, n_features = run_clustering_baseline(df)
    print(baseline.to_string(index=False))
    print(sweep.to_string(index=False))
    print("best k by silhouette:", best_k, "| features after encoding:", n_features)
    print(profile.to_string(index=False))


def cmd_predict(args):
    from src.inference.artifacts import load_metadata
    from src.inference.predict import format_result, predict, prompt_for_values, read_input

    try:
        if args.input:
            values = read_input(args.input)
        else:
            meta = load_metadata(args.task, args.name)
            if not meta.get("input_schema"):
                raise FileNotFoundError(
                    "No saved %s model called '%s'. Save one with save_artifact(), "
                    "or run 'python main.py demo-models' and use --name demo." % (args.task, args.name))
            values = prompt_for_values(meta["input_schema"])
        result = predict(args.task, values, name=args.name)
    except FileNotFoundError as error:
        print(error)
        return
    print(format_result(result))


def cmd_results(args):
    from src.app.results import tables

    found = tables(prefixes=None if args.task == "all" else (args.task,))
    if not found:
        print("No result tables in outputs/tables yet. Run 'python main.py all' first.")
    for name, table in found:
        print("\n=== %s ===" % name)
        print(table.to_string(index=False))


def cmd_status(args):
    from src.inference.artifacts import list_artifacts, load_metadata

    print("Saved models (artifacts/<task>/<name>.joblib):")
    for task, names in list_artifacts().items():
        print("  %-15s: %s" % (task, ", ".join(names) if names else "(none)"))
        if "selected" in names:
            meta = load_metadata(task, "selected")
            print("  %-15s  selected -> %s %s" % ("", meta.get("model_name"), meta.get("metrics", {})))


def cmd_demo_models(args):
    from src.inference.demo import build_demo_models

    raw, df, log = load_clean()
    for target, key, score in build_demo_models(df):
        print("saved %s  (%s=%.3f)" % (target, key, score))


# Scripts kept by their owners outside main.py, run in this order.
REGRESSION_TUNE_SCRIPTS = ["run_cv.py", "run_tuning.py", "run_pca.py", "run_pca_compare.py"]
REGRESSION_EVAL_SCRIPTS = ["run_final.py", "run_plots.py"]


def run_scripts(scripts):
    import os
    import runpy

    for script in scripts:
        if not os.path.exists(path(script)):
            print("%s not found (not merged yet)." % script)
            return
        print("\n>>> running %s" % script)
        runpy.run_path(path(script), run_name="__main__")


def cmd_tune(args):
    if args.task == "regression":
        run_scripts(REGRESSION_TUNE_SCRIPTS)
    else:
        print("Classification tuning runs inside: python main.py train --task classification")


def cmd_evaluate(args):
    if args.task == "regression":
        run_scripts(REGRESSION_EVAL_SCRIPTS)
    else:
        print("Classification test evaluation runs inside: python main.py train --task classification")


def cmd_compare(args):
    try:
        from src.evaluation.compare import compare_all
    except ImportError:
        print("Model comparison (src/evaluation/compare.py) is not merged yet.")
        return
    try:
        compare_all()
    except KeyError as error:
        print("Comparison stopped: a *_results.csv file is not in the experiment-log format "
              "(missing column %s). Results must be written with src/evaluation/experiment_log.log_result()." % error)


def cmd_cluster_search(args):
    try:
        from src.clustering.optimize import run_clustering
    except ImportError:
        print("Clustering optimization (src/clustering/optimize.py) is not merged yet.")
        return
    run_clustering()


def cmd_all(args):
    cmd_analyze(args)
    cmd_split(args)
    cmd_leakage(args)
    args.task = "all"
    cmd_train(args)
    cmd_cluster(args)


def build_parser():
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) machine learning project - Milestone 1")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download").set_defaults(func=cmd_download)
    sub.add_parser("analyze").set_defaults(func=cmd_analyze)
    sub.add_parser("split").set_defaults(func=cmd_split)
    sub.add_parser("leakage").set_defaults(func=cmd_leakage)
    train = sub.add_parser("train")
    train.add_argument("--task", choices=["regression", "classification", "all"], default="all")
    train.set_defaults(func=cmd_train)
    sub.add_parser("cluster").set_defaults(func=cmd_cluster)
    sub.add_parser("all").set_defaults(func=cmd_all)

    predict = sub.add_parser("predict", help="predict ADR or IsCanceled for one booking")
    predict.add_argument("--task", choices=["regression", "classification"], required=True)
    predict.add_argument("--input", help="JSON file or JSON string with booking fields")
    predict.add_argument("--name", default="selected", help="saved model name (default: selected)")
    predict.set_defaults(func=cmd_predict)
    results = sub.add_parser("results", help="show result tables from outputs/tables")
    results.add_argument("--task", choices=["all", "regression", "classification", "clustering"], default="all")
    results.set_defaults(func=cmd_results)
    sub.add_parser("status", help="list saved models").set_defaults(func=cmd_status)
    sub.add_parser("demo-models", help="save placeholder models for testing the app").set_defaults(func=cmd_demo_models)
    tune = sub.add_parser("tune", help="hyperparameter tuning (regression: baseline CV, tuning, PCA)")
    tune.add_argument("--task", choices=["regression", "classification"], required=True)
    tune.set_defaults(func=cmd_tune)
    evaluate = sub.add_parser("evaluate", help="final test evaluation and plots (run once)")
    evaluate.add_argument("--task", choices=["regression", "classification"], required=True)
    evaluate.set_defaults(func=cmd_evaluate)
    sub.add_parser("compare", help="model comparison tables and figures").set_defaults(func=cmd_compare)
    sub.add_parser("cluster-search", help="baseline vs optimized clustering (K-Means, agglomerative, GMM)").set_defaults(func=cmd_cluster_search)
    return parser


if __name__ == "__main__":
    ensure_dirs()
    arguments = build_parser().parse_args()
    arguments.func(arguments)