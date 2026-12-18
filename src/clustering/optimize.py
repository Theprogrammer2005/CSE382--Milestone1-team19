import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from src.clustering.baseline import cluster_scores, profile_clusters
from src.clustering.selection_rules import cluster_shares, passes_size_guard, pick_best
from src.config import ensure_dirs, load_config, path
from src.data.loader import clean_data, load_raw
from src.evaluation.plots import plot_clusters, save_fig
from src.features.engineering import add_features
from src.features.selection import CLUSTER_CATEGORICAL, CLUSTER_LOG_COLUMNS, CLUSTER_PLAIN_COLUMNS
from src.preprocessing.pipelines import build_clustering_preprocessor

FEATURE_COLUMNS = CLUSTER_LOG_COLUMNS + CLUSTER_PLAIN_COLUMNS + CLUSTER_CATEGORICAL
PREPROCESSING = "median impute, log1p on skewed columns, standard scale, one-hot"
SCORING_SAMPLE_SIZE = 10000
DENDROGRAM_SAMPLE_SIZE = 5000

BASELINE_SETTINGS = {"kmeans": 10, "agglomerative": "ward", "gmm": "full"}
SETTINGS_TO_TRY = {"kmeans": [10, 20], "agglomerative": ["ward", "complete"], "gmm": ["diag", "full"]}
SETTING_NAMES = {"kmeans": "n_init", "agglomerative": "linkage", "gmm": "covariance_type"}


def load_bookings():
    cleaned, _ = clean_data(load_raw())
    return add_features(cleaned)


def sample_rows(row_count, sample_size, seed):
    return np.random.RandomState(seed).choice(row_count, size=sample_size, replace=False)


def build_model(algorithm, clusters, setting, seed):
    if algorithm == "kmeans":
        return KMeans(n_clusters=clusters, n_init=setting, random_state=seed)
    if algorithm == "agglomerative":
        return AgglomerativeClustering(n_clusters=clusters, linkage=setting)
    return GaussianMixture(n_components=clusters, covariance_type=setting, random_state=seed)


def evaluate(algorithm, clusters, setting, features, sample, seed):
    model = build_model(algorithm, clusters, setting, seed)
    start = time.time()
    if algorithm == "agglomerative":
        labels = model.fit_predict(features[sample])
        sample_labels = labels
    else:
        labels = model.fit_predict(features)
        sample_labels = labels[sample]
    fit_time = time.time() - start

    shares = cluster_shares(labels)
    row = {
        "algorithm": algorithm,
        "clusters": clusters,
        "params": "%s=%s" % (SETTING_NAMES[algorithm], setting),
        "features": " ".join(FEATURE_COLUMNS),
        "preprocessing": PREPROCESSING,
        "fit_rows": len(labels),
        "largest_share_pct": round(100 * shares.max(), 1),
        "smallest_share_pct": round(100 * shares.min(), 1),
        "passes_size_guard": passes_size_guard(labels, clusters),
        "fit_time_s": round(fit_time, 2),
    }
    row.update(cluster_scores(features[sample], sample_labels, seed, len(sample)))
    if algorithm == "gmm":
        row["bic"] = round(float(model.bic(features)), 1)
    return {"row": row, "model": model, "labels": labels, "sample_labels": sample_labels}


def optimize(algorithm, cluster_counts, features, sample, seed):
    trials = []
    for clusters in cluster_counts:
        for setting in SETTINGS_TO_TRY[algorithm]:
            trials.append(evaluate(algorithm, clusters, setting, features, sample, seed))
    search_rows = [trial["row"] for trial in trials]
    best_trial = trials[pick_best(pd.DataFrame(search_rows))]
    return best_trial, search_rows


def save_profile(algorithm, trial, bookings, sample):
    if algorithm == "agglomerative":
        bookings = bookings.iloc[sample]
    profile = profile_clusters(bookings, trial["labels"])
    profile.to_csv(path("outputs", "tables", "clustering_profile_%s.csv" % algorithm), index=False)


def save_model(name, trial, preprocessor):
    bundle = {
        "preprocessor": preprocessor,
        "model": trial["model"],
        "features": FEATURE_COLUMNS,
        "metrics": trial["row"],
    }
    joblib.dump(bundle, path("artifacts", "clustering", "%s.joblib" % name))


def plot_pca(algorithm, trial, coordinates, variance, sample, plot_size):
    title = "%s with %d clusters" % (algorithm, trial["row"]["clusters"])
    rows = sample[:plot_size]
    labels = trial["sample_labels"][:plot_size]
    plot_clusters(coordinates[rows], labels, "clustering_pca_%s.png" % algorithm, title, variance)


def plot_dendrogram(features, seed):
    sample = sample_rows(len(features), DENDROGRAM_SAMPLE_SIZE, seed)
    merges = linkage(features[sample], method="ward")
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(merges, truncate_mode="lastp", p=30, ax=ax)
    ax.set_title("Ward dendrogram on %d sampled bookings" % DENDROGRAM_SAMPLE_SIZE)
    ax.set_xlabel("Cluster size in brackets")
    ax.set_ylabel("Merge distance")
    save_fig(fig, "clustering_dendrogram.png")


def run_clustering():
    config = load_config()
    seed = config["seed"]
    baseline_clusters = config["clustering"]["baseline_k"]
    cluster_counts = config["clustering"]["k_range"]
    plot_size = config["clustering"]["plot_sample"]
    ensure_dirs()
    os.makedirs(path("artifacts", "clustering"), exist_ok=True)

    bookings = load_bookings()
    preprocessor = build_clustering_preprocessor()
    features = preprocessor.fit_transform(bookings[FEATURE_COLUMNS])
    sample = sample_rows(len(features), SCORING_SAMPLE_SIZE, seed)
    pca = PCA(n_components=2, random_state=seed)
    coordinates = pca.fit_transform(features)

    result_rows = []
    search_rows = []
    best_trials = {}
    for algorithm in ["kmeans", "agglomerative", "gmm"]:
        print("running", algorithm)
        baseline = evaluate(algorithm, baseline_clusters, BASELINE_SETTINGS[algorithm], features, sample, seed)
        best, tried_rows = optimize(algorithm, cluster_counts, features, sample, seed)
        best_trials[algorithm] = best
        search_rows.extend(tried_rows)
        result_rows.append({"config": "baseline", **baseline["row"]})
        result_rows.append({"config": "optimized", **best["row"]})

        save_model("%s_baseline" % algorithm, baseline, preprocessor)
        save_model("%s_optimized" % algorithm, best, preprocessor)
        save_profile(algorithm, best, bookings, sample)
        plot_pca(algorithm, best, coordinates, pca.explained_variance_ratio_, sample, plot_size)

    plot_dendrogram(features, seed)
    results = pd.DataFrame(result_rows)
    results.to_csv(path("outputs", "tables", "clustering_results.csv"), index=False)
    pd.DataFrame(search_rows).to_csv(path("outputs", "tables", "clustering_search.csv"), index=False)

    predicting_trials = [best_trials["kmeans"], best_trials["gmm"]]
    selected = predicting_trials[pick_best(pd.DataFrame([trial["row"] for trial in predicting_trials]))]
    save_model("selected", selected, preprocessor)

    print(results.drop(columns=["features", "preprocessing"]).to_string(index=False))
    print("selected:", selected["row"]["algorithm"], "with", selected["row"]["clusters"], "clusters")


if __name__ == "__main__":
    run_clustering()
