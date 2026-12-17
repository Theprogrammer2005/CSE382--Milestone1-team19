import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import path

CLUSTERING_SCORES = {
    "silhouette": "Silhouette (higher is better)",
    "davies_bouldin": "Davies-Bouldin (lower is better)",
    "calinski_harabasz": "Calinski-Harabasz (higher is better)",
}

SELECTION_RULES = {
    "regression": "The selected model has the lowest cross-validation mean MAE on the training set.",
    "classification": "The selected model has the highest cross-validation mean ROC-AUC on the training set.",
    "clustering": (
        "Each algorithm is optimized by the rank sum of silhouette, Davies-Bouldin and Calinski-Harabasz, "
        "among solutions where no cluster holds more than 90% or less than 1% of the bookings. Ties go to fewer clusters. "
        "If no solution meets the size limits, the best scores win and passes_size_guard is False in the table. "
        "The deployed model is the best of K-Means and GMM, because they can assign a new booking."
    ),
}


def latest_rows(results, keys):
    return results.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


def supervised_table(results):
    cross_validated = results.dropna(subset=["cv_mean"])
    scores = latest_rows(cross_validated, ["model", "config"])
    test_scores = results.dropna(subset=["test_score"])
    test_scores = latest_rows(test_scores, ["model", "config"])[["model", "config", "test_score", "test_metric"]]
    table = scores.drop(columns=["test_score", "test_metric"])
    return table.merge(test_scores, on=["model", "config"], how="left")


def plot_supervised(table, title, file):
    values = table.pivot(index="model", columns="config", values="cv_mean")
    errors = table.pivot(index="model", columns="config", values="cv_std").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 5))
    values.plot.bar(yerr=errors, capsize=3, rot=0, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("cv_mean")
    fig.tight_layout()
    fig.savefig(file, dpi=130)
    plt.close(fig)


def plot_clustering(table, file):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (score, title) in zip(axes, CLUSTERING_SCORES.items()):
        values = table.pivot(index="model", columns="config", values=score)
        values.plot.bar(rot=0, ax=ax, legend=False)
        ax.set_title(title)
        ax.set_xlabel("")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(file, dpi=130)
    plt.close(fig)


def compare_task(task, tables_folder, figures_folder):
    results_file = os.path.join(tables_folder, "%s_results.csv" % task)
    if not os.path.exists(results_file):
        return None
    results = pd.read_csv(results_file)
    figure_file = os.path.join(figures_folder, "comparison_%s.png" % task)

    if task == "clustering":
        table = results.rename(columns={"algorithm": "model"})
        plot_clustering(table, figure_file)
    else:
        table = supervised_table(results)
        if table.empty:
            return None
        metric = table["cv_metric"].iloc[0]
        plot_supervised(table, "%s: cross-validation %s" % (task.title(), metric), figure_file)

    table.to_csv(os.path.join(tables_folder, "model_comparison_%s.csv" % task), index=False)
    with open(os.path.join(tables_folder, "selection_rule_%s.txt" % task), "w", encoding="utf-8") as handle:
        handle.write(SELECTION_RULES[task] + "\n")
    return table


def compare_all():
    tables_folder = path("outputs", "tables")
    figures_folder = path("outputs", "figures")
    os.makedirs(figures_folder, exist_ok=True)
    for task in ["regression", "classification", "clustering"]:
        table = compare_task(task, tables_folder, figures_folder)
        if table is None:
            print("%s: no results to compare yet" % task)
        else:
            print(table.to_string(index=False))


if __name__ == "__main__":
    compare_all()
