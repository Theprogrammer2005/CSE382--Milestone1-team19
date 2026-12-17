import numpy as np
import pandas as pd
import pytest

from src.clustering.selection_rules import passes_size_guard, pick_best
from src.evaluation.compare import CLUSTERING_SCORES, compare_task
from src.evaluation.experiment_log import log_result


def candidate(clusters, silhouette, davies_bouldin, calinski_harabasz, allowed=True):
    return {
        "clusters": clusters,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "calinski_harabasz": calinski_harabasz,
        "passes_size_guard": allowed,
    }


def test_size_guard_rejects_giant_and_tiny_clusters():
    assert passes_size_guard(np.array([0] * 50 + [1] * 50))
    assert not passes_size_guard(np.array([0] * 95 + [1] * 5))
    assert not passes_size_guard(np.array([0] * 500 + [1] * 499 + [2]))
    assert not passes_size_guard(np.array([0] * 10))


def test_best_candidate_skips_rejected_solution():
    table = pd.DataFrame([candidate(2, 0.9, 0.1, 999, allowed=False), candidate(3, 0.2, 1.2, 100)])
    assert pick_best(table) == 1


def test_tie_goes_to_fewer_clusters():
    table = pd.DataFrame([candidate(9, 0.3, 1.0, 100), candidate(6, 0.2, 1.0, 200)])
    assert pick_best(table) == 1


def test_best_scores_win_when_every_candidate_is_rejected():
    table = pd.DataFrame([candidate(2, 0.1, 2.0, 10, allowed=False), candidate(3, 0.5, 1.0, 90, allowed=False)])
    assert pick_best(table) == 1


def test_supervised_comparison_joins_test_score(tmp_path):
    for config, score in [("baseline", 14.6), ("tuned", 12.0)]:
        log_result("regression", {"model": "ridge", "config": config, "cv_mean": score, "cv_std": 0.1, "cv_metric": "MAE"}, folder=tmp_path)
    log_result("regression", {"model": "ridge", "config": "tuned", "test_score": 12.5, "test_metric": "MAE"}, folder=tmp_path)
    table = compare_task("regression", tmp_path, tmp_path)
    assert list(table["cv_mean"]) == [14.6, 12.0]
    assert table.loc[table["config"] == "tuned", "test_score"].iloc[0] == 12.5
    assert (tmp_path / "comparison_regression.png").exists()


def test_clustering_comparison(tmp_path):
    pd.DataFrame([
        {"algorithm": "kmeans", "config": "baseline", "silhouette": 0.22, "davies_bouldin": 1.24, "calinski_harabasz": 11004},
        {"algorithm": "kmeans", "config": "optimized", "silhouette": 0.21, "davies_bouldin": 1.23, "calinski_harabasz": 11459},
    ]).to_csv(tmp_path / "clustering_results.csv", index=False)
    assert len(compare_task("clustering", tmp_path, tmp_path)) == 2
    assert (tmp_path / "comparison_clustering.png").exists()


def test_clustering_chart_shows_three_scores():
    assert list(CLUSTERING_SCORES) == ["silhouette", "davies_bouldin", "calinski_harabasz"]


def test_missing_results_file(tmp_path):
    assert compare_task("classification", tmp_path, tmp_path) is None


def test_size_guard_rejects_empty_clusters():
    assert not passes_size_guard(np.array([0] * 50 + [1] * 50), expected_clusters=3)


def test_log_refuses_file_with_other_columns(tmp_path):
    (tmp_path / "clustering_results.csv").write_text("algorithm,config\nkmeans,baseline\n")
    with pytest.raises(ValueError):
        log_result("clustering", {"model": "kmeans", "config": "baseline"}, folder=tmp_path)


def test_comparison_skips_task_without_cross_validation(tmp_path):
    log_result("regression", {"model": "ridge", "config": "tuned", "test_score": 12.5}, folder=tmp_path)
    assert compare_task("regression", tmp_path, tmp_path) is None
