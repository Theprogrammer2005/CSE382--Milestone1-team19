import pytest

from src.evaluation.experiment_log import log_result, read_results


def row(**extra):
    return {"model": "ridge", "config": "tuned", **extra}


def test_appends_rows_with_one_header(tmp_path):
    log_result("regression", row(cv_mean=14.2), folder=tmp_path)
    file = log_result("regression", row(config="baseline", cv_mean=14.6), folder=tmp_path)
    assert [r["config"] for r in read_results(file)] == ["tuned", "baseline"]


def test_refuses_second_test_score(tmp_path):
    log_result("regression", row(test_score=14.0), folder=tmp_path)
    with pytest.raises(ValueError):
        log_result("regression", row(test_score=13.5), folder=tmp_path)


def test_cv_row_does_not_block_first_test_score(tmp_path):
    log_result("regression", row(cv_mean=14.2), folder=tmp_path)
    log_result("regression", row(test_score=14.0), folder=tmp_path)


def test_other_config_can_be_tested(tmp_path):
    log_result("regression", row(test_score=14.0), folder=tmp_path)
    log_result("regression", row(config="baseline", test_score=15.0), folder=tmp_path)


def test_rejects_unknown_column(tmp_path):
    with pytest.raises(ValueError):
        log_result("regression", row(accuracy=0.9), folder=tmp_path)
