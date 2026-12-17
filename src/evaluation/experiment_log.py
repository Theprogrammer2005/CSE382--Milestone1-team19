import csv
import os

from src.config import path

COLUMNS = [
    "task", "model", "config", "features", "preprocessing", "params",
    "cv_mean", "cv_std", "cv_metric", "test_score", "test_metric", "train_time_s", "notes",
]


def read_results(file):
    if not os.path.exists(file):
        return []
    with open(file, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_header(file):
    with open(file, newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle), [])


def already_tested(rows, model, config):
    for row in rows:
        same_model = row["model"] == model
        same_config = row["config"] == config
        has_score = row["test_score"] != ""
        if same_model and same_config and has_score:
            return True
    return False


def log_result(task, row, folder=None):
    unknown_columns = set(row) - set(COLUMNS)
    if unknown_columns:
        raise ValueError("unknown columns: %s" % sorted(unknown_columns))

    folder = folder or path("outputs", "tables")
    os.makedirs(folder, exist_ok=True)
    file = os.path.join(folder, "%s_results.csv" % task)
    rows = read_results(file)
    is_new_file = not os.path.exists(file) or os.path.getsize(file) == 0
    if not is_new_file and read_header(file) != COLUMNS:
        raise ValueError("%s has different columns" % file)

    has_test_score = row.get("test_score") not in (None, "")
    if has_test_score and already_tested(rows, row["model"], row["config"]):
        raise ValueError("test set already used for %s (%s)" % (row["model"], row["config"]))

    with open(file, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if is_new_file:
            writer.writeheader()
        writer.writerow({**row, "task": task})
    return file
