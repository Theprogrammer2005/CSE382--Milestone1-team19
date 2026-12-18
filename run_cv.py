# Baseline 5-fold CV of 3 regressors (default settings). Training data only. Run: py run_cv.py
from sklearn.model_selection import KFold, cross_validate
import pandas as pd
from src.config import path, ensure_dirs
from src.config import load_config
from src.regression.data import load_regression_train
from src.regression.models import build_pipeline, get_models

cfg = load_config()
ensure_dirs()
X_train, y_train, numeric, categorical = load_regression_train()

kf = KFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

rows = []
for name, model in get_models(cfg["seed"]).items():
    pipe = build_pipeline(numeric, categorical, model)
    scores = cross_validate(pipe, X_train, y_train, cv=kf, scoring=scoring)
    print(name)
    print("  MAE :", -scores["test_mae"].mean())
    print("  RMSE:", -scores["test_rmse"].mean())
    print("  R2  :", scores["test_r2"].mean())
    rows.append({
        "model": name,
        "MAE": -scores["test_mae"].mean(),
        "RMSE": -scores["test_rmse"].mean(),
        "R2": scores["test_r2"].mean(),
        "fit_time_s": scores["fit_time"].mean(),
    })
    table = pd.DataFrame(rows)
table.to_csv(path("outputs", "tables", "regression_baseline_cv.csv"), index=False)
print(table.round(3).to_string(index=False))
