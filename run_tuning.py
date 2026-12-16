# RandomizedSearchCV on training data; metric: RMSE; saves tuned pipelines to artifacts/regression/. Run: py run_tuning.py
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV

from src.config import load_config, ensure_dirs, path
from src.regression.data import load_regression_train
from src.regression.models import build_pipeline, get_tuning_models
from src.regression.search_spaces import SEARCH_SPACES, N_ITER
import os
import joblib
cfg = load_config()
ensure_dirs()
os.makedirs(path("artifacts", "regression"), exist_ok=True)
X_train, y_train, numeric, categorical = load_regression_train()

kf = KFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

rows = []
for name, model in get_tuning_models(cfg["seed"]).items():
    pipe = build_pipeline(numeric, categorical, model)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=SEARCH_SPACES[name],
        n_iter=N_ITER[name],
        cv=kf,
        scoring=scoring,
        refit="rmse",
        random_state=cfg["seed"],
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    joblib.dump(search.best_estimator_, path("artifacts", "regression", f"{name}_tuned.joblib"))
    i = search.best_index_
    print(name, search.best_params_)
    rows.append({
        "model": name,
        "MAE": -search.cv_results_["mean_test_mae"][i],
        "RMSE": -search.cv_results_["mean_test_rmse"][i],
        "R2": search.cv_results_["mean_test_r2"][i],
        "best_params": search.best_params_,
        "fit_time_s": search.cv_results_["mean_fit_time"][i],
    })

table = pd.DataFrame(rows)
table.to_csv(path("outputs", "tables", "regression_tuned_cv.csv"), index=False)
print(table.round(3).to_string(index=False))