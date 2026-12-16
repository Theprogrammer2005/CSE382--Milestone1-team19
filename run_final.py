# Final evaluation on the test set. RUN ONCE. Selection rule: lowest CV RMSE. Saves selected.joblib. Run: py run_final.py
import joblib
import pandas as pd

from src.config import load_config, ensure_dirs, path
from src.regression.data import load_regression_test
from src.regression.metrics import evaluate_regression

cfg = load_config()
ensure_dirs()
X_test, y_test = load_regression_test()

rows = []
for name in ["linear", "random_forest", "xgboost"]:
    model = joblib.load(path("artifacts", "regression", f"{name}_tuned.joblib"))
    pred = model.predict(X_test)
    result = evaluate_regression(y_test, pred)
    result["model"] = name
    rows.append(result)

table = pd.DataFrame(rows)
table.to_csv(path("outputs", "tables", "regression_test_results.csv"), index=False)
print(table.round(3).to_string(index=False))

cv = pd.read_csv(path("outputs", "tables", "regression_tuned_cv.csv"))
selected = cv.loc[cv["RMSE"].idxmin(), "model"]
print("Selected model:", selected)

best = joblib.load(path("artifacts", "regression", f"{selected}_tuned.joblib"))
joblib.dump(best, path("artifacts", "regression", "selected.joblib"))