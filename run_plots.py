# Predicted-vs-actual and residual plots of the selected model (reporting only, not used for selection).
import joblib
import matplotlib
matplotlib.use("Agg")          # save pictures to files, don't open windows
import matplotlib.pyplot as plt

from src.config import ensure_dirs, path
from src.regression.data import load_regression_test

ensure_dirs()
X_test, y_test = load_regression_test()
model = joblib.load(path("artifacts", "regression", "selected.joblib"))
pred = model.predict(X_test)
residuals = y_test - pred

# Plot 1: predicted vs actual
lo, hi = y_test.min(), y_test.max()
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, s=4, alpha=0.3)
plt.plot([lo, hi], [lo, hi], color="red")      # the "perfect model" line
plt.xlabel("Actual ADR")
plt.ylabel("Predicted ADR")
plt.title("Selected model: predicted vs actual (test set)")
plt.savefig(path("outputs", "figures", "regression_pred_vs_actual.png"), dpi=130)
plt.close()

# Plot 2: residuals vs predicted
plt.figure(figsize=(7, 5))
plt.scatter(pred, residuals, s=4, alpha=0.3)
plt.axhline(0, color="red")
plt.xlabel("Predicted ADR")
plt.ylabel("Residual (actual - predicted)")
plt.title("Selected model: residuals (test set)")
plt.savefig(path("outputs", "figures", "regression_residuals.png"), dpi=130)
plt.close()

print("Saved 2 figures in outputs/figures")