# PCA explained variance on preprocessed training data.
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.config import load_config, ensure_dirs, path
from src.preprocessing.pipelines import build_supervised_preprocessor
from src.regression.data import load_regression_train

cfg = load_config()
ensure_dirs()
X_train, y_train, numeric, categorical = load_regression_train()

prep = build_supervised_preprocessor(numeric, categorical)
X_prep = prep.fit_transform(X_train)
print("Columns after preprocessing:", X_prep.shape[1])

pca = PCA(random_state=cfg["seed"])
pca.fit(X_prep)
cumulative = np.cumsum(pca.explained_variance_ratio_)

n90 = np.argmax(cumulative >= 0.90) + 1
n95 = np.argmax(cumulative >= 0.95) + 1
print("Components for 90%:", n90)
print("Components for 95%:", n95)

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(cumulative) + 1), cumulative)
plt.axhline(0.95, color="red", linestyle="--")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA explained variance (training data)")
plt.savefig(path("outputs", "figures", "regression_pca_variance.png"), dpi=130)
plt.close()