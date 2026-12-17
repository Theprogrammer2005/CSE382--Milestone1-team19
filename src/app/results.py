"""Find the result tables and figures that the other modules save in outputs/.

Files are grouped by their name prefix, so new tables appear in the app
without code changes:
  outputs/tables/regression_*.csv, classification_*.csv, clustering_*.csv, ...
  outputs/figures/<same prefixes>*.png
Tables whose name contains "tun" are shown on the tuning page.
"""
import os

import pandas as pd

from src.config import path

GROUPS = {
    "Data and EDA": ("eda", "verification", "split", "feature", "leakage", "cleaning", "missing"),
    "Regression": ("regression",),
    "Classification": ("classification",),
    "PCA / LDA": ("pca", "lda", "dimension"),
    "Clustering": ("clustering", "cluster"),
    "Comparison": ("comparison", "model_comparison"),
}


def _files(folder, extension):
    target = path("outputs", folder)
    if not os.path.isdir(target):
        return []
    return sorted(f for f in os.listdir(target) if f.lower().endswith(extension))


def tables(prefixes=None, contains=None):
    """[(name, DataFrame)] for CSVs in outputs/tables matching the filters."""
    out = []
    for f in _files("tables", ".csv"):
        stem = f[:-4].lower()
        if prefixes and not stem.startswith(tuple(prefixes)):
            continue
        if contains and contains not in stem:
            continue
        out.append((f[:-4], pd.read_csv(path("outputs", "tables", f))))
    return out


def figures(prefixes=None):
    """[(name, full path)] for PNGs in outputs/figures matching the prefixes."""
    out = []
    for f in _files("figures", ".png"):
        if prefixes and not f.lower().startswith(tuple(prefixes)):
            continue
        out.append((f[:-4], path("outputs", "figures", f)))
    return out


def dataset_overview(df):
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
    })
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "columns_info": info,
        "numeric_summary": df.describe().T.round(2),
    }
