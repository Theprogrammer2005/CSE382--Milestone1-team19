from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge
from src.preprocessing.pipelines import build_supervised_preprocessor
from sklearn.decomposition import PCA

def build_pipeline(numeric, categorical, model):
    prep = build_supervised_preprocessor(numeric, categorical)
    return Pipeline([("prep", prep), ("model", model)])


def get_models(seed):
    return {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "xgboost": XGBRegressor(random_state=seed),
    }
def get_tuning_models(seed):
    return {
        "linear": Ridge(),
        "random_forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "xgboost": XGBRegressor(random_state=seed),
    }
def build_pca_pipeline(numeric, categorical, model, n_components, seed):
    prep = build_supervised_preprocessor(numeric, categorical)
    return Pipeline([("prep", prep), ("pca", PCA(n_components=n_components, random_state=seed)), ("model", model)])