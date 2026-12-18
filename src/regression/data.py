from src.data.loader import load_raw, clean_data
from src.data.splitter import get_train_data
from src.features.engineering import add_features
from src.features.selection import get_features
from src.data.splitter import get_test_data


def load_regression_train():
    raw = load_raw()
    cleaned, log = clean_data(raw)
    df = add_features(cleaned)
    train = get_train_data(df, "regression")
    numeric, categorical = get_features("regression")
    X_train = train[numeric + categorical]
    y_train = train["ADR"]
    return X_train, y_train, numeric, categorical

def load_regression_test():
    raw = load_raw()
    cleaned, log = clean_data(raw)
    df = add_features(cleaned)
    train = get_test_data(df, "regression")
    numeric, categorical = get_features("regression")
    X_test = train[numeric + categorical]
    y_test = train["ADR"]
    return X_test, y_test

