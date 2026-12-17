"""Streamlit GUI for the CSE382 City Hotel (H2) project.

Run:  streamlit run app.py
Shows saved results and uses saved models only - nothing is retrained here.
"""
import streamlit as st

from src.app.results import GROUPS, dataset_overview, figures, tables
from src.config import ensure_dirs
from src.data.loader import clean_data, load_raw
from src.inference.artifacts import list_artifacts, load_metadata
from src.inference.predict import MISSING, input_fields, predict

st.set_page_config(page_title="CSE382 City Hotel ML", layout="wide")
ensure_dirs()

PAGES = ["Dataset", "Results", "Tuning results", "Predict ADR", "Predict cancellation",
         "Clustering", "Saved models"]
page = st.sidebar.radio("Page", PAGES)
st.sidebar.caption("City Hotel (H2) booking demand - CSE382 Team 19")


@st.cache_data
def get_data():
    raw = load_raw()
    cleaned, log = clean_data(raw)
    return raw, cleaned, log


def show_tables(found, empty_message):
    if not found:
        st.info(empty_message)
    for name, table in found:
        st.markdown("**%s**" % name)
        st.dataframe(table, width="stretch")


def show_figures(found):
    cols = st.columns(2)
    for i, (name, file) in enumerate(found):
        cols[i % 2].image(file, caption=name, width="stretch")


def model_picker(task):
    names = list_artifacts()[task]
    if not names:
        st.warning("No saved %s model yet. Run 'python main.py demo-models' to test with "
                   "placeholder models." % task)
        return None
    index = names.index("selected") if "selected" in names else 0
    return st.selectbox("Saved model", names, index=index)


def booking_form(task, name):
    meta = load_metadata(task, name)
    schema = meta.get("input_schema")
    if not schema:
        st.error("This model was saved without an input schema.")
        return None
    st.caption("Model: **%s**  |  metrics: %s" % (meta.get("model_name"), meta.get("metrics", {})))
    values = {}
    with st.form("form_" + task):
        cols = st.columns(3)
        for i, field in enumerate(input_fields(schema)):
            col = cols[i % 3]
            if field["type"] == "categorical":
                options = field["options"] + ([MISSING] if field.get("allows_missing") else [])
                index = options.index(field["default"]) if field["default"] in options else 0
                values[field["name"]] = col.selectbox(field["name"], options, index=index)
            elif field["type"] == "integer":
                values[field["name"]] = col.number_input(
                    field["name"], min_value=int(field["min"]), max_value=int(field["max"]),
                    value=int(field["default"]), step=1)
            else:
                values[field["name"]] = col.number_input(
                    field["name"], min_value=float(field["min"]), max_value=float(field["max"]),
                    value=float(field["default"]))
        submitted = st.form_submit_button("Predict")
    return values if submitted else None


if page == "Dataset":
    st.title("Dataset overview")
    raw, cleaned, log = get_data()
    overview = dataset_overview(raw)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{overview['rows']:,}")
    c2.metric("Rows after cleaning", f"{len(cleaned):,}")
    c3.metric("Duplicate rows (raw)", f"{overview['duplicates']:,}")
    c4.metric("Cancellation rate (clean)", f"{cleaned['IsCanceled'].mean():.1%}")
    st.subheader("Cleaning steps")
    st.dataframe(log, width="stretch")
    st.subheader("Columns (raw data)")
    st.dataframe(overview["columns_info"], width="stretch")
    st.subheader("Numeric summary (raw data)")
    st.dataframe(overview["numeric_summary"], width="stretch")
    show_tables(tables(prefixes=GROUPS["Data and EDA"]), "Run 'python main.py analyze' for EDA tables.")
    show_figures(figures(prefixes=GROUPS["Data and EDA"]))

elif page == "Results":
    st.title("Model results")
    for group in ["Regression", "Classification", "PCA / LDA", "Comparison"]:
        st.header(group)
        found = tables(prefixes=GROUPS[group])
        show_tables(found, "No %s tables yet." % group.lower())
        show_figures(figures(prefixes=GROUPS[group]))

elif page == "Tuning results":
    st.title("Hyperparameter tuning results")
    show_tables(tables(contains="tun"), "No tuning tables yet (file names containing 'tun').")

elif page in ("Predict ADR", "Predict cancellation"):
    task = "regression" if page == "Predict ADR" else "classification"
    st.title(page)
    name = model_picker(task)
    if name:
        values = booking_form(task, name)
        if values:
            out = predict(task, values, name=name)
            if task == "regression":
                st.success("Predicted ADR: **%.2f**" % out["prediction"])
            else:
                label = "CANCELED" if out["prediction"] == 1 else "NOT canceled"
                st.success("Prediction: **%s**" % label)
                if "probability" in out:
                    st.progress(out["probability"], text="P(canceled) = %.3f (threshold %.2f)"
                                % (out["probability"], out["threshold"]))
            for warning in out["warnings"]:
                st.warning(warning)

elif page == "Clustering":
    st.title("Clustering analysis")
    show_tables(tables(prefixes=GROUPS["Clustering"]), "Run 'python main.py cluster' first.")
    show_figures(figures(prefixes=GROUPS["Clustering"]))

elif page == "Saved models":
    st.title("Saved models")
    for task, names in list_artifacts().items():
        st.subheader(task.capitalize())
        if not names:
            st.caption("none")
        for n in names:
            with st.expander(n):
                st.json(load_metadata(task, n))
