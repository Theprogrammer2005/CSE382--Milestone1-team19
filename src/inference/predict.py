"""Predict ADR or IsCanceled for one booking with a saved pipeline.

Input can come from interactive prompts, a JSON file/string, or a dict (Streamlit).
Missing fields use the defaults stored in the saved input schema.
Derived columns (ArrivalDayOfWeek) are computed from the arrival date, the same
way src/features/engineering.py does it, so the user never types them.
"""
import json
import os

import numpy as np
import pandas as pd

from src.data.loader import MONTHS
from src.inference.artifacts import load_artifact

MISSING = "(missing)"


def _day_of_week(values):
    try:
        date = pd.Timestamp(year=int(float(values["ArrivalDateYear"])),
                            month=MONTHS[str(values["ArrivalDateMonth"]).strip()],
                            day=int(float(values["ArrivalDateDayOfMonth"])))
    except (KeyError, ValueError):
        return None
    return date.day_of_week


# column -> function(values) computing it from other inputs
DERIVED = {"ArrivalDayOfWeek": _day_of_week}


def input_fields(schema):
    """Fields the user has to fill in (derived ones are computed)."""
    names = {f["name"] for f in schema}
    out = []
    for field in schema:
        if field["name"] == "ArrivalDayOfWeek" and {"ArrivalDateYear", "ArrivalDateMonth",
                                                     "ArrivalDateDayOfMonth"} <= names:
            continue
        out.append(field)
    return out


def complete_values(schema, values):
    """Fill defaults and derived columns."""
    full = {}
    for field in schema:
        name = field["name"]
        full[name] = values.get(name, field["default"])
    for name, func in DERIVED.items():
        if name in full and name not in values:
            computed = func(full)
            if computed is not None:
                full[name] = computed
    return full


def build_row(schema, values):
    """One-row DataFrame in the same column order the model was trained on."""
    full = complete_values(schema, values)
    row = {}
    for field in schema:
        raw = full[field["name"]]
        if field["type"] == "categorical":
            text = "" if raw is None else str(raw).strip()
            row[field["name"]] = np.nan if text in ("", MISSING) else text
        elif field["type"] == "integer":
            row[field["name"]] = int(round(float(raw)))
        else:
            row[field["name"]] = float(raw)
    return pd.DataFrame([row], columns=[f["name"] for f in schema])


def validate(schema, values):
    """Warnings for values the model did not see in training."""
    warnings = []
    for field in schema:
        name = field["name"]
        if name not in values:
            continue
        value = values[name]
        if field["type"] == "categorical":
            text = str(value).strip()
            if text == MISSING and field.get("allows_missing"):
                continue
            if text not in field["options"]:
                warnings.append("%s='%s' was not seen in training" % (name, value))
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                warnings.append("%s='%s' is not a number" % (name, value))
                continue
            if not field["min"] <= number <= field["max"]:
                warnings.append("%s=%g is outside the training range [%g, %g]"
                                % (name, number, field["min"], field["max"]))
    return warnings


def predict(task, values, name="selected"):
    """Predict for one booking. Returns a dict with the result and model info."""
    if task not in ("regression", "classification"):
        raise ValueError("predict supports 'regression' or 'classification'.")
    pipeline, meta = load_artifact(task, name)
    schema = meta.get("input_schema")
    if not schema:
        raise RuntimeError("This model was saved without X_train, so it has no input schema.")

    X = build_row(schema, values)
    result = {
        "task": task,
        "model_name": meta.get("model_name"),
        "metrics": meta.get("metrics", {}),
        "input": X.iloc[0].to_dict(),
        "warnings": validate(schema, values),
    }
    if task == "regression":
        result["prediction"] = float(pipeline.predict(X)[0])
    else:
        threshold = float(meta.get("threshold", 0.5))
        if hasattr(pipeline, "predict_proba"):
            proba = float(pipeline.predict_proba(X)[0, 1])
            result["probability"] = proba
            result["prediction"] = int(proba >= threshold)
        else:
            result["prediction"] = int(pipeline.predict(X)[0])
        result["threshold"] = threshold
    return result


def read_input(source):
    """Booking values from a JSON file path or a JSON string."""
    if os.path.exists(source):
        with open(source, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(source)


def prompt_for_values(schema):
    """Ask for each field in the terminal. Enter keeps the default."""
    print("\nEnter booking details (press Enter to keep the default in brackets).\n")
    values = {}
    for field in input_fields(schema):
        name, default = field["name"], field["default"]
        if field["type"] == "categorical":
            options = field["options"] + ([MISSING] if field.get("allows_missing") else [])
            shown = ", ".join(options) if len(options) <= 12 else ", ".join(options[:12]) + ", ..."
            hint = "options: " + shown
        else:
            hint = "range %g to %g" % (field["min"], field["max"])
            if field["type"] == "integer":
                default = int(default)
        while True:
            try:
                answer = input("  %s (%s) [%s]: " % (name, hint, default)).strip()
            except EOFError:
                raise SystemExit("\nInput cancelled.")
            value = answer if answer else default
            problems = validate([field], {name: value})
            if problems and "not a number" in problems[0]:
                print("    -> %s, try again." % problems[0])
                continue
            if problems:
                print("    -> warning: %s (accepted)" % problems[0])
            break
        values[name] = value
    return values


def format_result(result):
    lines = ["", "=" * 55, "Model         : %s" % result["model_name"]]
    if result["task"] == "regression":
        lines.append("Predicted ADR : %.2f" % result["prediction"])
    else:
        label = "CANCELED" if result["prediction"] == 1 else "NOT canceled"
        lines.append("Prediction    : %s" % label)
        if "probability" in result:
            lines.append("P(canceled)   : %.3f (threshold %.2f)"
                         % (result["probability"], result["threshold"]))
    if result["metrics"]:
        parts = ["%s=%.4g" % (k, v) if isinstance(v, (int, float)) else "%s=%s" % (k, v)
                 for k, v in result["metrics"].items()]
        lines.append("Model metrics : " + ", ".join(parts))
    for warning in result["warnings"]:
        lines.append("[warning] " + warning)
    lines.append("=" * 55)
    return "\n".join(lines)
