import json
import os
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRONTEND_DIR = os.path.join(ROOT, "frontend")
APP_DATA_PATH = os.path.join(ROOT, "data", "app", "startups_clean.csv")
FALLBACK_DATA_PATH = os.path.join(ROOT, "data", "processed", "startups_clean.csv")
DATA_PATH = APP_DATA_PATH if os.path.exists(APP_DATA_PATH) else FALLBACK_DATA_PATH

MODEL_PATH = os.path.join(ROOT, "model", "model.joblib")
METRICS_PATH = os.path.join(ROOT, "model", "metrics.json")
FEATURES_PATH = os.path.join(ROOT, "model", "feature_columns.json")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # 16 KB request body limit

# Load model artifacts and clean dataset ONCE at startup
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None
    print(
        f"WARNING: Model file not found at {MODEL_PATH}. "
        "Run 'python ml/train_model.py' to train and save model.joblib before calling /api/predict."
    )

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, encoding="utf-8") as f:
        METRICS = json.load(f)
else:
    METRICS = {
        "dataset": {"source": "Fliar Research Indian Startup Funding Rounds 2015-2026 (36% sample, CC BY-NC 4.0)"},
        "task_a": {
            "chosen_model": "Not trained yet",
            "test_2025_2026_model": {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0},
            "test_2025_2026_baseline": {"accuracy": 0.0},
            "splits": {"test_rows": 0},
        },
    }

if os.path.exists(FEATURES_PATH):
    with open(FEATURES_PATH, encoding="utf-8") as f:
        FEATURE_META = json.load(f)
else:
    FEATURE_META = {
        "target_labels": ["<1M", "1-10M", "10-100M", ">=100M"],
        "numeric_features": ["company_age", "founded_year", "year", "quarter", "investor_count"],
        "categorical_features": ["sector", "city", "zone", "stage_group", "stage", "lead_investor_group"],
        "numeric_defaults": {"company_age": 4.0, "founded_year": 2018.0, "year": 2022.0, "quarter": 2.0, "investor_count": 2.0},
        "dropdown_options": {
            "sector": ["Unknown"],
            "city": ["Unknown"],
            "zone": ["Unknown"],
            "stage_group": ["Early", "Growth", "Late", "Debt", "Unknown"],
            "stage": ["Undisclosed"],
            "lead_investor_group": ["Other"],
        },
        "city_to_zone": {},
        "stage_to_group": {},
    }

TIER_LABELS = FEATURE_META["target_labels"]
NUMERIC_COLS = FEATURE_META["numeric_features"]
CATEGORICAL_COLS = FEATURE_META["categorical_features"]
NUMERIC_DEFAULTS = FEATURE_META["numeric_defaults"]


def compute_dashboard_data() -> dict:
    """Aggregate dashboard charts directly from the real cleaned CSV (disclosed amounts only for $ sums)."""
    if not os.path.exists(DATA_PATH):
        print(
            f"WARNING: Cleaned dataset not found at {APP_DATA_PATH} or {FALLBACK_DATA_PATH}. "
            "Run spark_pipeline/01_clean_transform.py (and copy to data/app/) to populate dashboard data."
        )
        return {
            "summary": {
                "total_rounds": 0,
                "disclosed_rounds": 0,
                "undisclosed_rounds": 0,
                "total_funding_usd": 0.0,
                "median_funding_usd": 0.0,
            },
            "by_year": [],
            "by_city": [],
            "by_sector": [],
            "by_stage_group": [],
        }

    df = pd.read_csv(DATA_PATH)
    df["sector"] = df["sector"].fillna("Unknown")
    disclosed = df[df["amount_usd"].notna()].copy()

    by_year = (
        df.groupby("year", as_index=False)
        .agg(
            total_rounds=("round_id", "count"),
            disclosed_rounds=("amount_usd", "count"),
            total_funding_usd=("amount_usd", "sum"),
        )
        .sort_values("year")
    )

    by_city = (
        disclosed.groupby("city", as_index=False)
        .agg(
            disclosed_rounds=("round_id", "count"),
            total_funding_usd=("amount_usd", "sum"),
        )
        .sort_values("total_funding_usd", ascending=False)
        .head(10)
    )

    by_sector = (
        disclosed.groupby("sector", as_index=False)
        .agg(
            disclosed_rounds=("round_id", "count"),
            total_funding_usd=("amount_usd", "sum"),
        )
        .sort_values("total_funding_usd", ascending=False)
        .head(10)
    )

    by_stage = (
        df.groupby("stage_group", as_index=False)
        .agg(
            total_rounds=("round_id", "count"),
            disclosed_rounds=("amount_usd", "count"),
            total_funding_usd=("amount_usd", "sum"),
        )
        .sort_values("total_funding_usd", ascending=False)
    )

    return {
        "summary": {
            "total_rounds": int(len(df)),
            "disclosed_rounds": int(len(disclosed)),
            "undisclosed_rounds": int(len(df) - len(disclosed)),
            "total_funding_usd": float(disclosed["amount_usd"].sum()),
            "median_funding_usd": float(disclosed["amount_usd"].median()),
        },
        "by_year": [
            {
                "year": int(r["year"]),
                "total_rounds": int(r["total_rounds"]),
                "disclosed_rounds": int(r["disclosed_rounds"]),
                "total_funding_usd": float(r["total_funding_usd"]),
            }
            for _, r in by_year.iterrows()
        ],
        "by_city": [
            {
                "city": str(r["city"]),
                "disclosed_rounds": int(r["disclosed_rounds"]),
                "total_funding_usd": float(r["total_funding_usd"]),
            }
            for _, r in by_city.iterrows()
        ],
        "by_sector": [
            {
                "sector": str(r["sector"]),
                "disclosed_rounds": int(r["disclosed_rounds"]),
                "total_funding_usd": float(r["total_funding_usd"]),
            }
            for _, r in by_sector.iterrows()
        ],
        "by_stage_group": [
            {
                "stage_group": str(r["stage_group"]),
                "total_rounds": int(r["total_rounds"]),
                "disclosed_rounds": int(r["disclosed_rounds"]),
                "total_funding_usd": float(r["total_funding_usd"]),
            }
            for _, r in by_stage.iterrows()
        ],
    }


DASHBOARD_CACHE = compute_dashboard_data()


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.errorhandler(413)
def handle_payload_too_large(_err):
    return jsonify({"error": "Request body exceeds maximum allowed size (16 KB)."}), 413


@app.errorhandler(HTTPException)
def handle_http_exception(err):
    return jsonify({"error": err.description}), err.code


@app.errorhandler(Exception)
def handle_unexpected_error(err):
    app.logger.exception("Unhandled error: %s", err)
    return jsonify({"error": "Internal server error."}), 500


def parse_predict_payload(payload: Any) -> Tuple[Dict[str, Any], str]:
    """Validate and coerce prediction JSON payload; return (row_dict, error_message)."""
    if not isinstance(payload, dict) or len(payload) == 0:
        return {}, "Request body must be a non-empty JSON object."

    row: Dict[str, Any] = {}
    bounds = {
        "year": (2015, 2030),
        "founded_year": (1960, 2030),
        "quarter": (1, 4),
        "company_age": (0, 60),
        "investor_count": (0, 100),
    }

    for col in NUMERIC_COLS:
        raw_val = payload.get(col, NUMERIC_DEFAULTS[col])
        if raw_val is None or raw_val == "":
            raw_val = NUMERIC_DEFAULTS[col]
        if isinstance(raw_val, bool):
            return {}, f"Invalid numeric value for '{col}'."
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            return {}, f"Field '{col}' must be a valid number, got {raw_val!r}."
        lo, hi = bounds[col]
        if not (lo <= num_val <= hi):
            return {}, f"Field '{col}'={num_val} out of expected range [{lo}, {hi}]."
        row[col] = num_val

    for col in CATEGORICAL_COLS:
        raw_val = payload.get(col, "Unknown")
        if raw_val is None:
            row[col] = "Unknown"
        elif isinstance(raw_val, (dict, list)):
            return {}, f"Field '{col}' must be a string."
        else:
            cleaned = str(raw_val).strip()
            row[col] = cleaned if cleaned else "Unknown"

    return row, ""


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify({"status": "ok", "model_loaded": model is not None}), 200


@app.route("/api/metadata", methods=["GET"])
def api_metadata():
    task_a = METRICS["task_a"]
    return jsonify(
        {
            "dropdown_options": FEATURE_META["dropdown_options"],
            "numeric_defaults": FEATURE_META["numeric_defaults"],
            "city_to_zone": FEATURE_META["city_to_zone"],
            "stage_to_group": FEATURE_META["stage_to_group"],
            "target_labels": TIER_LABELS,
            "model_info": {
                "chosen_model": task_a["chosen_model"],
                "test_accuracy": task_a["test_2025_2026_model"]["accuracy"],
                "test_balanced_accuracy": task_a["test_2025_2026_model"]["balanced_accuracy"],
                "test_macro_f1": task_a["test_2025_2026_model"]["macro_f1"],
                "baseline_accuracy": task_a["test_2025_2026_baseline"]["accuracy"],
                "test_rows": task_a["splits"]["test_rows"],
            },
            "dataset_credit": METRICS["dataset"]["source"],
        }
    )


@app.route("/api/dashboard-data", methods=["GET"])
def api_dashboard_data():
    return jsonify(DASHBOARD_CACHE)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if model is None:
        return (
            jsonify(
                {
                    "error": "Model file model/model.joblib is missing. Run 'python ml/train_model.py' first."
                }
            ),
            503,
        )
    payload = request.get_json(silent=True)
    row, err = parse_predict_payload(payload)
    if err:
        return jsonify({"error": err}), 400

    input_df = pd.DataFrame([row])[NUMERIC_COLS + CATEGORICAL_COLS]
    pred_idx = int(model.predict(input_df)[0])
    proba = model.predict_proba(input_df)[0]

    probabilities = {
        TIER_LABELS[i]: round(float(proba[i]), 4) for i in range(len(TIER_LABELS))
    }
    return jsonify(
        {
            "predicted_tier": TIER_LABELS[pred_idx],
            "probabilities": probabilities,
            "input_used": row,
            "model": METRICS["task_a"]["chosen_model"],
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
