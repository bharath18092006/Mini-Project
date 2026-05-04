import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "data.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

TARGET = "PM2.5"
VISUAL_NUMERIC_FEATURES = ["SO2", "NO2", "Year", "Month"]
VISUAL_CATEGORICAL_FEATURES = ["State", "Area Type"]
MODEL_NUMERIC_FEATURES = [
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
    "AQI",
    "Year",
    "Month",
]
MODEL_CATEGORICAL_FEATURES = ["City", "AQI_Bucket"]


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "Year" not in df.columns or "Month" not in df.columns:
        if "Date" in df.columns:
            parsed = pd.to_datetime(df["Date"], errors="coerce")
            if "Year" not in df.columns:
                df["Year"] = parsed.dt.year
            if "Month" not in df.columns:
                df["Month"] = parsed.dt.month

    if "City" not in df.columns:
        df["City"] = "Unknown"
    if "AQI_Bucket" not in df.columns:
        df["AQI_Bucket"] = "Unknown"
    if "State" not in df.columns:
        df["State"] = df["City"]
    if "Area Type" not in df.columns:
        df["Area Type"] = "Urban"

    required_columns = list(dict.fromkeys(
        MODEL_NUMERIC_FEATURES
        + MODEL_CATEGORICAL_FEATURES
        + VISUAL_NUMERIC_FEATURES
        + VISUAL_CATEGORICAL_FEATURES
        + [TARGET]
    ))
    for col in required_columns:
        if col not in df.columns:
            df[col] = pd.NA if col in MODEL_NUMERIC_FEATURES + VISUAL_NUMERIC_FEATURES + [TARGET] else "Unknown"

    df = df[required_columns]

    for col in set(MODEL_NUMERIC_FEATURES + VISUAL_NUMERIC_FEATURES + [TARGET]):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET])

    for col in set(MODEL_NUMERIC_FEATURES + VISUAL_NUMERIC_FEATURES):
        df[col] = df[col].fillna(df[col].median())

    for col in MODEL_CATEGORICAL_FEATURES + VISUAL_CATEGORICAL_FEATURES:
        mode_value = df[col].mode(dropna=True)
        fallback = mode_value.iloc[0] if not mode_value.empty else "Unknown"
        df[col] = df[col].fillna(fallback).astype(str)

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pollutant_sum"] = df[["NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]].sum(axis=1)
    df["aromatic_sum"] = df[["Benzene", "Toluene", "Xylene"]].sum(axis=1)
    df["pm10_aqi_ratio"] = df["PM10"] / (df["AQI"] + 1e-6)
    df["nox_ratio"] = df["NOx"] / (df["NO2"] + 1e-6)
    df["month_sin"] = df["Month"].apply(lambda value: math.sin(2 * math.pi * value / 12.0))
    df["month_cos"] = df["Month"].apply(lambda value: math.cos(2 * math.pi * value / 12.0))
    return df


def apply_historical_priors(df: pd.DataFrame, priors: dict) -> pd.DataFrame:
    df = df.copy()
    global_mean = priors.get("global_mean", 0.0)
    city_mean = priors.get("city_mean", {})
    month_mean = priors.get("month_mean", {})
    year_mean = priors.get("year_mean", {})
    city_month_mean = priors.get("city_month_mean", {})

    df["city_pm25_mean"] = df["City"].map(city_mean).fillna(global_mean)
    df["month_pm25_mean"] = df["Month"].map(month_mean).fillna(global_mean)
    df["year_pm25_mean"] = df["Year"].map(year_mean).fillna(global_mean)
    df["city_month_pm25_mean"] = [
        city_month_mean.get(
            f"{city}|||{month}",
            city_mean.get(city, month_mean.get(month, global_mean)),
        )
        for city, month in zip(df["City"], df["Month"])
    ]
    return df


def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None, {}

    model_artifact = joblib.load(MODEL_PATH)
    scaler_artifact = joblib.load(SCALER_PATH)

    if isinstance(model_artifact, dict):
        return model_artifact.get("model"), scaler_artifact, model_artifact
    return None, None, {}


@app.context_processor
def inject_model_context():
    _, _, artifact = load_artifacts()
    return {
        "global_metrics": artifact.get("metrics", {}),
        "global_model_name": artifact.get("model_name", "Random Forest"),
    }


def classify_aqi(pm25_value: float):
    if pm25_value <= 30:
        return "Good", "Air quality is healthy with minimal health impact."
    if pm25_value <= 60:
        return "Satisfactory", "Acceptable quality with minor breathing discomfort for sensitive people."
    if pm25_value <= 90:
        return "Moderate", "Sensitive groups may experience breathing discomfort."
    if pm25_value <= 120:
        return "Poor", "Prolonged exposure can cause respiratory discomfort."
    if pm25_value <= 250:
        return "Very Poor", "Health warnings for vulnerable populations; reduce prolonged outdoor exposure."
    return "Severe", "High health risk for everyone. Avoid outdoor activity when possible."


def load_visualization_data():
    raw_df = pd.read_csv(DATA_PATH)
    df = prepare_dataset(raw_df)

    top_states = df.groupby("State")[TARGET].mean().sort_values(ascending=False).head(10)
    top_state_labels = top_states.index.tolist()
    top_state_df = (
        df[df["State"].isin(top_state_labels)]
        .groupby("State")[["SO2", "NO2", TARGET]]
        .mean()
        .reindex(top_state_labels)
        .round(2)
    )

    yearly_df = (
        df.groupby("Year")[["SO2", "NO2", TARGET]]
        .mean()
        .sort_index()
        .dropna()
        .round(2)
    )
    monthly_df = (
        df.groupby("Month")[["SO2", "NO2", TARGET]]
        .mean()
        .reindex(range(1, 13))
        .fillna(0)
        .round(2)
    )
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    avg_pollutants = {
        "SO2": round(float(df["SO2"].mean()), 2),
        "NO2": round(float(df["NO2"].mean()), 2),
        "PM2.5": round(float(df[TARGET].mean()), 2),
    }
    max_pollutants = {
        "SO2": round(float(df["SO2"].max()), 2),
        "NO2": round(float(df["NO2"].max()), 2),
        "PM2.5": round(float(df[TARGET].max()), 2),
    }

    radar_stats = {
        "SO2": [
            round(float(df["SO2"].mean()), 2),
            round(float(df["SO2"].median()), 2),
            round(float(df["SO2"].max()), 2),
            round(float(df["SO2"].min()), 2),
        ],
        "NO2": [
            round(float(df["NO2"].mean()), 2),
            round(float(df["NO2"].median()), 2),
            round(float(df["NO2"].max()), 2),
            round(float(df["NO2"].min()), 2),
        ],
        "PM2.5": [
            round(float(df[TARGET].mean()), 2),
            round(float(df[TARGET].median()), 2),
            round(float(df[TARGET].max()), 2),
            round(float(df[TARGET].min()), 2),
        ],
    }

    return {
        "top_states_labels": top_state_labels,
        "top_states_so2": top_state_df["SO2"].tolist(),
        "top_states_no2": top_state_df["NO2"].tolist(),
        "top_states_pm25": top_state_df[TARGET].tolist(),
        "year_labels": [int(year) for year in yearly_df.index.tolist()],
        "year_so2": yearly_df["SO2"].tolist(),
        "year_no2": yearly_df["NO2"].tolist(),
        "year_pm25": yearly_df[TARGET].tolist(),
        "month_labels": month_labels,
        "month_so2": monthly_df["SO2"].tolist(),
        "month_no2": monthly_df["NO2"].tolist(),
        "month_pm25": monthly_df[TARGET].tolist(),
        "avg_pollutants": avg_pollutants,
        "max_pollutants": max_pollutants,
        "radar_labels": ["Mean", "Median", "Max", "Min"],
        "radar_stats": radar_stats,
    }


def get_input_options():
    raw_df = pd.read_csv(DATA_PATH)
    df = prepare_dataset(raw_df)
    cities = sorted(df["City"].dropna().astype(str).unique().tolist())
    return cities


def get_default_inputs() -> dict:
    raw_df = pd.read_csv(DATA_PATH)
    df = prepare_dataset(raw_df)
    defaults = {
        feature: round(float(df[feature].median()), 2)
        for feature in MODEL_NUMERIC_FEATURES
    }
    defaults["Year"] = int(round(float(df["Year"].median())))
    defaults["Month"] = int(df["Month"].mode(dropna=True).iloc[0])
    defaults["City"] = str(df["City"].mode(dropna=True).iloc[0])
    return defaults


def infer_aqi_bucket(aqi_value: float) -> str:
    if aqi_value <= 50:
        return "Good"
    if aqi_value <= 100:
        return "Satisfactory"
    if aqi_value <= 200:
        return "Moderate"
    if aqi_value <= 300:
        return "Poor"
    if aqi_value <= 400:
        return "Very Poor"
    return "Severe"


def parse_payload(source: dict) -> dict:
    aqi_value = float(source["AQI"])
    return {
        "PM10": float(source["PM10"]),
        "NO": float(source["NO"]),
        "NO2": float(source["NO2"]),
        "NOx": float(source["NOx"]),
        "NH3": float(source["NH3"]),
        "CO": float(source["CO"]),
        "SO2": float(source["SO2"]),
        "O3": float(source["O3"]),
        "Benzene": float(source["Benzene"]),
        "Toluene": float(source["Toluene"]),
        "Xylene": float(source["Xylene"]),
        "AQI": aqi_value,
        "Year": int(source["Year"]),
        "Month": int(source["Month"]),
        "City": str(source["City"]),
        "AQI_Bucket": infer_aqi_bucket(aqi_value),
        "State": str(source["City"]),
        "Area Type": "Urban",
    }


def run_prediction(payload: dict):
    model, scaler, artifact = load_artifacts()
    if model is None or scaler is None:
        raise RuntimeError("Model artifacts missing. Run: python training/train_model.py")

    fill_values = artifact.get("numeric_fill_values", {})
    normalized_payload = payload.copy()
    for feature in artifact.get("model_numeric_features", MODEL_NUMERIC_FEATURES):
        normalized_payload[feature] = float(normalized_payload.get(feature, fill_values.get(feature, 0.0)))

    row_df = pd.DataFrame([normalized_payload])
    row_df = add_engineered_features(row_df)
    row_df = apply_historical_priors(row_df, artifact.get("historical_priors", {}))
    row_encoded = pd.get_dummies(row_df, columns=artifact.get("categorical_features", MODEL_CATEGORICAL_FEATURES), drop_first=False)

    feature_columns = artifact.get("feature_columns", row_encoded.columns.tolist())
    row_encoded = row_encoded.reindex(columns=feature_columns, fill_value=0).astype(float)

    numeric_features = artifact.get("numeric_features", MODEL_NUMERIC_FEATURES)
    if artifact.get("uses_scaler", True):
        row_encoded.loc[:, numeric_features] = scaler.transform(row_encoded[numeric_features])

    ensemble_models = artifact.get("ensemble_models", {})
    ensemble_weights = artifact.get("ensemble_weights", {})
    if ensemble_models and ensemble_weights:
        prediction_log = 0.0
        for model_name, ensemble_model in ensemble_models.items():
            prediction_log += float(ensemble_model.predict(row_encoded)[0]) * float(ensemble_weights.get(model_name, 0.0))
        prediction = float(math.expm1(prediction_log))
    else:
        prediction = float(model.predict(row_encoded)[0])
        if artifact.get("uses_scaler", True) is False:
            prediction = float(math.expm1(prediction))

    category, health = classify_aqi(prediction)
    composition = {
        "PM10": payload["PM10"],
        "NO": payload["NO"],
        "NO2": payload["NO2"],
        "NOx": payload["NOx"],
        "AQI": payload["AQI"],
    }

    return {
        "pm25": round(prediction, 2),
        "aqi_category": category,
        "health_message": health,
        "composition": composition,
    }


@app.route("/")
def home():
    _, _, artifact = load_artifacts()
    metrics = artifact.get("metrics", {})
    algorithms = artifact.get("algorithms", {})
    model_name = artifact.get("model_name", "Random Forest")
    return render_template(
        "index.html",
        active_page="home",
        metrics=metrics,
        algorithms=algorithms,
        model_name=model_name,
    )


@app.route("/about")
def about():
    _, _, artifact = load_artifacts()
    metrics = artifact.get("metrics", {})
    algorithms = artifact.get("algorithms", {})
    model_name = artifact.get("model_name", "Random Forest")
    ranked_algorithms = sorted(
        algorithms.items(),
        key=lambda item: item[1].get("r2", float("-inf")),
        reverse=True,
    )
    return render_template(
        "about.html",
        active_page="about",
        metrics=metrics,
        algorithms=algorithms,
        model_name=model_name,
        ranked_algorithms=ranked_algorithms,
    )


@app.route("/visualization")
def visualization():
    chart_data = load_visualization_data()
    return render_template(
        "visualization.html",
        active_page="visualization",
        chart_data=chart_data,
    )


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    cities = get_input_options()
    default_inputs = get_default_inputs()
    result = None
    error = None
    submitted = {}

    if request.method == "POST":
        submitted = request.form.to_dict()
        try:
            payload = parse_payload(submitted)
            result = run_prediction(payload)
        except Exception as exc:
            error = str(exc)

    return render_template(
        "prediction.html",
        active_page="prediction",
        cities=cities,
        default_inputs=default_inputs,
        result=result,
        error=error,
        submitted=submitted,
    )


@app.route("/predict", methods=["POST"])
def predict_api():
    source = request.get_json(silent=True) or request.form.to_dict()
    try:
        payload = parse_payload(source)
        result = run_prediction(payload)
        return jsonify({"success": True, "result": result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
