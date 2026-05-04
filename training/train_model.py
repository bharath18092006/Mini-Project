from datetime import datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "data.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

TARGET = "PM2.5"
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
HISTORICAL_KEY = "City"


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
        MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES + ["State", "Area Type", TARGET]
    ))
    for col in required_columns:
        if col not in df.columns:
            df[col] = np.nan if col in MODEL_NUMERIC_FEATURES + [TARGET] else "Unknown"

    df = df[required_columns]

    for col in MODEL_NUMERIC_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET]).reset_index(drop=True)

    for col in MODEL_NUMERIC_FEATURES:
        df[col] = df[col].fillna(df[col].median())

    for col in MODEL_CATEGORICAL_FEATURES + ["State", "Area Type"]:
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
    df["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    return df


def build_historical_priors(train_df: pd.DataFrame) -> dict:
    return {
        "global_mean": float(train_df[TARGET].mean()),
        "city_mean": train_df.groupby(HISTORICAL_KEY)[TARGET].mean().to_dict(),
        "month_mean": train_df.groupby("Month")[TARGET].mean().to_dict(),
        "year_mean": train_df.groupby("Year")[TARGET].mean().to_dict(),
        "city_month_mean": {
            f"{city}|||{month}": float(value)
            for (city, month), value in train_df.groupby([HISTORICAL_KEY, "Month"])[TARGET].mean().items()
        },
    }


def apply_historical_priors(df: pd.DataFrame, priors: dict) -> pd.DataFrame:
    df = df.copy()
    global_mean = priors["global_mean"]
    city_mean = priors["city_mean"]
    month_mean = priors["month_mean"]
    year_mean = priors["year_mean"]
    city_month_mean = priors["city_month_mean"]

    df["city_pm25_mean"] = df[HISTORICAL_KEY].map(city_mean).fillna(global_mean)
    df["month_pm25_mean"] = df["Month"].map(month_mean).fillna(global_mean)
    df["year_pm25_mean"] = df["Year"].map(year_mean).fillna(global_mean)
    df["city_month_pm25_mean"] = [
        city_month_mean.get(
            f"{city}|||{month}",
            city_mean.get(city, month_mean.get(month, global_mean)),
        )
        for city, month in zip(df[HISTORICAL_KEY], df["Month"])
    ]
    return df


def evaluate_model(model, x_train, x_test, y_train, y_test):
    started = perf_counter()
    model.fit(x_train, y_train)
    training_seconds = perf_counter() - started
    prediction = np.expm1(model.predict(x_test))
    observed = np.expm1(y_test)
    return {
        "r2": float(r2_score(observed, prediction)),
        "mae": float(mean_absolute_error(observed, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(observed, prediction))),
        "training_seconds": float(training_seconds),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH)
    df = add_engineered_features(prepare_dataset(raw_df))

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    priors = build_historical_priors(train_df)
    train_df = apply_historical_priors(train_df, priors)
    test_df = apply_historical_priors(test_df, priors)

    feature_train = train_df.drop(columns=[TARGET, "State", "Area Type"])
    feature_test = test_df.drop(columns=[TARGET, "State", "Area Type"])

    x_train = pd.get_dummies(
        feature_train,
        columns=MODEL_CATEGORICAL_FEATURES,
        drop_first=False,
    ).astype(float)
    x_test = pd.get_dummies(
        feature_test,
        columns=MODEL_CATEGORICAL_FEATURES,
        drop_first=False,
    ).astype(float)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)
    feature_columns = x_train.columns.tolist()
    numeric_columns = x_train.columns.tolist()

    y_train = np.log1p(train_df[TARGET])
    y_test = np.log1p(test_df[TARGET])

    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train[numeric_columns]),
        columns=numeric_columns,
        index=x_train.index,
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(x_test[numeric_columns]),
        columns=numeric_columns,
        index=x_test.index,
    )

    xgb_model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
    )
    rf_metrics = evaluate_model(xgb_model, x_train, x_test, y_train, y_test)

    algorithm_models = {
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=1,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=28,
            random_state=42,
            n_jobs=1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=60,
            random_state=42,
            n_jobs=1,
        ),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "KNN": KNeighborsRegressor(n_neighbors=7),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Linear Regression": LinearRegression(),
    }

    algorithms = {}
    scaled_algorithms = {"KNN", "Linear Regression"}
    for name, model in algorithm_models.items():
        train_input = x_train_scaled if name in scaled_algorithms else x_train
        test_input = x_test_scaled if name in scaled_algorithms else x_test
        metrics = evaluate_model(model, train_input, test_input, y_train, y_test)
        algorithms[name] = {
            "r2": round(metrics["r2"], 4),
            "mae": round(metrics["mae"], 4),
            "rmse": round(metrics["rmse"], 4),
            "training_seconds": round(metrics["training_seconds"], 2),
        }

    numeric_imputer = SimpleImputer(strategy="median")
    numeric_imputer.fit(df[MODEL_NUMERIC_FEATURES])
    numeric_fill_values = dict(zip(MODEL_NUMERIC_FEATURES, numeric_imputer.statistics_))

    model_artifact = {
        "model": xgb_model,
        "ensemble_models": {},
        "ensemble_weights": {},
        "model_name": "XGBoost (expanded pollutant feature set)",
        "feature_columns": feature_columns,
        "numeric_features": numeric_columns,
        "categorical_features": MODEL_CATEGORICAL_FEATURES,
        "model_numeric_features": MODEL_NUMERIC_FEATURES,
        "historical_priors": priors,
        "numeric_fill_values": numeric_fill_values,
        "uses_scaler": False,
        "metrics": {
            "r2": float(rf_metrics["r2"]),
            "mae": float(rf_metrics["mae"]),
            "rmse": float(rf_metrics["rmse"]),
            "accuracy_percent": max(0.0, min(100.0, float(rf_metrics["r2"] * 100))),
            "training_seconds": float(rf_metrics["training_seconds"]),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        },
        "algorithms": algorithms,
        "trained_at": datetime.utcnow().isoformat() + "Z",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_artifact, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("Model evaluation:")
    print(f"R2 Score: {rf_metrics['r2']:.4f}")
    print(f"MAE: {rf_metrics['mae']:.4f}")
    print(f"RMSE: {rf_metrics['rmse']:.4f}")
    print("Algorithms compared: Random Forest, Decision Tree, KNN, Gradient Boosting, Linear Regression")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved scaler to: {SCALER_PATH}")


if __name__ == "__main__":
    main()
