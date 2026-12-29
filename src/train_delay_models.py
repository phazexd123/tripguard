from pathlib import Path
import argparse
import json
import os
import tempfile
import zipfile

import joblib
import numpy as np
import pandas as pd
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_CANCEL_DIR = ROOT_DIR / "models" / "cancellation"
MODELS_DELAY_DIR = ROOT_DIR / "models" / "delay"
REPORTS_DIR = ROOT_DIR / "reports"

COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"

DELAY_ENCODERS_PATH = MODELS_DELAY_DIR / "delay_encoders.joblib"
DELAY_SCALER_PATH = MODELS_DELAY_DIR / "delay_scaler.joblib"
DELAY_META_PATH = MODELS_DELAY_DIR / "delay_meta.json"
DELAY_MLP_PATH = MODELS_DELAY_DIR / "delay_mlp_model.keras"
DELAY_TABNET_PATH = MODELS_DELAY_DIR / "delay_tabnet_model.zip"

NUM_COLS = [
    "lead_time_days",
    "scheduled_dep_hour",
    "day_of_week",
    "month",
    "distance_km",
    "historical_route_delay_rate",
    "taxi_congestion_index",
]
CAT_COLS = [
    "carrier",
    "origin",
    "destination",
    "weather_condition",
]
CAT_OPTIONS = {
    "carrier": ["GA", "JT", "ID", "QG", "SQ", "Other"],
    "origin": ["MLG", "SUB", "CGK", "DPS", "UPG", "Other"],
    "destination": ["CGK", "SUB", "DPS", "MLG", "KNO", "Other"],
    "weather_condition": ["Clear", "Cloudy", "Rain", "Thunderstorm", "Windy", "Other"],
}

MONTH_TO_NUM = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def resolve_hotel_csv() -> Path | None:
    for candidate in (
        DATA_RAW_DIR / "hotel_bookings.csv",
        ROOT_DIR / "data" / "Raw" / "hotel_bookings.csv",
    ):
        if candidate.exists():
            return candidate
    return None


def generate_synthetic_delay_data(n_rows: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "lead_time_days": rng.integers(0, 120, size=n_rows).astype(float),
        "scheduled_dep_hour": rng.integers(0, 24, size=n_rows).astype(float),
        "day_of_week": rng.integers(0, 7, size=n_rows).astype(float),
        "month": rng.integers(1, 13, size=n_rows).astype(float),
        "distance_km": rng.uniform(120, 2600, size=n_rows),
        "historical_route_delay_rate": rng.uniform(0.05, 0.75, size=n_rows),
        "taxi_congestion_index": rng.uniform(0.05, 0.98, size=n_rows),
        "carrier": rng.choice(CAT_OPTIONS["carrier"], size=n_rows),
        "origin": rng.choice(CAT_OPTIONS["origin"], size=n_rows),
        "destination": rng.choice(CAT_OPTIONS["destination"], size=n_rows),
        "weather_condition": rng.choice(CAT_OPTIONS["weather_condition"], size=n_rows),
    })

    weather_boost = df["weather_condition"].map({
        "Clear": -0.6,
        "Cloudy": -0.1,
        "Windy": 0.4,
        "Rain": 0.9,
        "Thunderstorm": 1.7,
        "Other": 0.1,
    }).fillna(0.0)

    peak_hour = ((df["scheduled_dep_hour"] >= 15) & (df["scheduled_dep_hour"] <= 20)).astype(float) * 0.65
    logits = (
        -1.6
        + 2.4 * df["historical_route_delay_rate"]
        + 1.8 * df["taxi_congestion_index"]
        + weather_boost
        + peak_hour
        + 0.0002 * df["distance_km"]
        + rng.normal(0, 0.35, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    df["is_delayed"] = (rng.random(n_rows) < probs).astype(int)
    return df


def build_hotel_proxy_delay_data(csv_path: Path, max_rows: int = 25000, seed: int = 42) -> pd.DataFrame:
    """Derives a schema-compatible training table grounded in hotel_bookings.csv.

    Note: hotel_bookings.csv is hotel reservation data, not flight telemetry;
    waiting-list and cancellation history are used as proxy signals.
    """
    raw = pd.read_csv(csv_path)
    if len(raw) > max_rows:
        raw = raw.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    month_series = raw.get("arrival_date_month", pd.Series(["July"] * len(raw))).map(MONTH_TO_NUM).fillna(7)
    week_series = pd.to_numeric(raw.get("arrival_date_week_number", 26), errors="coerce").fillna(26)
    lead_series = pd.to_numeric(raw.get("lead_time", 30), errors="coerce").fillna(30).clip(0, 365)
    wait_series = pd.to_numeric(raw.get("days_in_waiting_list", 0), errors="coerce").fillna(0)
    prev_cancel = pd.to_numeric(raw.get("previous_cancellations", 0), errors="coerce").fillna(0)
    adr_series = pd.to_numeric(raw.get("adr", 100), errors="coerce").fillna(100).clip(20, 600)
    is_canceled = pd.to_numeric(raw.get("is_canceled", 0), errors="coerce").fillna(0).astype(int)

    segment_map = {
        "Online TA": "GA",
        "Offline TA/TO": "JT",
        "Groups": "ID",
        "Direct": "QG",
        "Corporate": "SQ",
    }
    carrier = raw.get("market_segment", pd.Series(["Other"] * len(raw))).astype(str).map(
        lambda s: segment_map.get(s, "Other")
    )

    hotel_col = raw.get("hotel", pd.Series(["City Hotel"] * len(raw))).astype(str)
    origin = np.where(hotel_col == "Resort Hotel", "DPS", "CGK")
    destination = np.where(hotel_col == "Resort Hotel", "SUB", "MLG")

    weather_choices = np.array(CAT_OPTIONS["weather_condition"])
    weather_probs = np.where(
        month_series.isin([11, 12, 1, 2, 3]),
        0.55,
        0.20,
    )
    weather_condition = np.where(
        rng.random(len(raw)) < weather_probs,
        rng.choice(["Rain", "Thunderstorm", "Cloudy"], size=len(raw)),
        rng.choice(["Clear", "Windy"], size=len(raw)),
    )

    hist_rate = np.clip(0.12 + 0.08 * np.minimum(prev_cancel, 5) + 0.15 * is_canceled, 0.05, 0.85)
    taxi_idx = np.clip(0.20 + (wait_series / 30.0) * 0.55 + rng.uniform(0, 0.25, size=len(raw)), 0.05, 0.98)

    df = pd.DataFrame({
        "lead_time_days": lead_series.astype(float),
        "scheduled_dep_hour": ((week_series * 3 + (adr_series % 12)) % 24).astype(float),
        "day_of_week": (week_series % 7).astype(float),
        "month": month_series.astype(float),
        "distance_km": (250.0 + adr_series * 4.0).clip(120, 2600).astype(float),
        "historical_route_delay_rate": hist_rate.astype(float),
        "taxi_congestion_index": taxi_idx.astype(float),
        "carrier": carrier,
        "origin": origin,
        "destination": destination,
        "weather_condition": pd.Series(weather_condition, index=raw.index),
    })

    weather_boost = df["weather_condition"].map({
        "Clear": -0.5,
        "Cloudy": -0.1,
        "Windy": 0.35,
        "Rain": 0.85,
        "Thunderstorm": 1.5,
        "Other": 0.0,
    }).fillna(0.0)
    logits = -1.2 + 2.1 * df["historical_route_delay_rate"] + 1.4 * df["taxi_congestion_index"] + weather_boost
    probs = 1.0 / (1.0 + np.exp(-logits))
    df["is_delayed"] = ((is_canceled == 1) | (rng.random(len(raw)) < probs * 0.65)).astype(int)
    return df


def build_mlp(input_dim: int) -> keras.Model:
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(256, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name="tripguard_delay_mlp")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser(description="Train TripGuard delay models.")
    parser.add_argument(
        "--source",
        choices=["auto", "hotel_proxy", "synthetic"],
        default="auto",
        help="Use hotel_bookings.csv proxy features when available, or synthetic data.",
    )
    args = parser.parse_args()

    MODELS_DELAY_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    hotel_csv = resolve_hotel_csv()
    if args.source == "synthetic" or (args.source == "auto" and hotel_csv is None):
        df = generate_synthetic_delay_data()
        source_label = "synthetic_flight_generator"
    else:
        df = build_hotel_proxy_delay_data(hotel_csv)
        source_label = f"hotel_bookings_proxy:{hotel_csv.relative_to(ROOT_DIR)}"

    encoders = {}
    cat_dims = []
    cat_encoded = []
    for col in CAT_COLS:
        le = LabelEncoder()
        vals = df[col].astype(str).tolist()
        le.fit(vals + ["__UNK__"])
        codes = le.transform(vals)
        encoders[col] = le
        cat_dims.append(len(le.classes_))
        cat_encoded.append(codes)

    cat_matrix = np.column_stack(cat_encoded).astype(np.float32)
    num_matrix = df[NUM_COLS].values.astype(np.float32)
    y = df["is_delayed"].values.astype(int)

    X_train_num, X_test_num, X_train_cat, X_test_cat, y_train, y_test = train_test_split(
        num_matrix, cat_matrix, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_num_s = scaler.fit_transform(X_train_num).astype(np.float32)
    X_test_num_s = scaler.transform(X_test_num).astype(np.float32)

    X_train = np.hstack([X_train_num_s, X_train_cat]).astype(np.float32)
    X_test = np.hstack([X_test_num_s, X_test_cat]).astype(np.float32)

    mlp = build_mlp(X_train.shape[1])
    mlp.fit(X_train, y_train, epochs=8, batch_size=256, verbose=0)
    mlp_probs = mlp.predict(X_test, verbose=0).reshape(-1)
    mlp.save(DELAY_MLP_PATH)

    cat_idxs = list(range(len(NUM_COLS), len(NUM_COLS) + len(CAT_COLS)))
    tabnet = TabNetClassifier(
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        cat_emb_dim=[2] * len(CAT_COLS),
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        seed=42,
        verbose=0,
    )
    tabnet.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        max_epochs=15,
        patience=5,
        batch_size=256,
    )
    tab_probs = tabnet.predict_proba(X_test)[:, 1]

    with tempfile.TemporaryDirectory() as td:
        saved_prefix = os.path.join(td, "tabnet_save")
        saved_zip = tabnet.save_model(saved_prefix)
        with zipfile.ZipFile(saved_zip) as src_zf, zipfile.ZipFile(DELAY_TABNET_PATH, "w") as dst_zf:
            for name in src_zf.namelist():
                dst_zf.writestr(os.path.basename(name), src_zf.read(name))

    joblib.dump(scaler, DELAY_SCALER_PATH)
    joblib.dump(encoders, DELAY_ENCODERS_PATH)

    mlp_metrics = compute_metrics(y_test, mlp_probs)
    tab_metrics = compute_metrics(y_test, tab_probs)

    meta = {
        "data_source": source_label,
        "rows_used": int(len(df)),
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "mlp_auc": mlp_metrics["auc"],
        "mlp_acc": mlp_metrics["accuracy"],
        "tabnet_auc": tab_metrics["auc"],
        "tabnet_acc": tab_metrics["accuracy"],
        "metrics": {
            "delay_mlp": mlp_metrics,
            "delay_tabnet": tab_metrics,
        },
    }
    DELAY_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    comparison_df = pd.DataFrame([
        {"model": "delay_mlp", "data_source": source_label, **mlp_metrics},
        {"model": "delay_tabnet", "data_source": source_label, **tab_metrics},
    ])
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

    print("Saved delay artifacts successfully:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()