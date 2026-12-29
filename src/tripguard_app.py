from pathlib import Path
import json
import os
import tempfile
import zipfile

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pytorch_tabnet.tab_model import TabNetClassifier

KERAS_LOAD_MODEL = None
KERAS_INPUT = None
KERAS_LAYERS = None
KERAS_MODEL_CLS = None
KERAS_BACKEND = "unavailable"
KERAS_IMPORT_ERROR = None

try:
    import tf_keras as _k

    KERAS_LOAD_MODEL = _k.models.load_model
    KERAS_INPUT = _k.Input
    KERAS_LAYERS = _k.layers
    KERAS_MODEL_CLS = _k.Model
    KERAS_BACKEND = "tf_keras"
except Exception as e1:
    try:
        from tensorflow import keras as _k

        KERAS_LOAD_MODEL = _k.models.load_model
        KERAS_INPUT = _k.Input
        KERAS_LAYERS = _k.layers
        KERAS_MODEL_CLS = _k.Model
        KERAS_BACKEND = "tensorflow.keras"
    except Exception as e2:
        KERAS_IMPORT_ERROR = f"tf_keras: {e1} | tf.keras: {e2}"


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_CANCEL_DIR = ROOT_DIR / "models" / "cancellation"
MODELS_DELAY_DIR = ROOT_DIR / "models" / "delay"
REPORTS_DIR = ROOT_DIR / "reports"

HOTEL_CSV_PATH = DATA_RAW_DIR / "hotel_bookings.csv"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"

CANCEL_ENCODERS_PATH = MODELS_CANCEL_DIR / "encoders.joblib"
CANCEL_SCALER_PATH = MODELS_CANCEL_DIR / "scaler.joblib"
CANCEL_MLP_PATH = MODELS_CANCEL_DIR / "mlp_tripguard_model.keras"
CANCEL_TABNET_PATH = MODELS_CANCEL_DIR / "tabnet_tripguard_model.zip"

DELAY_ENCODERS_PATH = MODELS_DELAY_DIR / "delay_encoders.joblib"
DELAY_SCALER_PATH = MODELS_DELAY_DIR / "delay_scaler.joblib"
DELAY_META_PATH = MODELS_DELAY_DIR / "delay_meta.json"
DELAY_MLP_PATH = MODELS_DELAY_DIR / "delay_mlp_model.keras"
DELAY_TABNET_PATH = MODELS_DELAY_DIR / "delay_tabnet_model.zip"


def format_label(col: str) -> str:
    if col == "adr":
        return "ADR"
    return col.replace("_", " ").strip().title()


def get_step(col: str) -> float:
    if col in {"historical_route_delay_rate", "taxi_congestion_index"}:
        return 0.05
    return 1.0


st.set_page_config(
    page_title="TripGuard ML // HUD",
    page_icon="✈️",
    layout="wide",
)

st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&display=swap');

  .stApp, [data-testid="stAppViewContainer"] {
    background-color: #030706 !important;
    background-image:
      linear-gradient(rgba(16, 185, 129, 0.045) 1px, transparent 1px),
      linear-gradient(90deg, rgba(16, 185, 129, 0.045) 1px, transparent 1px) !important;
    background-size: 28px 28px !important;
    color: #c8e6d9 !important;
    font-family: 'JetBrains Mono', monospace !important;
  }

  [data-testid="stHeader"] {
    background: transparent !important;
  }

  section[data-testid="stSidebar"] {
    background-color: #040907 !important;
    border-right: 1px solid rgba(16, 185, 129, 0.28) !important;
  }
  section[data-testid="stSidebar"] .stMarkdown,
  section[data-testid="stSidebar"] .stCaption,
  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] .stSelectbox,
  section[data-testid="stSidebar"] .stSlider,
  section[data-testid="stSidebar"] button:not([data-testid="stSidebarCollapseButton"]) {
    font-family: 'JetBrains Mono', monospace !important;
    color: #b7dfd0 !important;
  }

  [data-testid="stSidebarCollapseButton"] {
    overflow: hidden;
    max-width: 2.5rem;
  }
  [data-testid="stSidebarCollapseButton"] span,
  [data-testid="stSidebarCollapseButton"] i,
  [data-testid="collapsedControl"] span,
  [data-testid="collapsedControl"] i,
  [data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    font-variant-ligatures: normal !important;
  }

  h1, h2, h3, label, .stMarkdown p, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: 0.03em;
  }

  .tg-hud-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 18px;
    background: rgba(5, 15, 11, 0.92);
    border: 1px solid rgba(16, 185, 129, 0.45);
    border-radius: 2px;
    margin-bottom: 14px;
    box-shadow: 0 0 20px rgba(16, 185, 129, 0.12);
  }
  .tg-hud-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #6ee7b7;
    text-transform: uppercase;
    margin: 0;
  }
  .tg-hud-sub {
    font-size: 0.76rem;
    color: #7ca897;
    margin-top: 4px;
  }
  .tg-exec-pill {
    padding: 6px 12px;
    border: 1px solid #10b981;
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    font-size: 0.75rem;
    font-weight: 700;
    border-radius: 2px;
    text-transform: uppercase;
  }

  .tg-kpi-card {
    background: linear-gradient(180deg, rgba(6, 20, 15, 0.94), rgba(4, 12, 9, 0.97));
    border: 1px solid #10b981;
    box-shadow: 0 0 16px rgba(16, 185, 129, 0.14), inset 0 0 10px rgba(16, 185, 129, 0.06);
    padding: 14px 16px;
    border-radius: 2px;
    margin-bottom: 12px;
  }
  .tg-kpi-card.cyan {
    border-color: #06b6d4;
    box-shadow: 0 0 16px rgba(6, 182, 212, 0.14), inset 0 0 10px rgba(6, 182, 212, 0.06);
  }
  .tg-kpi-card.amber {
    border-color: #f59e0b;
    box-shadow: 0 0 16px rgba(245, 158, 11, 0.14), inset 0 0 10px rgba(245, 158, 11, 0.06);
  }
  .tg-kpi-title {
    font-size: 0.7rem;
    color: #7ca897;
    text-transform: uppercase;
    margin-bottom: 6px;
  }
  .tg-kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #ecfdf5;
    line-height: 1.15;
  }
  .tg-badge {
    display: inline-block;
    margin-top: 8px;
    padding: 2px 7px;
    font-size: 0.68rem;
    border-radius: 2px;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid #10b981;
    color: #6ee7b7;
  }
  .tg-badge.cyan {
    background: rgba(6, 182, 212, 0.15);
    border-color: #06b6d4;
    color: #67e8f9;
  }
  .tg-badge.amber {
    background: rgba(245, 158, 11, 0.15);
    border-color: #f59e0b;
    color: #fcd34d;
  }

  .tg-panel {
    background: rgba(4, 12, 9, 0.92);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 2px;
    padding: 14px 16px;
    margin-bottom: 12px;
  }
  .tg-panel-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #6ee7b7;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(16, 185, 129, 0.22);
    padding-bottom: 6px;
    margin-bottom: 10px;
  }

  div[data-testid="stExpander"],
  div[data-testid="stForm"] {
    background-color: rgba(4, 12, 9, 0.92) !important;
    border: 1px solid rgba(16, 185, 129, 0.35) !important;
    border-radius: 2px !important;
  }

  [data-testid="stForm"] input,
  [data-testid="stForm"] div[data-baseweb="select"] > div,
  section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #07110d !important;
    border-color: rgba(16, 185, 129, 0.35) !important;
    border-radius: 2px !important;
    color: #d1fae5 !important;
  }

  div.stButton > button,
  div.stFormSubmitButton > button {
    background-color: rgba(16, 185, 129, 0.16) !important;
    border: 1px solid #10b981 !important;
    color: #6ee7b7 !important;
    border-radius: 2px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  div.stButton > button:hover,
  div.stFormSubmitButton > button:hover {
    background-color: #10b981 !important;
    color: #030706 !important;
  }

  button[data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace !important;
    text-transform: uppercase;
    border-radius: 2px !important;
    color: #7ca897 !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: #6ee7b7 !important;
    background: rgba(16, 185, 129, 0.14) !important;
    border-bottom: 2px solid #10b981 !important;
  }

  .block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2rem !important;
  }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
CANCEL_NUM_COLS = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]
CANCEL_CAT_COLS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]
CANCEL_DEFAULTS = {
    "lead_time": 90.0,
    "arrival_date_year": 2026.0,
    "arrival_date_week_number": 26.0,
    "arrival_date_day_of_month": 15.0,
    "stays_in_weekend_nights": 1.0,
    "stays_in_week_nights": 2.0,
    "adults": 2.0,
    "children": 0.0,
    "babies": 0.0,
    "previous_cancellations": 0.0,
    "previous_bookings_not_canceled": 0.0,
    "booking_changes": 0.0,
    "days_in_waiting_list": 0.0,
    "adr": 105.0,
    "required_car_parking_spaces": 0.0,
    "total_of_special_requests": 1.0,
}
CANCEL_HIGH_RISK = {
    "lead_time": 365.0,
    "arrival_date_year": 2017.0,
    "arrival_date_week_number": 30.0,
    "arrival_date_day_of_month": 15.0,
    "stays_in_weekend_nights": 2.0,
    "stays_in_week_nights": 5.0,
    "adults": 2.0,
    "children": 0.0,
    "babies": 0.0,
    "previous_cancellations": 5.0,
    "previous_bookings_not_canceled": 0.0,
    "booking_changes": 0.0,
    "days_in_waiting_list": 10.0,
    "adr": 180.0,
    "required_car_parking_spaces": 0.0,
    "total_of_special_requests": 0.0,
}
CANCEL_OPTIONS = {
    "hotel": ["City Hotel", "Resort Hotel", "Other"],
    "arrival_date_month": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December", "Other",
    ],
    "meal": ["BB", "FB", "HB", "SC", "Undefined", "Other"],
    "market_segment": [
        "Online TA", "Offline TA/TO", "Groups", "Direct",
        "Corporate", "Complementary", "Aviation", "Undefined", "Other",
    ],
    "distribution_channel": ["TA/TO", "Direct", "Corporate", "GDS", "Undefined", "Other"],
    "reserved_room_type": ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P", "Other"],
    "deposit_type": ["No Deposit", "Non Refund", "Refundable", "Other"],
    "customer_type": ["Transient", "Transient-Party", "Contract", "Group", "Other"],
}

DELAY_NUM_COLS = [
    "lead_time_days",
    "scheduled_dep_hour",
    "day_of_week",
    "month",
    "distance_km",
    "historical_route_delay_rate",
    "taxi_congestion_index",
]
DELAY_CAT_COLS = [
    "carrier",
    "origin",
    "destination",
    "weather_condition",
]
DELAY_DEFAULTS = {
    "lead_time_days": 21.0,
    "scheduled_dep_hour": 16.0,
    "day_of_week": 4.0,
    "month": 12.0,
    "distance_km": 620.0,
    "historical_route_delay_rate": 0.24,
    "taxi_congestion_index": 0.55,
}
DELAY_OPTIONS = {
    "carrier": ["GA", "JT", "ID", "QG", "SQ", "Other"],
    "origin": ["MLG", "SUB", "CGK", "DPS", "UPG", "Other"],
    "destination": ["CGK", "SUB", "DPS", "MLG", "KNO", "Other"],
    "weather_condition": ["Clear", "Cloudy", "Rain", "Thunderstorm", "Windy", "Other"],
}


# ---------------------------------------------------------------------------
# Cached Artifact Loaders (zero training on startup)
# ---------------------------------------------------------------------------
def _mlp_fallback(input_dim: int):
    if KERAS_INPUT is None or KERAS_LAYERS is None or KERAS_MODEL_CLS is None:
        raise RuntimeError(KERAS_IMPORT_ERROR or "Keras layers unavailable")
    inp = KERAS_INPUT(shape=(input_dim,))
    x = KERAS_LAYERS.Dense(256, activation="relu")(inp)
    x = KERAS_LAYERS.BatchNormalization()(x)
    x = KERAS_LAYERS.Dropout(0.3)(x)
    x = KERAS_LAYERS.Dense(128, activation="relu")(x)
    x = KERAS_LAYERS.BatchNormalization()(x)
    x = KERAS_LAYERS.Dropout(0.2)(x)
    x = KERAS_LAYERS.Dense(64, activation="relu")(x)
    out = KERAS_LAYERS.Dense(1, activation="sigmoid")(x)
    return KERAS_MODEL_CLS(inp, out)


@st.cache_resource(show_spinner=False)
def load_mlp(path: str | Path, input_dim: int):
    path_str = str(path)
    if not os.path.exists(path_str):
        return None, f"Missing {path_str}"
    if KERAS_LOAD_MODEL is None:
        return None, f"Keras unavailable ({KERAS_IMPORT_ERROR})"
    try:
        return KERAS_LOAD_MODEL(path_str, compile=False), None
    except Exception as primary_err:
        try:
            model = _mlp_fallback(input_dim)
            with zipfile.ZipFile(path_str) as zf:
                if "model.weights.h5" in zf.namelist():
                    with tempfile.TemporaryDirectory() as td:
                        wp = os.path.join(td, "model.weights.h5")
                        with open(wp, "wb") as f:
                            f.write(zf.read("model.weights.h5"))
                        model.load_weights(wp)
                        return model, None
        except Exception as fallback_err:
            return None, f"{primary_err} | fallback: {fallback_err}"
    return None, f"Unable to load {path_str}"


@st.cache_resource(show_spinner=False)
def load_tabnet(path: str | Path):
    path_str = str(path)
    if not os.path.exists(path_str):
        return None, f"Missing {path_str}"
    try:
        with zipfile.ZipFile(path_str) as zf:
            names = set(zf.namelist())
            if "model_params.json" not in names or "network.pt" not in names:
                return None, f"Invalid TabNet zip contents: {sorted(names)}"
            params = json.loads(zf.read("model_params.json").decode("utf-8"))

        init_params = dict(params.get("init_params", {}))
        init_params["device_name"] = "cpu"
        clf = TabNetClassifier(**init_params)

        errors = []
        try:
            clf.load_model(path_str)
            return clf, None
        except Exception as e:
            errors.append(f"direct: {e}")

        with zipfile.ZipFile(path_str) as zf, tempfile.TemporaryDirectory() as td:
            bundle = os.path.join(td, "tabnet.zip")
            with zipfile.ZipFile(bundle, "w") as out:
                out.writestr("model_params.json", zf.read("model_params.json"))
                out.writestr("network.pt", zf.read("network.pt"))
            try:
                clf.load_model(bundle)
                return clf, None
            except Exception as e:
                errors.append(f"bundle: {e}")

            prefix = os.path.join(td, "tabnet")
            try:
                clf.load_model(prefix)
                return clf, None
            except Exception as e:
                errors.append(f"prefix: {e}")

        return None, " | ".join(errors)
    except Exception as e:
        return None, str(e)


@st.cache_resource(show_spinner=False)
def load_joblib(path: str | Path):
    path_str = str(path)
    if os.path.exists(path_str):
        try:
            return joblib.load(path_str), None
        except Exception as e:
            return None, str(e)
    return None, f"Missing {path_str}"


@st.cache_data(show_spinner=False)
def load_csv(path: str | Path):
    path_str = str(path)
    return pd.read_csv(path_str) if os.path.exists(path_str) else None


@st.cache_data(show_spinner=False)
def load_json(path: str | Path) -> dict:
    path_str = str(path)
    if not os.path.exists(path_str):
        return {}
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_features(row: dict, num_cols: list, cat_cols: list, options: dict, scaler, encoders, country_key=None):
    nums = np.array([[float(row[c]) for c in num_cols]], dtype=np.float32)
    if scaler is not None:
        expected_n = getattr(scaler, "n_features_in_", nums.shape[1])
        if nums.shape[1] == expected_n:
            nums = scaler.transform(nums).astype(np.float32)

    cats = []
    for col in cat_cols:
        val = row[col]
        if encoders and col in encoders and hasattr(encoders[col], "classes_"):
            le = encoders[col]
            classes = list(le.classes_)
            s = str(val)
            if s in classes:
                code = int(le.transform([s])[0])
            elif "Other" in classes:
                code = int(le.transform(["Other"])[0])
            elif "Unknown" in classes:
                code = int(le.transform(["Unknown"])[0])
            else:
                code = 0
            max_idx = max(0, len(classes) - 1)
            code = int(np.clip(code, 0, max_idx))
        elif country_key and col == country_key:
            code = int(val)
        else:
            opts = options.get(col, [])
            code = opts.index(val) if val in opts else 0
        cats.append(float(code))

    cat_arr = np.array([cats], dtype=np.float32)
    X = np.hstack([nums, cat_arr]).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _mlp_raw_predict(mlp, X: np.ndarray) -> np.ndarray:
    try:
        out = mlp.predict(X, verbose=0)
        arr = np.asarray(out, dtype=np.float64)
        if np.any(arr != 0):
            return arr
    except Exception:
        pass
    if callable(mlp):
        return np.asarray(mlp(X, training=False), dtype=np.float64)
    return np.asarray(mlp.predict(X, verbose=0), dtype=np.float64)


def predict_probs(X: np.ndarray, tabnet, mlp, mode: str, threshold: float, return_raw: bool = False):
    scores = {}
    raw_debug = {}
    errors = []
    if tabnet is not None:
        try:
            proba = np.asarray(tabnet.predict_proba(X), dtype=np.float64)
            raw_debug["TabNet"] = proba.tolist()
            if proba.ndim == 2 and proba.shape[1] >= 2:
                scores["TabNet"] = float(np.clip(proba[0, 1], 0.0, 1.0))
            else:
                scores["TabNet"] = float(np.clip(proba.reshape(-1)[0], 0.0, 1.0))
        except Exception as e:
            errors.append(f"TabNet: {e}")
    if mlp is not None:
        try:
            pred_arr = _mlp_raw_predict(mlp, X)
            raw_debug["MLP"] = pred_arr.tolist()
            flat = pred_arr.reshape(-1)
            scores["MLP"] = float(np.clip(flat[0], 0.0, 1.0))
        except Exception as e:
            errors.append(f"MLP: {e}")
    if errors:
        st.warning("Model inference warning: " + " | ".join(errors))
    if not scores:
        return (None, None, scores, raw_debug) if return_raw else (None, None, scores)

    if mode == "Ensemble" and len(scores) > 1:
        prob = float(np.mean(list(scores.values())))
    elif mode in scores:
        prob = float(scores[mode])
    else:
        st.caption(f"Requested mode `{mode}` unavailable; falling back to available model(s).")
        prob = float(np.mean(list(scores.values())))
    pred = int(prob >= threshold)
    return (prob, pred, scores, raw_debug) if return_raw else (prob, pred, scores)


# ---------------------------------------------------------------------------
# Load Artifacts
# ---------------------------------------------------------------------------
c_mlp, c_mlp_err = load_mlp(CANCEL_MLP_PATH, len(CANCEL_NUM_COLS) + len(CANCEL_CAT_COLS))
c_tab, c_tab_err = load_tabnet(CANCEL_TABNET_PATH)
c_scaler, c_scaler_err = load_joblib(CANCEL_SCALER_PATH)
c_enc, c_enc_err = load_joblib(CANCEL_ENCODERS_PATH)

d_mlp, d_mlp_err = load_mlp(DELAY_MLP_PATH, len(DELAY_NUM_COLS) + len(DELAY_CAT_COLS))
d_tab, d_tab_err = load_tabnet(DELAY_TABNET_PATH)
d_scaler, d_scaler_err = load_joblib(DELAY_SCALER_PATH)
d_enc, d_enc_err = load_joblib(DELAY_ENCODERS_PATH)

delay_meta = load_json(DELAY_META_PATH)
bench_df = load_csv(COMPARISON_CSV_PATH)


# ---------------------------------------------------------------------------
# Sidebar (Terminal Nav + System Identity)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### `root@TRIPGUARD:~#`")
    st.caption("STATUS: ONLINE")
    st.markdown("---")
    model_mode = st.selectbox("Inference Mode", ["Ensemble", "TabNet", "MLP"])
    threshold = st.slider("Decision Threshold", 0.10, 0.90, 0.50, 0.05)
    debug_mode = st.checkbox("Show Tensor Debug", value=True)


# ---------------------------------------------------------------------------
# Top HUD Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="tg-hud-header">
        <div>
            <div class="tg-hud-title">SYSTEM_OVERVIEW // TRIPGUARD_ML</div>
            <div class="tg-hud-sub">STATUS: ONLINE | PIPELINE: CANCEL + DELAY_PROXY | STATIC_ARTIFACTS</div>
        </div>
        <div class="tg-exec-pill">&gt; EXECUTE_INFERENCE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Top KPI Cards (Emerald / Cyan / Amber)
# ---------------------------------------------------------------------------
cancel_loaded_count = int(c_tab is not None) + int(c_mlp is not None)
delay_loaded_count = int(d_tab is not None) + int(d_mlp is not None)
if delay_loaded_count == 2:
    delay_status_label = "READY"
    delay_badge = "TABNET + MLP LOADED"
elif delay_loaded_count == 1:
    delay_status_label = "DEGRADED"
    delay_badge = "PARTIAL ENGINE"
else:
    delay_status_label = "STANDBY"
    delay_badge = "NO MODELS LOADED"

tabnet_auc = delay_meta.get("tabnet_auc")
mlp_auc = delay_meta.get("mlp_auc")
tabnet_auc_str = f"{tabnet_auc * 100:.2f}%" if isinstance(tabnet_auc, (int, float)) else "N/A"
mlp_auc_str = f"{mlp_auc * 100:.2f}%" if isinstance(mlp_auc, (int, float)) else "N/A"

k1, k2, k3 = st.columns(3)
with k1:
    st.markdown(
        f"""
        <div class="tg-kpi-card">
            <div class="tg-kpi-title">DELAY_TABNET_AUC</div>
            <div class="tg-kpi-value">{tabnet_auc_str}</div>
            <span class="tg-badge">ARCH: TABNET // PROXY</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="tg-kpi-card cyan">
            <div class="tg-kpi-title">DELAY_MLP_AUC</div>
            <div class="tg-kpi-value">{mlp_auc_str}</div>
            <span class="tg-badge cyan">ARCH: KERAS_MLP</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="tg-kpi-card amber">
            <div class="tg-kpi-title">DELAY_ENGINE_STATUS</div>
            <div class="tg-kpi-value">{delay_status_label}</div>
            <span class="tg-badge amber">{delay_badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main Split Layout: TX_LOGS / Console (Left) + SYS_PREFS (Right)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([2.35, 1.0], gap="medium")

with left_col:
    if bench_df is not None:
        with st.expander("TX_LOGS // Benchmark (`reports/model_comparison.csv`)", expanded=False):
            st.dataframe(bench_df, use_container_width=True)

    tab_cancel, tab_delay = st.tabs(["Cancellation Risk", "Delay Risk"])

    with tab_cancel:
        if cancel_loaded_count < 2:
            c_errs = [e for e in (c_tab_err, c_mlp_err, c_scaler_err, c_enc_err) if e]
            st.caption(
                f"Cancellation models loaded: {cancel_loaded_count}/2"
                + (f" — {' | '.join(c_errs)}" if c_errs else "")
            )

        preset_col1, preset_col2 = st.columns([1, 3])
        with preset_col1:
            if st.button("Load High-Risk Preset"):
                for k, v in CANCEL_HIGH_RISK.items():
                    st.session_state[f"cn_{k}"] = float(v)
                st.session_state["cc_deposit_type"] = "Non Refund"
                st.session_state["cc_market_segment"] = "Groups"
                st.session_state["cc_customer_type"] = "Transient-Party"
                st.rerun()

        with st.form("cancel_form"):
            cols = st.columns(3)
            row = {}
            with cols[0]:
                for col in CANCEL_NUM_COLS[:8]:
                    row[col] = st.number_input(
                        format_label(col),
                        value=float(CANCEL_DEFAULTS[col]),
                        step=1.0,
                        key=f"cn_{col}",
                    )
            with cols[1]:
                for col in CANCEL_NUM_COLS[8:]:
                    row[col] = st.number_input(
                        format_label(col),
                        value=float(CANCEL_DEFAULTS[col]),
                        step=1.0,
                        key=f"cn_{col}",
                    )
            with cols[2]:
                for col in CANCEL_CAT_COLS:
                    if col == "country":
                        row[col] = st.number_input("Country (0-177)", min_value=0, max_value=177, value=0, step=1, key="cc_country")
                    else:
                        opts = list(c_enc[col].classes_) if (c_enc and col in c_enc) else CANCEL_OPTIONS[col]
                        row[col] = st.selectbox(format_label(col), opts, key=f"cc_{col}")
            go_cancel = st.form_submit_button("Predict Cancellation", type="primary")

        if go_cancel:
            X = build_features(row, CANCEL_NUM_COLS, CANCEL_CAT_COLS, CANCEL_OPTIONS, c_scaler, c_enc, "country")
            prob, pred, scores, raw_debug = predict_probs(X, c_tab, c_mlp, model_mode, threshold, return_raw=True)
            if prob is None:
                errs = [e for e in (c_tab_err, c_mlp_err, c_scaler_err, c_enc_err) if e]
                st.error("No cancellation models available. " + (" | ".join(errs) if errs else ""))
            else:
                m1, m2 = st.columns(2)
                m1.metric("Prediction", "Canceled (1)" if pred else "Not Canceled (0)")
                m2.metric("Probability", f"{prob:.2%}")
                st.dataframe(
                    pd.DataFrame([{"Model": k, "Probability": f"{v:.6f}"} for k, v in scores.items()]),
                    use_container_width=True,
                )
            if debug_mode:
                with st.expander("Debug // Cancellation Tensor & Raw Outputs", expanded=True):
                    st.write(
                        {
                            "X_shape": list(X.shape),
                            "X_min": float(X.min()),
                            "X_max": float(X.max()),
                            "X_mean": float(X.mean()),
                            "scaler_n_features_in": getattr(c_scaler, "n_features_in_", None),
                            "mlp_input_shape": str(getattr(c_mlp, "input_shape", None)),
                            "raw_outputs": raw_debug,
                        }
                    )

    with tab_delay:
        has_delay = (d_tab is not None) or (d_mlp is not None)
        if not has_delay:
            errs = [e for e in (d_tab_err, d_mlp_err, d_scaler_err, d_enc_err) if e]
            st.info("Delay models unavailable. " + (" | ".join(errs) if errs else "Check models/delay/*."))

        with st.form("delay_form"):
            cols = st.columns(3)
            d_row = {}
            with cols[0]:
                for col in DELAY_NUM_COLS[:4]:
                    d_row[col] = st.number_input(
                        format_label(col),
                        value=float(DELAY_DEFAULTS[col]),
                        step=get_step(col),
                        key=f"dn_{col}",
                    )
            with cols[1]:
                for col in DELAY_NUM_COLS[4:]:
                    d_row[col] = st.number_input(
                        format_label(col),
                        value=float(DELAY_DEFAULTS[col]),
                        step=get_step(col),
                        key=f"dn_{col}",
                    )
            with cols[2]:
                for col in DELAY_CAT_COLS:
                    opts = list(d_enc[col].classes_) if (d_enc and col in d_enc) else DELAY_OPTIONS[col]
                    d_row[col] = st.selectbox(format_label(col), opts, key=f"dc_{col}")
            go_delay = st.form_submit_button("Predict Delay", type="primary", disabled=not has_delay)

        if go_delay and has_delay:
            X = build_features(d_row, DELAY_NUM_COLS, DELAY_CAT_COLS, DELAY_OPTIONS, d_scaler, d_enc)
            prob, pred, scores = predict_probs(X, d_tab, d_mlp, model_mode, threshold)
            if prob is not None:
                est_min = max(0.0, (prob - 0.35) * 45.0) if pred else max(0.0, prob * 12.0)
                m1, m2, m3 = st.columns(3)
                m1.metric("Prediction", "Delayed (1)" if pred else "On Time (0)")
                m2.metric("Delay Probability", f"{prob:.2%}")
                m3.metric("Est. Delay Delta", f"+{est_min:.0f} min")
                st.dataframe(
                    pd.DataFrame([{"Model": k, "Probability": f"{v:.6f}"} for k, v in scores.items()]),
                    use_container_width=True,
                )

with right_col:
    src_label = delay_meta.get("data_source", "unknown")
    rows_used = delay_meta.get("rows_used", "n/a")
    st.markdown(
        f"""
        <div class="tg-panel">
            <div class="tg-panel-title">SYS_PREFS // RUNTIME</div>
            <div><b>Mode:</b> {model_mode}</div>
            <div><b>Threshold:</b> {threshold:.2f}</div>
            <div><b>Cancel Models:</b> {cancel_loaded_count}/2</div>
            <div><b>Delay Models:</b> {delay_loaded_count}/2</div>
            <div><b>Delay Source:</b> {src_label}</div>
            <div><b>Rows Used:</b> {rows_used}</div>
            <div><b>Raw CSV Present:</b> {HOTEL_CSV_PATH.exists()}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    diag = [
        {"artifact": "keras_runtime", "ok": KERAS_LOAD_MODEL is not None, "error": KERAS_IMPORT_ERROR or KERAS_BACKEND},
        {"artifact": "cancel_mlp", "ok": c_mlp is not None, "error": c_mlp_err or "-"},
        {"artifact": "cancel_tabnet", "ok": c_tab is not None, "error": c_tab_err or "-"},
        {"artifact": "cancel_scaler", "ok": c_scaler is not None, "error": c_scaler_err or "-"},
        {"artifact": "cancel_encoders", "ok": c_enc is not None, "error": c_enc_err or "-"},
        {"artifact": "delay_mlp", "ok": d_mlp is not None, "error": d_mlp_err or "-"},
        {"artifact": "delay_tabnet", "ok": d_tab is not None, "error": d_tab_err or "-"},
        {"artifact": "delay_scaler", "ok": d_scaler is not None, "error": d_scaler_err or "-"},
        {"artifact": "delay_encoders", "ok": d_enc is not None, "error": d_enc_err or "-"},
    ]
    any_diag_fail = any(not item["ok"] for item in diag)
    with st.expander("Artifact Diagnostics", expanded=any_diag_fail):
        st.dataframe(pd.DataFrame(diag), use_container_width=True, hide_index=True)