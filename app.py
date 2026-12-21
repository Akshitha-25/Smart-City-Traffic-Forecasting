import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

st.set_page_config(
    page_title="Smart City Traffic Forecasting",
    page_icon="🚦",
    layout="wide",
)

TRAIN_FILE = Path("smartcity_ds.csv")
FUTURE_FILE = Path("smartcity_dataset.csv")

FEATURE_COLS = [
    "Junction",
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "DaysSinceStart",
    "HourSin",
    "HourCos",
    "DowSin",
    "DowCos",
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "RollingMean_24",
    "RollingMean_168",
]

JUNCTION_LABELS = {
    1: "Junction 1 — Busiest (~45 veh/hr)",
    2: "Junction 2 — Moderate (~14 veh/hr)",
    3: "Junction 3 — Moderate + Surges (~14 veh/hr)",
    4: "Junction 4 — Shortest History (~7 veh/hr)",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else np.nan
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}


def add_calendar_features(df: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    dt = out["DateTime"]
    out["Year"] = dt.dt.year
    out["Month"] = dt.dt.month
    out["Day"] = dt.dt.day
    out["Hour"] = dt.dt.hour
    out["DayOfWeek"] = dt.dt.dayofweek
    out["IsWeekend"] = out["DayOfWeek"].isin([5, 6]).astype(int)
    out["DaysSinceStart"] = (dt - min_date).dt.days
    out["HourSin"] = np.sin(2 * np.pi * out["Hour"] / 24)
    out["HourCos"] = np.cos(2 * np.pi * out["Hour"] / 24)
    out["DowSin"] = np.sin(2 * np.pi * out["DayOfWeek"] / 7)
    out["DowCos"] = np.cos(2 * np.pi * out["DayOfWeek"] / 7)
    return out


@st.cache_data(show_spinner=False)
def load_csv_safe(path_str: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    df["DateTime"] = pd.to_datetime(df["DateTime"], format="%d-%m-%Y %H:%M")
    return df.sort_values(["Junction", "DateTime"]).reset_index(drop=True)


def make_model(backend: str):
    if backend == "XGBoost" and HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=350,
        max_depth=8,
        learning_rate=0.05,
        random_state=42,
    )


@st.cache_resource(show_spinner=False)
def train_pipeline(train_path: str, mtime: float, backend: str, test_quantile: float):
    raw = load_csv_safe(train_path, mtime)
    if "ID" in raw.columns:
        raw = raw.drop(columns=["ID"])

    min_date = raw["DateTime"].min()
    hist = add_calendar_features(raw, min_date)

    grp = hist.groupby("Junction")["Vehicles"]
    for lag in (1, 24, 168):
        hist[f"Lag_{lag}"] = grp.shift(lag)
    hist["RollingMean_24"] = grp.transform(lambda s: s.shift(1).rolling(24, min_periods=24).mean())
    hist["RollingMean_168"] = grp.transform(lambda s: s.shift(1).rolling(168, min_periods=168).mean())

    hist_model = hist.dropna().reset_index(drop=True)

    train_parts, test_parts = [], []
    for j in sorted(hist_model["Junction"].unique()):
        sub = hist_model[hist_model["Junction"] == j].sort_values("DateTime")
        cutoff = sub["DateTime"].quantile(test_quantile)
        train_parts.append(sub[sub["DateTime"] < cutoff])
        test_parts.append(sub[sub["DateTime"] >= cutoff])

    train_df = pd.concat(train_parts).sort_values(["Junction", "DateTime"]).reset_index(drop=True)
    test_df = pd.concat(test_parts).sort_values(["Junction", "DateTime"]).reset_index(drop=True)

    train_enc = pd.get_dummies(train_df[FEATURE_COLS], columns=["Junction"], prefix="Junction")
    model_cols = train_enc.columns.tolist()
    test_enc = pd.get_dummies(test_df[FEATURE_COLS], columns=["Junction"], prefix="Junction").reindex(
        columns=model_cols, fill_value=0
    )

    model = make_model(backend)
    model.fit(train_enc, train_df["Vehicles"].to_numpy())

    test_df = test_df.copy()
    test_df["Predicted"] = np.clip(model.predict(test_enc), 0, None)
    test_df["Residual"] = test_df["Vehicles"] - test_df["Predicted"]
    test_df["AbsError"] = test_df["Residual"].abs()

    overall_metrics = {
        f"Baseline (Lag_1 Persistence)": compute_metrics(test_df["Vehicles"], test_df["Lag_1"]),
        f"Baseline (Lag_168 Weekly)": compute_metrics(test_df["Vehicles"], test_df["Lag_168"]),
        f"{backend} (Final Model)": compute_metrics(test_df["Vehicles"], test_df["Predicted"]),
    }
    per_junction = {
        j: compute_metrics(g["Vehicles"], g["Predicted"])
        for j, g in test_df.groupby("Junction")
    }

    importance_df = None
    if hasattr(model, "feature_importances_"):
        importance_df = (
            pd.DataFrame({"feature": model_cols, "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    return raw, hist_model, test_df, model, model_cols, min_date, overall_metrics, per_junction, importance_df


def forecast_recursive(model, model_cols, raw_df, min_date, junction: int, horizon_hours: int) -> pd.DataFrame:
    hist_j = raw_df[raw_df["Junction"] == junction].sort_values("DateTime")
    history = list(hist_j["Vehicles"].astype(float).values)
    last_dt = hist_j["DateTime"].max()
    future_dates = pd.date_range(last_dt + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")

    junctions = sorted(raw_df["Junction"].unique())
    rows = []

    for dt in future_dates:
        lag_1 = history[-1]
        lag_24 = history[-24] if len(history) >= 24 else np.mean(history)
        lag_168 = history[-168] if len(history) >= 168 else np.mean(history)
        roll_24 = float(np.mean(history[-24:]))
        roll_168 = float(np.mean(history[-168:]))

        dow = dt.dayofweek
        hour = dt.hour
        feat = {
            "Year": dt.year,
            "Month": dt.month,
            "Day": dt.day,
            "Hour": hour,
            "DayOfWeek": dow,
            "IsWeekend": int(dow in (5, 6)),
            "DaysSinceStart": (dt - min_date).days,
            "HourSin": np.sin(2 * np.pi * hour / 24),
            "HourCos": np.cos(2 * np.pi * hour / 24),
            "DowSin": np.sin(2 * np.pi * dow / 7),
            "DowCos": np.cos(2 * np.pi * dow / 7),
            "Lag_1": lag_1,
            "Lag_24": lag_24,
            "Lag_168": lag_168,
            "RollingMean_24": roll_24,
            "RollingMean_168": roll_168,
        }
        for jj in junctions:
            feat[f"Junction_{jj}"] = 1 if jj == junction else 0

        X = pd.DataFrame([feat]).reindex(columns=model_cols, fill_value=0)
        pred = float(np.clip(model.predict(X)[0], 0, None))
        rows.append({"DateTime": dt, "Junction": junction, "Predicted": round(pred, 2)})
        history.append(pred)

    return pd.DataFrame(rows)


if not TRAIN_FILE.exists():
    st.error(f"Missing `{TRAIN_FILE}` in the working directory.")
    st.stop()

# Sidebar
st.sidebar.title("🚦 Controls")
backend_options = ["XGBoost", "HistGradientBoosting"] if HAS_XGBOOST else ["HistGradientBoosting"]
backend = st.sidebar.selectbox("Model backend", backend_options)
test_quantile = st.sidebar.slider("Train/Test split quantile", min_value=0.70, max_value=0.90, value=0.80, step=0.05)

raw_df, hist_model, test_df, model, model_cols, min_date, overall_metrics, per_junction, importance_df = train_pipeline(
    str(TRAIN_FILE), TRAIN_FILE.stat().st_mtime, backend, test_quantile
)

junctions = sorted(raw_df["Junction"].unique())
junction = st.sidebar.selectbox("Junction", junctions, format_func=lambda j: JUNCTION_LABELS.get(j, f"Junction {j}"))

view = st.sidebar.radio(
    "View",
    [
        "Historical: Actual vs Predicted",
        "Future Forecast",
        "Model Comparison & Diagnostics",
        "Business Insights",
    ],
)

if FUTURE_FILE.exists():
    future_meta = load_csv_safe(str(FUTURE_FILE), FUTURE_FILE.stat().st_mtime)
    st.sidebar.caption(
        f"Target window file detected: {future_meta['DateTime'].min().date()} → {future_meta['DateTime'].max().date()} "
        f"({len(future_meta):,} rows)"
    )

st.title("Smart City Traffic Forecasting Dashboard")
st.caption(f"Active backend: **{backend}** · Chronological per-junction holdout · Zero-leakage lag & rolling features")

# Views
if view == "Historical: Actual vs Predicted":
    sub = test_df[test_df["Junction"] == junction].sort_values("DateTime")
    date_min, date_max = sub["DateTime"].min().to_pydatetime(), sub["DateTime"].max().to_pydatetime()
    start_dt, end_dt = st.slider("Date range", min_value=date_min, max_value=date_max, value=(date_min, date_max))
    win = sub[(sub["DateTime"] >= start_dt) & (sub["DateTime"] <= end_dt)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=win["DateTime"], y=win["Vehicles"], name="Actual", line=dict(color="#111827", width=1.2)))
    fig.add_trace(go.Scatter(x=win["DateTime"], y=win["Predicted"], name=f"Predicted ({backend})", line=dict(color="#ea580c", width=1.2)))
    fig.update_layout(
        title=f"{JUNCTION_LABELS.get(junction, f'Junction {junction}')} — Actual vs Predicted",
        xaxis_title="DateTime",
        yaxis_title="Vehicles / Hour",
        height=460,
        template="plotly_white",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    m = per_junction[junction]
    peak = win[win["Hour"].between(8, 20)]
    peak_mae = round(float(peak["AbsError"].mean()), 2) if len(peak) else np.nan

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", m["MAE"])
    c2.metric("RMSE", m["RMSE"])
    c3.metric("MAPE", f"{m['MAPE']}%")
    c4.metric("Peak-Hour MAE (8am–8pm)", peak_mae)

    st.download_button(
        "Download validation slice CSV",
        win[["DateTime", "Junction", "Vehicles", "Predicted", "Residual"]].to_csv(index=False),
        file_name=f"junction_{junction}_validation.csv",
        mime="text/csv",
    )

elif view == "Future Forecast":
    horizon = st.select_slider("Forecast horizon (hours)", options=[24, 72, 168, 336], value=168)
    fc = forecast_recursive(model, model_cols, raw_df, min_date, junction, horizon)

    recent_hist = raw_df[raw_df["Junction"] == junction].sort_values("DateTime").tail(168)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent_hist["DateTime"], y=recent_hist["Vehicles"], name="Last 7d Actual", line=dict(color="#6b7280", width=1.4)))
    fig.add_trace(go.Scatter(x=fc["DateTime"], y=fc["Predicted"], name="Recursive Forecast", line=dict(color="#0284c7", width=2.2)))
    fig.update_layout(
        title=f"{JUNCTION_LABELS.get(junction, f'Junction {junction}')} — {horizon}h Forecast",
        xaxis_title="DateTime",
        yaxis_title="Predicted Vehicles / Hour",
        height=460,
        template="plotly_white",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Forecast", f"{fc['Predicted'].mean():.1f} veh/hr")
    c2.metric("Peak Hour Volume", f"{fc['Predicted'].max():.1f} veh/hr")
    c3.metric("Min Volume", f"{fc['Predicted'].min():.1f} veh/hr")

    st.download_button(
        "Download forecast CSV",
        fc.to_csv(index=False),
        file_name=f"junction_{junction}_forecast_{horizon}h.csv",
        mime="text/csv",
    )
    st.info(
        "Recursive rollouts feed predicted counts back into lag features, so error grows over multi-week horizons. "
        "For the full Jul–Oct 2017 target window (`smartcity_dataset.csv`), pair a calendar/seasonality model with "
        "same-weekday/hour historical averages."
    )

elif view == "Model Comparison & Diagnostics":
    st.subheader("Overall Test Metrics")
    st.dataframe(pd.DataFrame(overall_metrics).T, use_container_width=True)

    st.subheader("Per-Junction Metrics")
    per_j_df = pd.DataFrame(per_junction).T
    per_j_df.index.name = "Junction"
    st.dataframe(per_j_df, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        sub = test_df[test_df["Junction"] == junction]
        fig_res = go.Figure(data=[go.Histogram(x=sub["Residual"], nbinsx=50, marker_color="#0f766e")])
        fig_res.update_layout(title=f"Residual Distribution (Junction {junction})", xaxis_title="Actual - Predicted", height=360, template="plotly_white")
        st.plotly_chart(fig_res, use_container_width=True)

    with col_r:
        if importance_df is not None:
            top_imp = importance_df.head(12).iloc[::-1]
            fig_imp = go.Figure(data=[go.Bar(x=top_imp["importance"], y=top_imp["feature"], orientation="h", marker_color="#4338ca")])
            fig_imp.update_layout(title="Top Feature Importances", xaxis_title="Importance", height=360, template="plotly_white")
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importances are exposed for tree ensembles with `feature_importances_`; HistGBR uses permutation importance.")

else:
    st.markdown(
        """
### Key Recommendations
- **Junction 1** carries the highest baseline volume (~45 veh/hr) and fastest growth — prioritize adaptive signal timing and capacity upgrades there.
- **Peak windows** drive the largest absolute errors; report peak-hour MAE alongside overall MAE in stakeholder reviews.
- **Junction 4** has a shorter historical window (~6 months) — apply wider confidence margins and retrain as new sensor logs arrive.
- **Spike attribution:** Cross-reference sharp anomalies (such as Junction 3 surges) against roadwork, weather, or event calendars before treating them as sensor faults.
        """
    )