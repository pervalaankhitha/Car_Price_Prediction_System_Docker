"""Streamlit serving application for the Car Price Prediction MLOps Pipeline.

Features:
- Live car MSRP inference with full vehicle specification controls.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata, comparison metrics, and overfitting inspector.
- Real-time data drift monitoring dashboard (Kolmogorov-Smirnov test).
"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.feature_engineering import clean_data
from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_car_price_model.pkl"
DATA_PATH = BASE_DIR / "Data" / "car_data.csv"
SELECTION_CSV_PATH = BASE_DIR / "reports" / "model_selection.csv"
COMPARISON_CSV_PATH = BASE_DIR / "reports" / "car_price_model_comparison.csv"
OVERFIT_CSV_PATH = BASE_DIR / "reports" / "car_price_overfitting_check.csv"

st.set_page_config(
    page_title="Car Price MLOps Production Portal",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_champion_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    # Fallback: train pipeline if model artifact is missing and Data/car_data.csv exists
    if DATA_PATH.exists():
        from src.data_ingestion import load_data
        from src.data_preprocessing import split_data
        from src.feature_engineering import get_features_and_target
        from src.model_building import train_models
        from src.model_evaluation import evaluate_models

        raw_df = clean_data(load_data(DATA_PATH))
        X, y = get_features_and_target(raw_df)
        X_train, X_test, y_train, y_test = split_data(X, y)
        trained_models = train_models(X_train, y_train)
        _, _, best_model = evaluate_models(trained_models, X_train, X_test, y_train, y_test)
        return best_model

    return None


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return clean_data(pd.read_csv(DATA_PATH))


@st.cache_data
def load_reports():
    selection_df = pd.read_csv(SELECTION_CSV_PATH, index_col=0) if SELECTION_CSV_PATH.exists() else None
    comparison_df = pd.read_csv(COMPARISON_CSV_PATH, index_col=0) if COMPARISON_CSV_PATH.exists() else None
    overfit_df = pd.read_csv(OVERFIT_CSV_PATH, index_col=0) if OVERFIT_CSV_PATH.exists() else None
    return selection_df, comparison_df, overfit_df


model = load_champion_model()
df = load_dataset()
selection_df, comparison_df, overfit_df = load_reports()

# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🚗 Car Price MLOps")
    st.caption("Automated Champion Model Serving")

    if selection_df is not None and not selection_df.empty:
        row = selection_df.iloc[0]
        best_name = row.get("Best Model", selection_df.index[0])
        model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024) if MODEL_PATH.exists() else 0.0

        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {best_name}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Test R²", f"{row.get('R2 Score', 0.0):.4f}")
            st.metric("Test MAE", f"${row.get('MAE', 0.0):,.0f}")
        with col_b:
            st.metric("Test RMSE", f"${row.get('RMSE', 0.0):,.0f}")
            st.metric("Size", f"{model_size_mb:.2f} MB")
    else:
        st.warning("Model metadata not found. Run `dvc repro` or `python train.py` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))
    st.caption("Powered by DVC, MLflow, Docker & Streamlit")

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🚗 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("🚗 Car Price Prediction System")
    st.write("Predict the estimated MSRP of a vehicle using the production champion model:")

    if model is None or df is None:
        st.error(
            f"Champion model or dataset not found (`{MODEL_PATH}`, `{DATA_PATH}`). "
            "Please run `dvc repro` or `python train.py` first."
        )
        st.stop()

    col1, col2, col3 = st.columns(3)

    with col1:
        make = st.selectbox("Make", sorted(df["Make"].dropna().unique()))
        model_name = st.selectbox("Model", sorted(df["Model"].dropna().unique()))
        year = st.number_input(
            "Year",
            min_value=int(df["Year"].min()),
            max_value=2026,
            value=int(df["Year"].max()),
        )
        fuel_type = st.selectbox(
            "Engine Fuel Type",
            sorted(df["Engine Fuel Type"].dropna().unique()),
        )
        engine_hp = st.number_input("Engine HP", min_value=0, max_value=2000, value=200)

    with col2:
        cylinders = st.selectbox(
            "Engine Cylinders",
            sorted(df["Engine Cylinders"].dropna().unique()),
        )
        transmission = st.selectbox(
            "Transmission Type",
            sorted(df["Transmission Type"].dropna().unique()),
        )
        driven_wheels = st.selectbox(
            "Driven Wheels",
            sorted(df["Driven_Wheels"].dropna().unique()),
        )
        doors = st.selectbox(
            "Number of Doors",
            sorted(df["Number of Doors"].dropna().unique()),
        )
        vehicle_size = st.selectbox("Vehicle Size", ["Compact", "Midsize", "Large"])

    with col3:
        vehicle_style = st.selectbox(
            "Vehicle Style",
            sorted(df["Vehicle Style"].dropna().unique()),
        )
        market_category = st.selectbox(
            "Market Category",
            sorted(df["Market Category"].dropna().unique()),
        )
        highway_mpg = st.number_input("Highway MPG", min_value=0, max_value=200, value=30)
        city_mpg = st.number_input("City MPG", min_value=0, max_value=200, value=20)
        popularity = st.number_input("Popularity", min_value=0, max_value=100000, value=1000)

    if st.button("Predict Car Price", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "Make": make,
            "Model": model_name,
            "Year": year,
            "Engine Fuel Type": fuel_type,
            "Engine HP": engine_hp,
            "Engine Cylinders": cylinders,
            "Transmission Type": transmission,
            "Driven_Wheels": driven_wheels,
            "Number of Doors": doors,
            "Market Category": market_category,
            "Vehicle Size": vehicle_size,
            "Vehicle Style": vehicle_style,
            "highway MPG": highway_mpg,
            "city mpg": city_mpg,
            "Popularity": popularity,
        }])

        try:
            prediction = float(model.predict(input_data)[0])
            log_inference(input_data, prediction)

            st.success("Prediction completed and logged for drift monitoring!")
            st.metric(label="Estimated Car Price (MSRP)", value=f"${prediction:,.2f}")
            st.info("This price is an estimate generated by the trained production champion model.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Model Benchmark")
    st.write("All 6 candidate regression models evaluated on test RMSE, MAE, MSE, and R² Score:")

    if comparison_df is not None:
        st.subheader("Model Comparison")
        st.dataframe(comparison_df)

        st.subheader("Test RMSE Comparison (Lower is Better)")
        st.bar_chart(comparison_df["RMSE"])
    else:
        st.info("Run `dvc repro` or `python train.py` to generate comparison metrics.")

    if overfit_df is not None:
        st.subheader("Overfitting Check (Train vs Test R²)")
        st.dataframe(overfit_df)

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production vehicle inputs against the reference training dataset using the "
        "**Kolmogorov-Smirnov (KS) two-sample test** on numerical features."
    )

    col_btn1, _ = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else DATA_PATH
            if ref_path.exists():
                ref_df = clean_data(pd.read_csv(ref_path))
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 2),
                        "Production Mean": round(d["current_mean"], 2),
                        "Mean Shift": round(d["mean_shift"], 2),
                    })
                st.dataframe(pd.DataFrame(drift_rows))

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10))
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")
