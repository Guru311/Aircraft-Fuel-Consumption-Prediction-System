# =============================================================================
#  PHASE 5 (Deployment) -- production web app for the fuel model.
#  Run from VS Code terminal:   streamlit run app.py
#  It loads the model artifact saved by fuel_regression_crispmlq.py.
# =============================================================================
import pandas as pd
import streamlit as st
import joblib
import json
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Flight Fuel Predictor", page_icon="airplane")

# Load the trained pipeline once (cached across reruns).
@st.cache_resource
def load_model():
    return joblib.load("fuel_model.joblib")

@st.cache_data
def load_test_results():
    return pd.read_csv("test_results.csv")

@st.cache_data
def load_metrics():
    return json.loads(Path("test_metrics.json").read_text(encoding="utf-8"))

model = load_model()

st.title("Flight Fuel-Burn Predictor")
st.caption("Enter a flight to estimate fuel and review test-set performance.")

predict_tab, results_tab = st.tabs(["Predict Fuel", "Test-Set Results"])

with predict_tab:
    col1, col2 = st.columns(2)
    with col1:
        distance_km = st.number_input("Flight distance (km)", 300, 5000, 2200, step=50)
        payload_tonnes = st.number_input("Payload (tonnes)", 0.0, 25.0, 14.0, step=0.5)
        aircraft_type = st.selectbox("Aircraft type", ["A320", "B737"])
    with col2:
        headwind_kts = st.number_input("Headwind (kts, negative = tailwind)", -50, 60, 12)
        cruise_altitude_ft = st.number_input("Cruise altitude (ft)", 28000, 42000, 35000, step=500)

    if st.button("Predict fuel", type="primary"):
        flight = pd.DataFrame([{
            "distance_km": distance_km,
            "payload_tonnes": payload_tonnes,
            "headwind_kts": headwind_kts,
            "cruise_altitude_ft": cruise_altitude_ft,
            "aircraft_type": aircraft_type,
        }])
        fuel = float(model.predict(flight)[0])
        st.metric("Predicted fuel burn", f"{fuel:,.0f} kg")
        st.info(f"Suggested uplift with 5% contingency: {fuel * 1.05:,.0f} kg")
        st.dataframe(flight, hide_index=True)

with results_tab:
    if not Path("test_results.csv").exists() or not Path("test_metrics.json").exists():
        st.warning("Run fuel_regression_crispmlq.py first to generate test results.")
    else:
        results = load_test_results()
        metrics = load_metrics()

        metric_cols = st.columns(4)
        metric_cols[0].metric("MAE", f"{metrics['mae_kg']:,.0f} kg")
        metric_cols[1].metric("RMSE", f"{metrics['rmse_kg']:,.0f} kg")
        metric_cols[2].metric("MAPE", f"{metrics['mape_percent']:.2f}%")
        metric_cols[3].metric("R²", f"{metrics['r2']:.3f}")

        actual = results["actual_fuel_kg"]
        predicted = results["predicted_fuel_kg"]
        residual = results["residual_kg"]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].scatter(actual, predicted, color="#0080a8", edgecolor="white", s=45)
        limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
        axes[0].plot(limits, limits, color="#0e1d42", linestyle="--", linewidth=1.5)
        axes[0].set_xlabel("Actual fuel (kg)")
        axes[0].set_ylabel("Predicted fuel (kg)")
        axes[0].set_title("Actual vs Predicted")

        axes[1].scatter(predicted, residual, color="#f38020", edgecolor="white", s=45)
        axes[1].axhline(0, color="#0e1d42", linestyle="--", linewidth=1.5)
        axes[1].set_xlabel("Predicted fuel (kg)")
        axes[1].set_ylabel("Residual (kg)")
        axes[1].set_title("Residual Plot")
        fig.tight_layout()
        st.pyplot(fig)

        with st.expander("View test predictions"):
            st.dataframe(
                results.sort_values("actual_fuel_kg").reset_index(drop=True),
                hide_index=True,
            )
