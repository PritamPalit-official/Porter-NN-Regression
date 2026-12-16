"""Interactive Streamlit Benchmark Cockpit for Porter Delivery-Time Regression."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS_JSON = ROOT / "results_summary.json"
IMAGES_DIR = ROOT / "images"

st.set_page_config(
    page_title="Porter Delivery-Time NN vs. Random Forest",
    page_icon="🛵",
    layout="wide",
)

summary = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
rf = summary.get("random_forest_metrics", {})
nn = summary.get("neural_network_metrics", {})

st.title("Porter Delivery-Time Prediction: Neural Network vs. Random Forest")
st.caption("Outlier Isolation Forest cleaning · Feature-engineered partner/store lags · Model benchmark")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clean Deliveries", f"{summary.get('clean_rows', 0):,}")
k2.metric("Isolation Forest Removed", f"{summary.get('isolation_forest_outliers_removed', 0):,}")
k3.metric("Random Forest RMSE", f"{rf.get('RMSE', 0):.2f} min", f"MAE {rf.get('MAE', 0):.2f}")
k4.metric("Neural Network RMSE", f"{nn.get('RMSE', 0):.2f} min", f"Epochs {summary.get('epochs_trained', 0)}")

t1, t2 = st.tabs(["1. Benchmark & Top Features", "2. Loss Curves & Outlier Diagnostics"])
with t1:
    comp_df = pd.DataFrame(
        [
            {"Model": "Random Forest Regressor", **rf},
            {"Model": "Neural Network (MLP)", **nn},
        ]
    )
    st.dataframe(comp_df.round(4), use_container_width=True, hide_index=True)
    top_feats = summary.get("top_rf_features", {})
    if top_feats:
        if isinstance(top_feats, dict):
            tf_df = pd.DataFrame([{"Feature": k, "Importance": v} for k, v in top_feats.items()])
        else:
            tf_df = pd.DataFrame(top_feats, columns=["Feature", "Importance"])
        st.subheader("Top Random Forest Feature Importances")
        st.bar_chart(tf_df.set_index("Feature")["Importance"])
        st.dataframe(tf_df, use_container_width=True, hide_index=True)

with t2:
    imgs = sorted(IMAGES_DIR.glob("*.png")) if IMAGES_DIR.exists() else []
    for i in range(0, len(imgs), 2):
        cols = st.columns(2)
        for j, p in enumerate(imgs[i : i + 2]):
            cols[j].image(str(p), caption=p.name, use_container_width=True)
