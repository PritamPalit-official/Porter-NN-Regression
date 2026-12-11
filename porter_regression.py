"""Porter Delivery Time Estimation: Random Forest vs. Neural Network Regression Pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "porter_data.csv"
IMG_DIR = BASE_DIR / "images"
METRICS_PATH = BASE_DIR / "results_summary.json"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw Porter delivery dataset."""
    return pd.read_csv(path)


def preprocess_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, engineer target and calendar features, drop leaky cols, handle nulls & encode."""
    out = df.copy()
    out["created_at"] = pd.to_datetime(out["created_at"], errors="coerce")
    out["actual_delivery_time"] = pd.to_datetime(out["actual_delivery_time"], errors="coerce")

    # Target: delivery duration in minutes
    out["time_taken_mins"] = (
        (out["actual_delivery_time"] - out["created_at"]).dt.total_seconds() / 60.0
    )

    # Time-based features
    out["order_hour"] = out["created_at"].dt.hour
    out["order_dayofweek"] = out["created_at"].dt.day_of_week

    # Drop raw timestamps to avoid leakage and duplication
    out = out.drop(columns=["created_at", "actual_delivery_time"])

    # Drop rows with missing values or non-positive delivery duration
    out = out.dropna().reset_index(drop=True)
    out = out[out["time_taken_mins"] > 0].reset_index(drop=True)

    # Encode categorical column cleanly via category codes
    out["store_primary_category"] = out["store_primary_category"].astype("category").cat.codes
    return out


def remove_outliers(
    df: pd.DataFrame, contamination: float = 0.02, random_state: int = 42
) -> Tuple[pd.DataFrame, int, int]:
    """Remove physically invalid negatives and multivariate IsolationForest outliers."""
    # Remove physically impossible negative prices/partner counts
    non_neg_cols = [
        c for c in ["min_item_price", "max_item_price", "total_onshift_dashers",
                    "total_busy_dashers", "total_outstanding_orders"]
        if c in df.columns
    ]
    valid_mask = np.ones(len(df), dtype=bool)
    for col in non_neg_cols:
        valid_mask &= df[col] >= 0
    neg_removed = int((~valid_mask).sum())
    df_valid = df.loc[valid_mask].reset_index(drop=True)

    # Multivariate outlier detection across numeric features
    num_cols = [c for c in df_valid.columns if c not in {"market_id", "order_protocol", "store_primary_category"}]
    scaler = StandardScaler()
    scaled_vals = scaler.fit_transform(df_valid[num_cols])

    iso = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=-1)
    preds = iso.fit_predict(scaled_vals)
    inliers = preds == 1
    iso_removed = int((~inliers).sum())

    cleaned = df_valid.loc[inliers].reset_index(drop=True)
    return cleaned, neg_removed, iso_removed


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MSE, RMSE, MAE, MAPE (%), and R2."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE_pct": mape, "R2": r2}


def build_nn_model(input_dim: int):
    """Define a Keras Sequential MLP regressor with ReLU hidden layers and linear output."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(42)
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="linear"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def save_eda_and_cleaning_plots(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """Save correlation heatmap, order volume trends, and before/after outlier scatterplots."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    # 1. Correlation heatmap
    fig, ax = plt.subplots(figsize=(12, 9))
    corr = df_before.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix (Engineered Porter Dataset)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(IMG_DIR / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Order volume by day of week & hour + avg delivery time by hour
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.countplot(x="order_dayofweek", data=df_after, ax=axes[0], color="#3b82f6")
    axes[0].set_title("Order Volume by Day of Week (0=Mon)")
    axes[0].set_xlabel("Day of Week")

    sns.countplot(x="order_hour", data=df_after, ax=axes[1], color="#10b981")
    axes[1].set_title("Order Volume by Hour of Day")
    axes[1].set_xlabel("Order Hour (UTC)")

    hourly_eta = df_after.groupby("order_hour")["time_taken_mins"].mean().reset_index()
    sns.lineplot(x="order_hour", y="time_taken_mins", data=hourly_eta, marker="o", ax=axes[2], color="#ef4444")
    axes[2].set_title("Mean Delivery Time by Hour of Day")
    axes[2].set_xlabel("Order Hour (UTC)")
    axes[2].set_ylabel("Mean Time Taken (mins)")
    plt.tight_layout()
    fig.savefig(IMG_DIR / "order_volume_patterns.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Before vs After Outlier Scatterplot comparison
    sample_b = df_before.sample(min(15000, len(df_before)), random_state=42)
    sample_a = df_after.sample(min(15000, len(df_after)), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].scatter(sample_b["subtotal"], sample_b["time_taken_mins"], alpha=0.25, s=10, color="#dc2626")
    axes[0, 0].set_title("Before Cleaning: Time Taken vs. Subtotal")
    axes[0, 0].set_xlabel("Subtotal")
    axes[0, 0].set_ylabel("Time Taken (mins)")

    axes[0, 1].scatter(sample_a["subtotal"], sample_a["time_taken_mins"], alpha=0.25, s=10, color="#16a34a")
    axes[0, 1].set_title("After Cleaning: Time Taken vs. Subtotal")
    axes[0, 1].set_xlabel("Subtotal")
    axes[0, 1].set_ylabel("Time Taken (mins)")

    axes[1, 0].scatter(sample_b["total_items"], sample_b["subtotal"], alpha=0.25, s=10, color="#dc2626")
    axes[1, 0].set_title("Before Cleaning: Subtotal vs. Total Items")
    axes[1, 0].set_xlabel("Total Items")
    axes[1, 0].set_ylabel("Subtotal")

    axes[1, 1].scatter(sample_a["total_items"], sample_a["subtotal"], alpha=0.25, s=10, color="#16a34a")
    axes[1, 1].set_title("After Cleaning: Subtotal vs. Total Items")
    axes[1, 1].set_xlabel("Total Items")
    axes[1, 1].set_ylabel("Subtotal")

    plt.tight_layout()
    fig.savefig(IMG_DIR / "before_after_outliers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_plots(rf_model, feature_names, history, rf_metrics: Dict[str, float], nn_metrics: Dict[str, float]) -> None:
    """Save RF feature importance, NN training loss curves, and RF vs NN comparison chart."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. RF Feature Importance
    importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    importances.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title("Random Forest Feature Importances", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fig.savefig(IMG_DIR / "rf_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. NN Training vs Validation Loss
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["loss"], label="Train MSE")
    axes[0].plot(history.history["val_loss"], label="Validation MSE")
    axes[0].set_title("Neural Network Loss (MSE) per Epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend()

    axes[1].plot(history.history["mae"], label="Train MAE")
    axes[1].plot(history.history["val_mae"], label="Validation MAE")
    axes[1].set_title("Neural Network MAE per Epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (mins)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(IMG_DIR / "nn_training_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Direct Model Comparison
    metrics_df = pd.DataFrame({
        "Metric": ["RMSE (mins)", "MAE (mins)", "MAPE (%)"],
        "Random Forest": [rf_metrics["RMSE"], rf_metrics["MAE"], rf_metrics["MAPE_pct"]],
        "Neural Network": [nn_metrics["RMSE"], nn_metrics["MAE"], nn_metrics["MAPE_pct"]],
    }).melt(id_vars="Metric", var_name="Model", value_name="Value")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(x="Metric", y="Value", hue="Model", data=metrics_df, ax=ax, palette=["#2563eb", "#16a34a"])
    ax.set_title("Test Set Comparison: Random Forest vs. Neural Network", fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=9)
    plt.tight_layout()
    fig.savefig(IMG_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(data_path: Path = DATA_PATH) -> Dict[str, object]:
    """Execute Stages 1-5 end-to-end and persist metrics and charts."""
    from tensorflow import keras

    raw_df = load_data(data_path)
    print(f"Raw shape: {raw_df.shape}")

    feat_df = preprocess_and_engineer(raw_df)
    print(f"Engineered shape (pre-outlier removal): {feat_df.shape}")

    clean_df, neg_removed, iso_removed = remove_outliers(feat_df, contamination=0.02, random_state=42)
    print(f"Removed {neg_removed:,} negative-value rows and {iso_removed:,} IsolationForest outliers.")
    print(f"Cleaned shape: {clean_df.shape}")

    save_eda_and_cleaning_plots(feat_df, clean_df)

    # Stage 4: Train-test split (80/20) & Random Forest baseline
    X = clean_df.drop(columns=["time_taken_mins"])
    y = clean_df["time_taken_mins"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    rf = RandomForestRegressor(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_metrics = regression_metrics(y_test, rf_pred)
    print("Random Forest Test Metrics:", {k: round(v, 4) for k, v in rf_metrics.items()})

    # Stage 5: StandardScaler (fit on train only) + Neural Network
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    nn = build_nn_model(X_train_sc.shape[1])
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    history = nn.fit(
        X_train_sc,
        y_train,
        validation_split=0.20,
        epochs=30,
        batch_size=256,
        callbacks=[early_stop],
        verbose=2,
    )
    nn_pred = nn.predict(X_test_sc, verbose=0).ravel()
    nn_metrics = regression_metrics(y_test, nn_pred)
    print("Neural Network Test Metrics:", {k: round(v, 4) for k, v in nn_metrics.items()})

    save_model_plots(rf, list(X.columns), history, rf_metrics, nn_metrics)

    top_features = (
        pd.Series(rf.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(6)
        .round(4)
        .to_dict()
    )

    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "engineered_rows": int(len(feat_df)),
        "neg_rows_removed": neg_removed,
        "isolation_forest_outliers_removed": iso_removed,
        "clean_rows": int(len(clean_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "epochs_trained": len(history.history["loss"]),
        "best_val_loss": float(min(history.history["val_loss"])),
        "random_forest_metrics": rf_metrics,
        "neural_network_metrics": nn_metrics,
        "top_rf_features": top_features,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_pipeline()
