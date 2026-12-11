import numpy as np
import pandas as pd

from porter_regression import (
    build_nn_model,
    preprocess_and_engineer,
    regression_metrics,
    remove_outliers,
)


def _sample_df():
    return pd.DataFrame({
        "market_id": [1.0, 2.0, 1.0, 2.0, 1.0, 3.0],
        "created_at": [
            "2015-02-06 20:00:00",
            "2015-02-06 21:00:00",
            "2015-02-07 12:30:00",
            "2015-02-08 18:15:00",
            "2015-02-09 19:00:00",
            "2015-02-10 14:00:00",
        ],
        "actual_delivery_time": [
            "2015-02-06 20:45:00",
            "2015-02-06 21:50:00",
            "2015-02-07 13:10:00",
            "2015-02-08 18:55:00",
            "2015-02-09 19:40:00",
            "2015-02-10 14:42:00",
        ],
        "store_primary_category": [4, 12, 4, 20, 4, 12],
        "order_protocol": [1.0, 2.0, 1.0, 3.0, 1.0, 2.0],
        "total_items": [3, 2, 4, 1, 2, 5],
        "subtotal": [2000, 1500, 3200, 900, 1800, 4000],
        "num_distinct_items": [2, 2, 3, 1, 2, 4],
        "min_item_price": [500, 600, 700, 900, -10, 650],
        "max_item_price": [900, 900, 1100, 900, 900, 1200],
        "total_onshift_dashers": [20.0, 15.0, 25.0, 10.0, 18.0, 30.0],
        "total_busy_dashers": [10.0, 8.0, 15.0, 5.0, 9.0, 20.0],
        "total_outstanding_orders": [18.0, 12.0, 22.0, 8.0, 14.0, 25.0],
        "estimated_store_to_consumer_driving_duration": [500.0, 600.0, 450.0, 380.0, 420.0, 700.0],
    })


def test_preprocess_and_engineer_target_and_time_features():
    df = _sample_df()
    out = preprocess_and_engineer(df)
    assert "created_at" not in out.columns
    assert "actual_delivery_time" not in out.columns
    assert np.isclose(out.loc[0, "time_taken_mins"], 45.0)
    assert out.loc[0, "order_hour"] == 20
    assert out.loc[0, "order_dayofweek"] == 4  # Friday 2015-02-06


def test_remove_outliers_drops_negative_values():
    df = preprocess_and_engineer(_sample_df())
    clean, neg_removed, _ = remove_outliers(df, contamination=0.1, random_state=42)
    assert neg_removed == 1
    assert (clean["min_item_price"] >= 0).all()


def test_regression_metrics_exact_match():
    y_true = np.array([40.0, 50.0])
    y_pred = np.array([42.0, 48.0])
    m = regression_metrics(y_true, y_pred)
    assert np.isclose(m["MSE"], 4.0)
    assert np.isclose(m["RMSE"], 2.0)
    assert np.isclose(m["MAE"], 2.0)


def test_build_nn_model_architecture_and_prediction():
    model = build_nn_model(input_dim=13)
    assert model.output_shape == (None, 1)
    preds = model.predict(np.zeros((4, 13)), verbose=0)
    assert preds.shape == (4, 1)
