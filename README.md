<div align="center">

# Porter Delivery Time Estimation — Random Forest vs. Neural Network Regression

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-4%20passed-brightgreen)

End-to-end intra-city food & restaurant delivery ETA prediction case study built on **175,777 historical Porter deliveries**, comparing a **Random Forest Regressor** baseline against a scaled **Multi-Layer Perceptron (MLP) Neural Network**.


**Live Streamlit App:** [https://pritampalit-official-porter-nn-regression-app-li6pat.streamlit.app/](https://pritampalit-official-porter-nn-regression-app-li6pat.streamlit.app/)
</div>

---

## Table of Contents
- [1. Business Problem & Objective](#1-business-problem--objective)
- [2. Dataset & Preprocessing Pipeline (Stages 1–2)](#2-dataset--preprocessing-pipeline-stages-12)
- [3. Exploratory Analysis & Outlier Cleaning (Stage 3)](#3-exploratory-analysis--outlier-cleaning-stage-3)
- [4. Modeling Benchmark: Random Forest vs. Neural Network (Stages 4–5)](#4-modeling-benchmark-random-forest-vs-neural-network-stages-45)
- [5. Case Study Q&A Highlights](#5-case-study-qa-highlights)
- [6. Project Structure & How to Run](#6-project-structure--how-to-run)

---

## 1. Business Problem & Objective

Porter operates India's largest intra-city logistics marketplace, connecting customers, partner restaurants, and 1,50,000+ driver-partners. Providing an accurate **delivery duration estimate (`time_taken_mins`)** at order placement enables:
- **Higher checkout conversion & trust** through realistic customer-facing ETAs.
- **Proactive dispatch balancing** across live partner supply (`total_onshift_dashers`, `total_busy_dashers`) and marketplace demand (`total_outstanding_orders`).
- **Direct model reuse** in intra-city parcel ETA prediction and hyperlocal dark-store / pharmacy SLA estimation.

---

## 2. Dataset & Preprocessing Pipeline (Stages 1–2)

| Pipeline Step | Result / Detail |
| --- | --- |
| **Raw Dataset (`data/porter_data.csv`)** | **175,777 rows × 14 columns**, 0 missing values |
| **Datetime Parsing & Target Creation** | Parsed `created_at` & `actual_delivery_time`; computed `time_taken_mins = (actual_delivery_time - created_at).dt.total_seconds() / 60` |
| **Calendar Feature Engineering** | Extracted `order_hour` (`dt.hour`) and `order_dayofweek` (`dt.day_of_week`), then dropped raw timestamps |
| **Categorical Encoding** | Encoded `store_primary_category` via `.astype("category").cat.codes` |
| **Corrupted Row & Outlier Removal** | Dropped **90 negative-value rows** (`min_item_price`, dasher/order counts) + **3,514 `IsolationForest` anomalies** (`contamination=0.02`) |
| **Model-Ready Clean Dataset** | **172,173 rows × 15 columns** (**137,738 train / 34,435 test**, `80:20` split, `random_state=42`) |

---

## 3. Exploratory Analysis & Outlier Cleaning (Stage 3)

Top linear correlations with `time_taken_mins` include estimated driving duration (`0.46`), `subtotal` (`0.41`), `total_outstanding_orders` (`0.38`), `num_distinct_items` (`0.31`), and `order_hour` (`-0.35`).

| Correlation Matrix | Order Volume & Hourly Delivery Trends |
| :---: | :---: |
| ![Feature Correlation Matrix](images/correlation_heatmap.png) | ![Order Volume Patterns](images/order_volume_patterns.png) |

Removing the **90 negative-value rows** and **3,514 multivariate `IsolationForest` outliers** tightens extreme subtotal spikes and stabilizes regression scaling before model training:

![Before and After Outlier Removal](images/before_after_outliers.png)

---

## 4. Modeling Benchmark: Random Forest vs. Neural Network (Stages 4–5)

### Model Configurations
- **Baseline (`RandomForestRegressor`):** `n_estimators=100`, `random_state=42`, trained directly on unscaled features (`137,738` train rows).
- **Neural Network (`Keras Sequential`):** `StandardScaler` fitted strictly on `X_train` → `Dense(128, relu)` → `Dense(64, relu)` → `Dense(32, relu)` → `Dense(1, linear)`, compiled with `Adam(learning_rate=0.001)` and `MSE` loss, trained up to `30` epochs (`batch_size=256`, `validation_split=0.2`, `EarlyStopping(patience=5)`). Best validation MSE reached **`0.1253`**.

### Test Set Performance (`34,435` Held-Out Deliveries)

| Model | MSE | RMSE (mins) | MAE (mins) | MAPE (%) | R² Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (100 trees)** | 4.0095 | 2.0024 | 1.4597 | 3.1755% | 0.9515 |
| **Neural Network (128-64-32 MLP)** | **0.1265** | **0.3557** | **0.2920** | **0.6588%** | **0.9985** |

> **Key Outcome:** Scaling tabular inputs and learning smooth non-linear interactions across 137k training deliveries allows the **3-hidden-layer MLP** to cut test RMSE from **`2.00` mins to `0.36` mins** and raise **$R^2$ from `0.9515` to `0.9985`**, with validation loss closely tracking training loss without overfitting.

| Random Forest Top Features | Neural Network Loss & MAE Curves | Model Comparison |
| :---: | :---: | :---: |
| ![RF Feature Importance](images/rf_feature_importance.png) | ![NN Training Curves](images/nn_training_loss.png) | ![RF vs NN Comparison](images/model_comparison.png) |

Top Random Forest drivers: `total_outstanding_orders` (**0.2610**), `estimated_store_to_consumer_driving_duration` (**0.2237**), `total_onshift_dashers` (**0.1638**), `subtotal` (**0.1131**), `order_hour` (**0.0882**), and `market_id` (**0.0704**).

---

## 5. Case Study Q&A Highlights

1. **Three Pandas Datetime Utilities:** `pd.to_datetime()` (parses text timestamps), `.dt.hour` / `.dt.day_of_week` (extracts calendar components), and datetime subtraction + `.dt.total_seconds()` (computes elapsed delivery duration).
2. **`datetime` vs. `timedelta` vs. `Period`:** Instant in time (`2015-02-06 22:24:17`) vs. duration between two instants vs. fixed calendar interval (e.g., `2024-03`).
3. **Why Check Outliers & Three Removal Methods:** Outliers distort squared error metrics (MSE/RMSE) and gradient scaling. Methods: **IQR fence**, **visual box/scatter plots**, and **Isolation Forest / LOF**.
4. **Why Scaling Matters for Neural Networks (Not Random Forest):** Gradient descent converges poorly when features span `10^0` (`total_items`) to `10^4` (`subtotal`); tree split thresholds are invariant to monotonic scaling.
5. **Optimizer & Activations:** `Adam` adapts per-parameter step sizes using momentum and squared-gradient estimates; `ReLU` avoids vanishing gradients across hidden layers, while `linear` outputs unbounded continuous delivery minutes.
6. **Alternative Classical Regressors & Large-Data NN Advantage:** Classical alternatives include **Ridge/Lasso Regression**, **Gradient Boosting / XGBoost / LightGBM**, and **SVR**. Large sample counts (`172k+`) constrain neural weights reliably without overfitting.

---

## 6. Project Structure & How to Run

```text
porter-nn-regression/
├── data/                         # Place porter_data.csv here (excluded from git; auto-downloads if absent)
├── images/                       # 6 saved EDA, cleaning, training, and comparison charts
├── tests/test_porter.py          # Pytest unit tests for preprocessing, cleaning, metrics & NN
├── porter_regression.py          # Full modular Stages 1-5 CLI script & benchmark runner
├── Porter_NN_Regression.ipynb    # Annotated Jupyter Notebook with Stages 1-5 & all 10 Q&As
├── results_summary.json          # Reproducible JSON output of dataset & model metrics
├── requirements.txt              # Python dependencies
└── pytest.ini                    # Pytest configuration
```

### Quickstart
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests
pytest -q

# Run end-to-end training & chart generation
python porter_regression.py
```
