# Real-Time Financial Fraud & Anomaly Scoring Engine

An end-to-end **Hybrid Machine Learning & Anomaly Detection** web application built with **Python, Scikit-Learn (`IsolationForest` + `HistGradientBoostingClassifier`), Pandas, and Flask**. Designed for extreme class imbalance (0.72% fraud prevalence), the engine combines unsupervised outlier detection with supervised gradient boosting and optimizes decision thresholds to minimize net financial loss.

## System Architecture & Engineering Highlights
- **Behavioral Feature Engineering:** Computes spending deviation ratios (`amount_to_avg_ratio`), card velocity signals (`txns_last_1h`, `txns_last_24h`), geo-distance jumps, and device/entry-mode risk features inside a leakage-free `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`).
- **Two-Stage Hybrid Scoring:**
  1. **Stage 1 (Unsupervised Anomaly Detection):** Fits an `IsolationForest` strictly on legitimate training transactions to score novel outlier patterns unseen in historical labels.
  2. **Stage 2 (Supervised Classification):** Feeds the Stage-1 anomaly score alongside scaled/encoded features into a class-balanced `HistGradientBoostingClassifier`.
- **Financial Cost-Threshold Optimization:** Evaluates performance using **PR-AUC (Average Precision)** and sweeps probability cutoffs to minimize total business loss (`$250` per missed fraud vs. `$15` per false-positive decline), routing borderline cases into a **Step-Up 2FA Challenge** tier.
- **Real-Time REST API & Live Stream Simulator:** Exposes `POST /score` and `GET /stream-event` endpoints consumed by an interactive dashboard with millisecond latency telemetry.

## Model Performance & Benchmarks
- **Dataset Size:** 15,000 payment transactions (0.72% fraud rate)
- **PR-AUC (Average Precision):** 0.0229 *(3.2x above the 0.0072 random baseline)*
- **ROC-AUC:** 0.6831
- **Cost-Optimal Block Threshold:** 0.67 *(compared to default `0.50` cutoff)*
- **Estimated Loss Reduction:** $6,425.00 saved on held-out test set
- **Single-Transaction Scoring Latency:** ~5–15 ms on CPU

## Tech Stack
- **Machine Learning & Anomaly Detection:** Scikit-Learn (`IsolationForest`, `HistGradientBoostingClassifier`, `ColumnTransformer`), Pandas, NumPy, Joblib
- **Backend API:** Python, Flask
- **Frontend Dashboard:** HTML5, CSS3, Vanilla JavaScript

## REST API Reference (`POST /score`)

**Sample Request:**
```json
{
  "amount_usd": 640.00,
  "avg_user_amount_usd": 58.00,
  "txns_last_1h": 5,
  "txns_last_24h": 9,
  "distance_from_home_km": 1420.0,
  "hour_of_day": 3,
  "account_age_days": 11,
  "is_international": 1,
  "merchant_category": "Crypto_Exchange",
  "device_type": "Unknown_Emulator",
  "entry_mode": "Manual_Keyed"
}
```

**Sample Response:**
```json
{
  "anomaly_score": 0.0842,
  "fraud_probability_pct": 96.45,
  "decision": "BLOCK",
  "decision_label": "BLOCK TRANSACTION",
  "latency_ms": 8.4,
  "signals": [
    { "severity": "high", "text": "Isolation Forest outlier flag (anomaly score: +0.084 vs normal baseline)" },
    { "severity": "high", "text": "Spend spike: $640.00 is 11.0x user's $58.00 average" }
  ]
}
```

## Project Structure
```text
fraud-detection-engine/
├── artifacts/
│   └── fraud_pipeline.joblib    # Serialized preprocessor, IsolationForest, classifier & optimal cutoff
├── data/
│   └── transactions.csv         # 15,000-transaction payment dataset
├── templates/
│   └── index.html               # Interactive risk inspector & live stream dashboard
├── app.py                       # Flask scoring API & live transaction stream simulator
├── train_model.py               # Feature engineering, two-stage training & cost optimization
└── requirements.txt             # Project dependencies
```

## Run Locally
```bash
git clone https://github.com/Meghamala-13/fraud-detection-engine.git
cd fraud-detection-engine
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` in your browser to inspect transactions or start the live payment stream simulator.