import os
import random
import time
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

ARTIFACT_PATH = os.path.join("artifacts", "fraud_pipeline.joblib")
if not os.path.exists(ARTIFACT_PATH):
    raise FileNotFoundError(
        f"Model artifact not found at '{ARTIFACT_PATH}'. Run 'python train_model.py' first."
    )

artifact = joblib.load(ARTIFACT_PATH)
preprocessor = artifact["preprocessor"]
iso_forest = artifact["iso_forest"]
classifier = artifact["classifier"]
NUMERIC_FEATURES = artifact["numeric_features"]
CATEGORICAL_FEATURES = artifact["categorical_features"]
OPTIMAL_THRESHOLD = float(artifact["optimal_threshold"])
MODEL_METRICS = artifact["metrics"]


def extract_behavioral_signals(tx: dict, amount_ratio: float, anomaly_score: float) -> list[dict]:
    """Identifies human-readable risk or trust indicators for analyst review."""
    signals = []

    if anomaly_score > 0.05:
        signals.append({
            "severity": "high",
            "text": f"Isolation Forest outlier flag (anomaly score: +{anomaly_score:.3f} vs normal baseline)"
        })
    elif anomaly_score > -0.02:
        signals.append({
            "severity": "medium",
            "text": f"Borderline behavioral pattern (anomaly score: {anomaly_score:+.3f})"
        })

    if amount_ratio >= 3.0:
        signals.append({
            "severity": "high",
            "text": f"Spend spike: ${tx['amount_usd']:.2f} is {amount_ratio:.1f}x user's ${tx['avg_user_amount_usd']:.2f} average"
        })
    elif amount_ratio >= 1.8:
        signals.append({
            "severity": "medium",
            "text": f"Elevated spend: {amount_ratio:.1f}x higher than user's typical transaction"
        })

    if tx["txns_last_1h"] >= 3:
        signals.append({
            "severity": "high",
            "text": f"High card velocity: {tx['txns_last_1h']} transactions attempted in the last 1 hour"
        })

    if tx["distance_from_home_km"] >= 500:
        signals.append({
            "severity": "high",
            "text": f"Impossible/distant geo-jump: {tx['distance_from_home_km']:.0f} km from home location"
        })
    elif tx["distance_from_home_km"] >= 150:
        signals.append({
            "severity": "medium",
            "text": f"Unusual location: {tx['distance_from_home_km']:.0f} km from home location"
        })

    if tx["device_type"] == "Unknown_Emulator":
        signals.append({
            "severity": "high",
            "text": "High-risk device fingerprint: Unknown Emulator detected"
        })

    if tx["entry_mode"] == "Manual_Keyed":
        signals.append({
            "severity": "medium",
            "text": "Card-not-present Manual Keyed entry mode"
        })

    if tx["merchant_category"] == "Crypto_Exchange":
        signals.append({
            "severity": "high",
            "text": "High-liquidation merchant category: Crypto Exchange"
        })

    if tx["is_international"] == 1:
        signals.append({
            "severity": "medium",
            "text": "Cross-border international transaction"
        })

    if tx["account_age_days"] < 30:
        signals.append({
            "severity": "medium",
            "text": f"Newly created account ({tx['account_age_days']} days old)"
        })

    if 1 <= tx["hour_of_day"] <= 5:
        signals.append({
            "severity": "medium",
            "text": f"Off-hours activity at {tx['hour_of_day']:02d}:00 local time"
        })

    if not signals:
        signals.append({
            "severity": "low",
            "text": f"Consistent spend ({amount_ratio:.1f}x baseline), normal velocity, and trusted device"
        })

    return signals[:5]


def score_transaction(raw_tx: dict) -> dict:
    """Runs two-stage hybrid inference (Isolation Forest + Gradient Boosting) and cost decisioning."""
    tx = {
        "transaction_id": str(raw_tx.get("transaction_id") or f"TXN-{random.randint(200000, 999999)}"),
        "amount_usd": float(raw_tx["amount_usd"]),
        "avg_user_amount_usd": float(raw_tx["avg_user_amount_usd"]),
        "txns_last_1h": int(raw_tx["txns_last_1h"]),
        "txns_last_24h": int(raw_tx["txns_last_24h"]),
        "distance_from_home_km": float(raw_tx["distance_from_home_km"]),
        "hour_of_day": int(raw_tx["hour_of_day"]),
        "account_age_days": int(raw_tx["account_age_days"]),
        "is_international": int(raw_tx["is_international"]),
        "merchant_category": str(raw_tx["merchant_category"]),
        "device_type": str(raw_tx["device_type"]),
        "entry_mode": str(raw_tx["entry_mode"]),
    }

    start_time = time.perf_counter()

    amount_ratio = round(tx["amount_usd"] / max(tx["avg_user_amount_usd"], 1.0), 3)
    row = tx.copy()
    row["amount_to_avg_ratio"] = amount_ratio

    input_df = pd.DataFrame([row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    X_proc = preprocessor.transform(input_df)

    # Stage 1: Unsupervised anomaly score (positive = stronger outlier deviation)
    anomaly_score = float(-iso_forest.decision_function(X_proc)[0])
    X_hybrid = np.hstack([X_proc, np.array([[anomaly_score]])])

    # Stage 2: Supervised fraud probability
    fraud_prob = float(classifier.predict_proba(X_hybrid)[0][1])

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Cost-optimized decisioning with Step-Up 2FA gray zone
    challenge_cutoff = round(max(0.15, OPTIMAL_THRESHOLD * 0.55), 2)
    if fraud_prob >= OPTIMAL_THRESHOLD:
        decision = "BLOCK"
        decision_label = "BLOCK TRANSACTION"
    elif fraud_prob >= challenge_cutoff:
        decision = "CHALLENGE"
        decision_label = "STEP-UP 2FA CHALLENGE"
    else:
        decision = "APPROVE"
        decision_label = "APPROVE"

    signals = extract_behavioral_signals(tx, amount_ratio, anomaly_score)

    return {
        "transaction": tx,
        "amount_to_avg_ratio": amount_ratio,
        "anomaly_score": round(anomaly_score, 4),
        "fraud_probability_pct": round(fraud_prob * 100, 2),
        "optimal_threshold_pct": round(OPTIMAL_THRESHOLD * 100, 1),
        "challenge_cutoff_pct": round(challenge_cutoff * 100, 1),
        "decision": decision,
        "decision_label": decision_label,
        "latency_ms": latency_ms,
        "signals": signals,
    }


def generate_stream_sample() -> dict:
    """Generates a realistic incoming payment event for the live stream simulator."""
    roll = random.random()
    if roll < 0.74:
        avg_amt = round(random.uniform(25.0, 140.0), 2)
        amt = round(avg_amt * random.uniform(0.5, 1.45), 2)
        h1 = random.choice([0, 0, 1, 1, 2])
        return {
            "amount_usd": amt,
            "avg_user_amount_usd": avg_amt,
            "txns_last_1h": h1,
            "txns_last_24h": h1 + random.randint(0, 4),
            "distance_from_home_km": round(random.uniform(0.5, 35.0), 1),
            "hour_of_day": random.randint(8, 22),
            "account_age_days": random.randint(120, 1600),
            "is_international": 0,
            "merchant_category": random.choice(["Grocery", "Retail", "Dining", "Electronics"]),
            "device_type": random.choice(["Mobile_App", "POS_Terminal", "Web_Browser"]),
            "entry_mode": random.choice(["Chip_PIN", "Contactless", "Online_Card"]),
        }
    elif roll < 0.88:
        avg_amt = round(random.uniform(45.0, 110.0), 2)
        amt = round(avg_amt * random.uniform(2.1, 3.4), 2)
        return {
            "amount_usd": amt,
            "avg_user_amount_usd": avg_amt,
            "txns_last_1h": random.randint(2, 3),
            "txns_last_24h": random.randint(4, 7),
            "distance_from_home_km": round(random.uniform(140.0, 420.0), 1),
            "hour_of_day": random.choice([0, 6, 23]),
            "account_age_days": random.randint(25, 180),
            "is_international": random.choice([0, 1]),
            "merchant_category": random.choice(["Travel", "Electronics", "Retail"]),
            "device_type": random.choice(["Web_Browser", "Mobile_App"]),
            "entry_mode": random.choice(["Online_Card", "Manual_Keyed"]),
        }
    else:
        avg_amt = round(random.uniform(35.0, 90.0), 2)
        amt = round(avg_amt * random.uniform(5.5, 14.0), 2)
        return {
            "amount_usd": amt,
            "avg_user_amount_usd": avg_amt,
            "txns_last_1h": random.randint(4, 8),
            "txns_last_24h": random.randint(7, 15),
            "distance_from_home_km": round(random.uniform(850.0, 3200.0), 1),
            "hour_of_day": random.randint(1, 4),
            "account_age_days": random.randint(2, 22),
            "is_international": 1,
            "merchant_category": random.choice(["Crypto_Exchange", "Electronics", "Travel"]),
            "device_type": random.choice(["Unknown_Emulator", "Web_Browser"]),
            "entry_mode": random.choice(["Manual_Keyed", "Online_Card"]),
        }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", metrics=MODEL_METRICS)


@app.route("/score", methods=["POST"])
def score():
    try:
        payload = request.get_json(force=True)
        result = score_transaction(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/stream-event", methods=["GET"])
def stream_event():
    try:
        sample_tx = generate_stream_sample()
        result = score_transaction(sample_tx)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)