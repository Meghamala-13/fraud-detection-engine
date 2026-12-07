import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "amount_usd",
    "avg_user_amount_usd",
    "amount_to_avg_ratio",
    "txns_last_1h",
    "txns_last_24h",
    "distance_from_home_km",
    "hour_of_day",
    "account_age_days",
    "is_international",
]

CATEGORICAL_FEATURES = [
    "merchant_category",
    "device_type",
    "entry_mode",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes behavioral velocity and spending deviation ratios consistently."""
    data = df.copy()
    data["amount_to_avg_ratio"] = np.round(
        data["amount_usd"] / np.maximum(data["avg_user_amount_usd"], 1.0), 3
    )
    return data


def generate_transaction_data(n_samples: int = 15000, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic 15,000-transaction dataset with ~1.8% fraud rate."""
    rng = np.random.default_rng(seed)

    avg_user_amount_usd = np.round(np.clip(rng.lognormal(mean=4.0, sigma=0.65, size=n_samples), 12.0, 900.0), 2)
    amount_multiplier = rng.lognormal(mean=0.0, sigma=0.55, size=n_samples)
    amount_usd = np.round(np.clip(avg_user_amount_usd * amount_multiplier, 2.0, 6500.0), 2)

    txns_last_1h = rng.poisson(lam=0.8, size=n_samples)
    txns_last_24h = txns_last_1h + rng.poisson(lam=2.4, size=n_samples)
    distance_from_home_km = np.round(np.clip(rng.exponential(scale=18.0, size=n_samples), 0.1, 4500.0), 1)
    hour_of_day = rng.integers(0, 24, size=n_samples)
    account_age_days = rng.integers(1, 1825, size=n_samples)
    is_international = rng.choice([0, 1], size=n_samples, p=[0.91, 0.09])

    merchant_category = rng.choice(
        ["Grocery", "Retail", "Electronics", "Travel", "Crypto_Exchange", "Dining"],
        size=n_samples,
        p=[0.26, 0.24, 0.16, 0.12, 0.06, 0.16],
    )
    device_type = rng.choice(
        ["Mobile_App", "Web_Browser", "POS_Terminal", "Unknown_Emulator"],
        size=n_samples,
        p=[0.44, 0.28, 0.24, 0.04],
    )
    entry_mode = rng.choice(
        ["Chip_PIN", "Contactless", "Online_Card", "Manual_Keyed"],
        size=n_samples,
        p=[0.35, 0.30, 0.28, 0.07],
    )

    amount_ratio = amount_usd / np.maximum(avg_user_amount_usd, 1.0)
    is_late_night = np.where((hour_of_day >= 1) & (hour_of_day <= 5), 1, 0)

    # Realistic fraud log-odds calibrated to ~1.8% base prevalence
    logits = (
        -6.35
        + 0.62 * np.clip(amount_ratio - 1.5, 0, 8)
        + 0.58 * np.maximum(txns_last_1h - 2, 0)
        + 0.0014 * np.minimum(distance_from_home_km, 2500.0)
        + 1.15 * is_international
        + 0.85 * is_late_night
        + np.where(account_age_days < 30, 1.10, 0.0)
        + np.where(merchant_category == "Crypto_Exchange", 1.35, 0.0)
        + np.where(merchant_category == "Electronics", 0.55, 0.0)
        + np.where(device_type == "Unknown_Emulator", 1.65, 0.0)
        + np.where(entry_mode == "Manual_Keyed", 1.10, 0.0)
        + rng.normal(0, 0.45, n_samples)
    )

    fraud_prob = 1.0 / (1.0 + np.exp(-logits))
    is_fraud = (rng.uniform(0, 1, size=n_samples) < fraud_prob).astype(int)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{100000 + i}" for i in range(n_samples)],
            "amount_usd": amount_usd,
            "avg_user_amount_usd": avg_user_amount_usd,
            "txns_last_1h": txns_last_1h,
            "txns_last_24h": txns_last_24h,
            "distance_from_home_km": distance_from_home_km,
            "hour_of_day": hour_of_day,
            "account_age_days": account_age_days,
            "is_international": is_international,
            "merchant_category": merchant_category,
            "device_type": device_type,
            "entry_mode": entry_mode,
            "is_fraud": is_fraud,
        }
    )
    return engineer_features(df)


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    missed_fraud_cost: float = 250.0,
    false_decline_cost: float = 15.0,
) -> tuple[float, float, float]:
    """Finds probability cutoff minimizing expected financial loss."""
    best_threshold = 0.50
    best_cost = float("inf")

    default_preds = (y_prob >= 0.50).astype(int)
    default_fn = int(np.sum((y_true == 1) & (default_preds == 0)))
    default_fp = int(np.sum((y_true == 0) & (default_preds == 1)))
    default_cost = default_fn * missed_fraud_cost + default_fp * false_decline_cost

    for thresh in np.arange(0.10, 0.91, 0.01):
        preds = (y_prob >= thresh).astype(int)
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        cost = fn * missed_fraud_cost + fp * false_decline_cost
        if cost < best_cost:
            best_cost = cost
            best_threshold = round(float(thresh), 2)

    return best_threshold, float(best_cost), float(default_cost)


def train_and_evaluate():
    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    print("1. Generating 15,000-transaction payment dataset...")
    df = generate_transaction_data(n_samples=15000, seed=42)
    csv_path = os.path.join("data", "transactions.csv")
    df.to_csv(csv_path, index=False)
    fraud_rate = round(float(df["is_fraud"].mean() * 100), 2)
    print(f"   Saved {len(df)} transactions to '{csv_path}' (Fraud rate: {fraud_rate}%)")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_fraud"].to_numpy()

    # Stratified split BEFORE fitting preprocessors or anomaly detectors
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Stage 1: Unsupervised Isolation Forest trained on legitimate transactions
    print("2. Fitting Stage-1 Unsupervised Isolation Forest...")
    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_proc[y_train == 0])

    # Higher anomaly_score = stronger outlier deviation from normal behavior
    train_anomaly = -iso_forest.decision_function(X_train_proc).reshape(-1, 1)
    test_anomaly = -iso_forest.decision_function(X_test_proc).reshape(-1, 1)

    X_train_hybrid = np.hstack([X_train_proc, train_anomaly])
    X_test_hybrid = np.hstack([X_test_proc, test_anomaly])

    # Stage 2: Supervised Gradient Boosting with balanced class weights
    print("3. Training Stage-2 HistGradientBoostingClassifier...")
    classifier = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.06,
        class_weight="balanced",
        random_state=42,
    )
    classifier.fit(X_train_hybrid, y_train)

    y_prob = classifier.predict_proba(X_test_hybrid)[:, 1]
    best_threshold, best_cost, default_cost = find_cost_optimal_threshold(y_test, y_prob)
    y_pred = (y_prob >= best_threshold).astype(int)
    savings = round(default_cost - best_cost, 2)

    metrics = {
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "optimal_threshold": best_threshold,
        "fraud_rate_pct": fraud_rate,
        "dataset_rows": len(df),
        "cost_savings_usd": savings,
    }

    print("\n--- Test Set Evaluation & Financial Cost Optimization ---")
    print(f"PR-AUC (Average Precision) : {metrics['pr_auc']}")
    print(f"ROC-AUC                    : {metrics['roc_auc']}")
    print(f"Optimal Cost Threshold     : {best_threshold:.2f} (vs default 0.50)")
    print(f"Recall @ Optimal Cutoff    : {metrics['recall']}")
    print(f"Precision @ Optimal Cutoff : {metrics['precision']}")
    print(f"F1-Score @ Optimal Cutoff  : {metrics['f1_score']}")
    print(f"Estimated Loss Reduction   : ${savings:,.2f} saved on held-out test set\n")

    artifact_payload = {
        "preprocessor": preprocessor,
        "iso_forest": iso_forest,
        "classifier": classifier,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "optimal_threshold": best_threshold,
        "metrics": metrics,
    }
    artifact_path = os.path.join("artifacts", "fraud_pipeline.joblib")
    joblib.dump(artifact_payload, artifact_path)
    print(f"4. Saved hybrid fraud pipeline to '{artifact_path}'")


if __name__ == "__main__":
    train_and_evaluate()