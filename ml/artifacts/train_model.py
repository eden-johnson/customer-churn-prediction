"""
Customer Churn Prediction - ML Pipeline
Logistic Regression + Random Forest with optional SMOTE for class imbalance.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import warnings

warnings.filterwarnings("ignore")


def get_smote():
    """Import SMOTE only when training actually runs."""
    try:
        from imblearn.over_sampling import SMOTE

        return SMOTE, True
    except ImportError:
        print("Warning: imbalanced-learn not installed in the active Python environment. SMOTE will be skipped.")
        return None, False


def generate_dataset(n_samples: int = 10500, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic churn dataset."""
    rng = np.random.RandomState(random_state)

    data = {
        "customer_id": [f"CUST_{i:05d}" for i in range(n_samples)],
        "tenure_months": rng.randint(1, 73, n_samples),
        "monthly_charges": rng.uniform(20, 120, n_samples).round(2),
        "total_charges": rng.uniform(100, 8000, n_samples).round(2),
        "num_products": rng.randint(1, 6, n_samples),
        "num_support_calls": rng.randint(0, 15, n_samples),
        "satisfaction_score": rng.randint(1, 11, n_samples),
        "contract_type": rng.choice(["Month-to-Month", "One Year", "Two Year"], n_samples, p=[0.55, 0.25, 0.20]),
        "payment_method": rng.choice(["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"], n_samples),
        "internet_service": rng.choice(["DSL", "Fiber Optic", "No"], n_samples, p=[0.35, 0.45, 0.20]),
        "online_security": rng.choice(["Yes", "No", "No Internet"], n_samples),
        "tech_support": rng.choice(["Yes", "No", "No Internet"], n_samples),
        "paperless_billing": rng.choice(["Yes", "No"], n_samples),
        "gender": rng.choice(["Male", "Female"], n_samples),
        "senior_citizen": rng.choice([0, 1], n_samples, p=[0.84, 0.16]),
        "partner": rng.choice(["Yes", "No"], n_samples),
        "dependents": rng.choice(["Yes", "No"], n_samples),
    }

    df = pd.DataFrame(data)

    churn_prob = (
        0.05
        + 0.30 * (df["contract_type"] == "Month-to-Month")
        - 0.15 * (df["tenure_months"] > 36)
        + 0.20 * (df["num_support_calls"] > 5)
        - 0.10 * (df["satisfaction_score"] > 7)
        + 0.10 * (df["payment_method"] == "Electronic Check")
        + 0.05 * (df["senior_citizen"] == 1)
        - 0.05 * (df["partner"] == "Yes")
        + rng.normal(0, 0.05, n_samples)
    ).clip(0.02, 0.98)

    df["churn"] = (rng.uniform(0, 1, n_samples) < churn_prob).astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features for better predictive power."""
    df = df.copy()

    df["avg_monthly_spend"] = (df["total_charges"] / df["tenure_months"].replace(0, 1)).round(2)
    df["call_per_month"] = (df["num_support_calls"] / df["tenure_months"].replace(0, 1)).round(3)
    df["charge_per_product"] = (df["monthly_charges"] / df["num_products"]).round(2)
    df["high_value_customer"] = (df["total_charges"] > df["total_charges"].quantile(0.75)).astype(int)
    df["low_satisfaction"] = (df["satisfaction_score"] <= 4).astype(int)
    df["long_tenure"] = (df["tenure_months"] > 24).astype(int)
    df["many_calls"] = (df["num_support_calls"] > 5).astype(int)

    label_cols = [
        "contract_type",
        "payment_method",
        "internet_service",
        "online_security",
        "tech_support",
        "paperless_billing",
        "gender",
        "partner",
        "dependents",
    ]
    for col in label_cols:
        le = LabelEncoder()
        df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    numeric = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "num_products",
        "num_support_calls",
        "satisfaction_score",
        "senior_citizen",
        "avg_monthly_spend",
        "call_per_month",
        "charge_per_product",
        "high_value_customer",
        "low_satisfaction",
        "long_tenure",
        "many_calls",
    ]
    encoded = [col for col in df.columns if col.endswith("_enc")]
    return numeric + encoded


def train(save_dir: str = "ml/artifacts") -> dict:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    smote_cls, smote_available = get_smote()

    print("=" * 60)
    print("  Customer Churn Prediction - ML Pipeline")
    print("=" * 60)

    print("\n[1/5] Generating dataset ...")
    df = generate_dataset(10500)
    print(f"      Records: {len(df):,}  |  Churn rate: {df['churn'].mean():.1%}")

    print("[2/5] Engineering features ...")
    df_fe = engineer_features(df)
    features = get_feature_columns(df_fe)
    x = df_fe[features].values
    y = df_fe["churn"].values
    print(f"      Features: {len(features)}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[3/5] Baseline models (no SMOTE) ...")
    scaler_base = StandardScaler()
    x_train_scaled = scaler_base.fit_transform(x_train)
    x_test_scaled_base = scaler_base.transform(x_test)

    lr_base = LogisticRegression(max_iter=500, random_state=42)
    lr_base.fit(x_train_scaled, y_train)
    f1_base = f1_score(y_test, lr_base.predict(x_test_scaled_base))
    print(f"      Logistic Regression F1 (baseline): {f1_base:.4f}")

    print("[4/5] Applying SMOTE + training final models ...")
    if smote_available:
        smote = smote_cls(random_state=42, k_neighbors=5)
        x_resampled, y_resampled = smote.fit_resample(x_train, y_train)
        print(f"      After SMOTE - majority: {(y_resampled == 0).sum():,}  minority: {(y_resampled == 1).sum():,}")
    else:
        x_resampled, y_resampled = x_train, y_train
        print("      SMOTE skipped (imbalanced-learn not installed)")

    scaler = StandardScaler()
    x_resampled_scaled = scaler.fit_transform(x_resampled)
    x_test_scaled = scaler.transform(x_test)

    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42, class_weight="balanced")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    lr.fit(x_resampled_scaled, y_resampled)
    rf.fit(x_resampled_scaled, y_resampled)

    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf)],
        voting="soft",
        weights=[1, 2],
    )
    ensemble.fit(x_resampled_scaled, y_resampled)

    print("[5/5] Evaluating ...")
    results = {}
    for name, model in [("logistic_regression", lr), ("random_forest", rf), ("ensemble", ensemble)]:
        pred = model.predict(x_test_scaled)
        prob = model.predict_proba(x_test_scaled)[:, 1]
        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred)
        auc = roc_auc_score(y_test, prob)
        prec = precision_score(y_test, pred)
        rec = recall_score(y_test, pred)
        results[name] = {
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "auc_roc": round(auc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }
        print(f"      [{name}]  Acc={acc:.3f}  F1={f1:.3f}  AUC={auc:.3f}")

    f1_smote = results["ensemble"]["f1"]
    f1_improvement = round((f1_smote - f1_base) / f1_base * 100, 1)
    print(f"\n  F1 improvement from SMOTE: +{f1_improvement}%  (baseline {f1_base:.3f} -> {f1_smote:.3f})")

    feature_importance = dict(zip(features, rf.feature_importances_.tolist()))
    top_features = sorted(feature_importance, key=feature_importance.get, reverse=True)[:10]

    joblib.dump(scaler, f"{save_dir}/scaler.pkl")
    joblib.dump(lr, f"{save_dir}/logistic_regression.pkl")
    joblib.dump(rf, f"{save_dir}/random_forest.pkl")
    joblib.dump(ensemble, f"{save_dir}/ensemble.pkl")

    meta = {
        "features": features,
        "results": results,
        "f1_improvement_pct": f1_improvement,
        "top_features": top_features,
        "dataset_size": len(df),
        "churn_rate": round(df["churn"].mean(), 4),
        "smote_applied": smote_available,
    }
    with open(f"{save_dir}/metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Artifacts saved to '{save_dir}/'")
    print("=" * 60)
    return meta


if __name__ == "__main__":
    train()
