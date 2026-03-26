"""
FastAPI backend for the Customer Churn Prediction API.
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml.artifacts.train_model import engineer_features, train

BASE_DIR = Path(__file__).parent
ARTIFACT_DIR = BASE_DIR / "ml" / "artifacts"
MODELS = {}
META = {}
REQUIRED_ARTIFACTS = [
    "metadata.json",
    "scaler.pkl",
    "logistic_regression.pkl",
    "random_forest.pkl",
    "ensemble.pkl",
]


def load_artifacts():
    global MODELS, META

    missing_artifacts = [
        artifact_name for artifact_name in REQUIRED_ARTIFACTS
        if not (ARTIFACT_DIR / artifact_name).exists()
    ]

    if missing_artifacts:
        print("Training model...")
        META = train(str(ARTIFACT_DIR))
    else:
        with open(ARTIFACT_DIR / "metadata.json", encoding="utf-8") as f:
            META = json.load(f)

    MODELS["scaler"] = joblib.load(ARTIFACT_DIR / "scaler.pkl")
    MODELS["logistic_regression"] = joblib.load(ARTIFACT_DIR / "logistic_regression.pkl")
    MODELS["random_forest"] = joblib.load(ARTIFACT_DIR / "random_forest.pkl")
    MODELS["ensemble"] = joblib.load(ARTIFACT_DIR / "ensemble.pkl")

    print("Models loaded successfully")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Customer Churn API",
    version="1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerInput(BaseModel):
    tenure_months: int
    monthly_charges: float
    total_charges: float
    num_products: int
    num_support_calls: int
    satisfaction_score: int
    contract_type: str
    payment_method: str
    internet_service: str
    online_security: str = "No"
    tech_support: str = "No"
    paperless_billing: str = "Yes"
    gender: str = "Male"
    senior_citizen: int = 0
    partner: str = "No"
    dependents: str = "No"
    model_choice: str = "ensemble"


def customer_to_df(customer: CustomerInput) -> pd.DataFrame:
    return pd.DataFrame([customer.model_dump()])


def run_prediction(customer: CustomerInput) -> dict:
    df = customer_to_df(customer)
    df_fe = engineer_features(df)

    features = META["features"]
    x = df_fe[features].values
    x_scaled = MODELS["scaler"].transform(x)

    model = MODELS[customer.model_choice]
    probability = float(model.predict_proba(x_scaled)[0, 1])

    return {
        "churn_probability": probability,
        "prediction": probability > 0.5,
    }


@app.get("/")
def home():
    return {"message": "Churn API running"}


@app.post("/predict")
def predict(customer: CustomerInput):
    if not MODELS:
        raise HTTPException(status_code=500, detail="Models not loaded")

    if customer.model_choice not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model_choice: {customer.model_choice}")

    return run_prediction(customer)


@app.get("/health")
def health():
    return {"status": "ok"}
