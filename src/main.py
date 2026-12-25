from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from src.schemas import PredictionResponseSchema, TransactionSchema

MODEL_PATH = Path("models/model.joblib")
LOG_PATH = Path("logs/suspicious_transactions.log")


def write_suspicious_log(
    transaction_id: str,
    user_id: int,
    amount: float,
    probability: float,
    timestamp: str,
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = (
        f"{timestamp} | HIGH | tx_id={transaction_id} | "
        f"user_id={user_id} | amount={amount} | prob={probability}\n"
    )
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line)


def build_prediction(
    probability: float,
) -> tuple[bool, float, str]:
    rounded_prob = round(float(probability), 4)
    is_fraud = rounded_prob >= 0.5

    if rounded_prob < 0.3:
        risk_level = "LOW"
    elif rounded_prob < 0.7:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return is_fraud, rounded_prob, risk_level


def transaction_to_dict(tx: TransactionSchema) -> dict:
    return {
        "user_id": tx.user_id,
        "amount": tx.amount,
        "merchant_category": tx.merchant_category.value,
        "location_lat": tx.location_lat,
        "location_lon": tx.location_lon,
        "is_international": tx.is_international,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        app.state.model = joblib.load(MODEL_PATH)
    else:
        app.state.model = None
    yield
    app.state.model = None


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


@app.get("/health")
def health():
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )
    return {"status": "ok", "model_loaded": True}


@app.post("/v1/predict", response_model=PredictionResponseSchema)
def predict(transaction: TransactionSchema, background_tasks: BackgroundTasks):
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    
    df = pd.DataFrame([transaction_to_dict(transaction)])
    raw_probability = app.state.model.predict_proba(df)[0][1]

    is_fraud, fraud_probability, risk_level = build_prediction(raw_probability)
    tx_id = uuid4()
    now_utc = datetime.now(timezone.utc)

    if risk_level == "HIGH":
        background_tasks.add_task(
            write_suspicious_log,
            str(tx_id),
            transaction.user_id,
            transaction.amount,
            fraud_probability,
            now_utc.isoformat(),
        )

    return PredictionResponseSchema(
        transaction_id=tx_id,
        timestamp=now_utc,
        is_fraud=is_fraud,
        fraud_probability=fraud_probability,
        risk_level=risk_level,
    )


@app.post("/v1/predict/batch", response_model=list[PredictionResponseSchema])
def predict_batch(
    transactions: list[TransactionSchema],
    background_tasks: BackgroundTasks,
):
    if len(transactions) > 50:
        raise HTTPException(
            status_code=400,
            detail="Maximum 50 transactions per batch",
        )

    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded",
        )

    if not transactions:
        return []

    df = pd.DataFrame([transaction_to_dict(tx) for tx in transactions])
    probabilities = app.state.model.predict_proba(df)[:, 1]

    results: list[PredictionResponseSchema] = []
    for tx, raw_prob in zip(transactions, probabilities):
        is_fraud, fraud_probability, risk_level = build_prediction(raw_prob)
        tx_id = uuid4()
        now_utc = datetime.now(timezone.utc)

        if risk_level == "HIGH":
            background_tasks.add_task(
                write_suspicious_log,
                str(tx_id),
                tx.user_id,
                tx.amount,
                fraud_probability,
                now_utc.isoformat(),
            )

        results.append(
            PredictionResponseSchema(
                transaction_id=tx_id,
                timestamp=now_utc,
                is_fraud=is_fraud,
                fraud_probability=fraud_probability,
                risk_level=risk_level,
            )
        )

    return results