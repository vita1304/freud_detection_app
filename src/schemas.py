from datetime import datetime
from enum import Enum
from uuid import UUID
from pydantic import BaseModel, Field


class MerchantCategory(str, Enum):
    grocery = "grocery"
    electronics = "electronics"
    travel = "travel"
    entertainment = "entertainment"
    other = "other"


class TransactionSchema(BaseModel):
    user_id: int = Field(gt=0)
    amount: float = Field(gt=0.0, le=100000.0)
    merchant_category: MerchantCategory
    location_lat: float = Field(ge=-90.0, le=90.0)
    location_lon: float = Field(ge=-180.0, le=180.0)
    is_international: bool = False


class PredictionResponseSchema(BaseModel):
    transaction_id: UUID
    timestamp: datetime
    is_fraud: bool
    fraud_probability: float = Field(ge=0.0, le=1.0)
    risk_level: str