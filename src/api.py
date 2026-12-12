"""FastAPI backend for expense and affordability predictions."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from src.predict import (
        assess_affordability,
        estimate_expense_breakdown,
        predict_expense,
    )
    from src.utils import METRICS_PATH
except ImportError:
    try:
        from .predict import (
            assess_affordability,
            estimate_expense_breakdown,
            predict_expense,
        )
        from .utils import METRICS_PATH
    except ImportError:
        from predict import (
            assess_affordability,
            estimate_expense_breakdown,
            predict_expense,
        )
        from utils import METRICS_PATH


# =============================================================================
# Define and validate the JSON fields accepted by the prediction endpoint.
# =============================================================================
class PredictionRequest(BaseModel):
    """Request payload for affordability prediction."""

    income: float = Field(..., gt=0)
    age: int = Field(..., ge=18, le=100)
    dependents: int = Field(..., ge=0, le=4)
    occupation: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    monthly_emi: float = Field(0, ge=0)
    tenure_years: int = Field(5, ge=1, le=40)
    min_savings_rate: float = Field(0.20, ge=0, lt=1)


# =============================================================================
# Define the JSON structure returned after a successful prediction.
# =============================================================================
class PredictionResponse(BaseModel):
    """Response payload returned to the frontend."""

    predicted_monthly_expense: float
    expense_breakdown: dict[str, float]
    affordability: dict[str, Any]


app = FastAPI(title="Expense Affordability API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
# =============================================================================
# Report whether the API process is reachable and ready to receive requests.
# =============================================================================
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/metrics")
# =============================================================================
# Return saved model evaluation metrics from outputs/metrics.json.
# =============================================================================
def metrics() -> dict[str, Any]:
    """Return trained AI model metrics and metadata."""
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Model metrics not found. Run training first.",
        )
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@app.post("/predict", response_model=PredictionResponse)
# =============================================================================
# Convert a validated request into an expense prediction and EMI assessment.
# =============================================================================
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Predict monthly expense and assess EMI affordability."""
    try:
        expense = predict_expense(
            income=payload.income,
            age=payload.age,
            dependents=payload.dependents,
            occupation=payload.occupation,
            city_tier=payload.city_tier,
        )
        breakdown = estimate_expense_breakdown(
            predicted_expense=expense,
            age=payload.age,
            dependents=payload.dependents,
            occupation=payload.occupation,
            city_tier=payload.city_tier,
        )
        affordability = assess_affordability(
            income=payload.income,
            predicted_expense=expense,
            monthly_emi=payload.monthly_emi,
            tenure_years=payload.tenure_years,
            min_savings_rate=payload.min_savings_rate,
        )
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return PredictionResponse(
        predicted_monthly_expense=expense,
        expense_breakdown=breakdown,
        affordability=affordability,
    )
