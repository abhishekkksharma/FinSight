"""Prediction interface for the trained expense model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

# Silence Windows Python 3.13 joblib loky wmic warning
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)

import joblib
import pandas as pd

try:
    from .preprocess import (
        FEATURE_COLUMNS,
        normalize_city_tier,
        normalize_occupation,
        normalize_prediction_input,
    )
    from .utils import CALIBRATION_PATH, MODEL_PATH
except ImportError:
    from preprocess import (
        FEATURE_COLUMNS,
        normalize_city_tier,
        normalize_occupation,
        normalize_prediction_input,
    )
    from utils import CALIBRATION_PATH, MODEL_PATH


# =============================================================================
# Load the serialized trained pipeline, with a clear error if it is missing.
# =============================================================================
def load_model(model_path: Path = MODEL_PATH):
    """Load the fitted model pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python src/train.py` first."
        )
    return joblib.load(model_path)


# =============================================================================
# Validate one user profile, normalize its labels, and predict monthly expenses.
# =============================================================================
def predict_expense(
    income: float,
    age: int,
    dependents: int,
    occupation: str,
    city_tier: str,
    model_path: Path = MODEL_PATH,
) -> float:
    """Predict a user's expected monthly expense."""
    if income <= 0:
        raise ValueError("Income must be greater than zero.")
    if age < 0 or age > 120:
        raise ValueError("Age must be between 0 and 120.")
    if dependents < 0 or dependents > 4:
        raise ValueError("Dependents must be between 0 and 4.")

    model = load_model(model_path)
    payload = pd.DataFrame(
        [
            {
                "Income": income,
                "Age": age,
                "Dependents": dependents,
                "Occupation": occupation,
                "City_Tier": city_tier,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    payload = normalize_prediction_input(payload)
    prediction = model.predict(payload)[0]
    calibrated_prediction = apply_behavioral_calibration(
        prediction=float(prediction),
        age=age,
        dependents=dependents,
        income=income,
    )
    return round(float(calibrated_prediction), 2)


# =============================================================================
# Split a predicted monthly expense into user-friendly spending categories.
# =============================================================================
def estimate_expense_breakdown(
    predicted_expense: float,
    age: int,
    dependents: int,
    occupation: str,
    city_tier: str,
) -> dict[str, float]:
    """Estimate individual expense categories summing to predicted_expense."""
    occ = str(normalize_occupation(occupation))
    tier = str(normalize_city_tier(city_tier))
    tier_mult = {"Tier_1": 1.18, "Tier_2": 1.00, "Tier_3": 0.84}.get(tier, 1.00)

    weights = {
        "Rent": 0.36 * tier_mult,
        "Groceries": 0.20 + 0.04 * max(0, dependents),
        "Transport": 0.08 if occ == "Retired" else 0.13,
        "Insurance": 0.09 if age >= 45 else 0.07,
        "Loan Repayment": 0.04 if occ == "Student" else 0.11,
        "Education": (0.09 + 0.03 * dependents) if dependents > 0 else 0.0,
    }
    total_weight = sum(weights.values()) or 1.0
    breakdown = {
        label: round(float(predicted_expense) * (weight / total_weight), 2)
        for label, weight in weights.items()
    }
    # Adjust largest category by rounding residual so categories sum cleanly
    residual = round(float(predicted_expense) - sum(breakdown.values()), 2)
    if residual != 0:
        breakdown["Rent"] = round(breakdown["Rent"] + residual, 2)
    return breakdown


# =============================================================================
# Read optional data-derived calibration values without requiring the file.
# =============================================================================
def load_calibration(path: Path = CALIBRATION_PATH) -> dict[str, Any]:
    """Load optional behavioral calibration values."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# =============================================================================
# Apply bounded age and dependent adjustments to a base model prediction.
# =============================================================================
def apply_behavioral_calibration(
    prediction: float,
    age: int,
    dependents: int,
    income: float = 0.0,
    calibration_path: Path = CALIBRATION_PATH,
) -> float:
    """Apply small empirical adjustments for weak but user-visible features."""
    calibration = load_calibration(calibration_path)
    if not calibration:
        return prediction

    dependent_baseline = float(calibration.get("dependent_baseline", 0.0))
    dependent_effect = float(calibration.get("dependent_effect_per_person", 0.0))
    dependent_adjustment = (dependents - dependent_baseline) * dependent_effect
    age_adjustment = float(
        calibration.get("age_band_offsets", {}).get(get_age_band(age), 0.0)
    )
    result = prediction + dependent_adjustment + age_adjustment
    if income > 0:
        # Bounded between 5% and 95% of income
        result = max(income * 0.05, min(result, income * 0.95))
    else:
        result = max(0.0, result)
    return result


# =============================================================================
# Map an age to the label used by the saved calibration table.
# =============================================================================
def get_age_band(age: int) -> str:
    """Return the configured age band label for calibration."""
    if age <= 25:
        return "18-25"
    if age <= 35:
        return "26-35"
    if age <= 45:
        return "36-45"
    if age <= 55:
        return "46-55"
    return "56+"


# =============================================================================
# Compare post-EMI surplus with the selected monthly savings buffer.
# =============================================================================
def assess_affordability(
    income: float,
    predicted_expense: float,
    monthly_emi: float,
    tenure_years: int = 5,
    min_savings_rate: float = 0.20,
) -> dict[str, Any]:
    """Assess affordability for an additional monthly EMI."""
    if income <= 0:
        raise ValueError("Income must be greater than zero.")
    if monthly_emi < 0:
        raise ValueError("Monthly EMI cannot be negative.")
    if tenure_years <= 0:
        raise ValueError("Tenure must be at least one year.")
    if not 0 <= min_savings_rate < 1:
        raise ValueError("Minimum savings rate must be between 0 and 1.")

    current_surplus = income - predicted_expense
    surplus_after_emi = current_surplus - monthly_emi
    required_monthly_buffer = income * min_savings_rate
    emi_to_income_ratio = monthly_emi / income
    total_emi_commitment = monthly_emi * tenure_years * 12
    is_affordable = surplus_after_emi >= required_monthly_buffer

    if is_affordable:
        verdict = "Affordable"
        reason = "Projected surplus after EMI meets the selected savings buffer."
    elif surplus_after_emi >= 0:
        verdict = "Tight"
        reason = "EMI is payable, but it leaves less than the selected savings buffer."
    else:
        verdict = "Not Affordable"
        reason = "Predicted expenses plus EMI exceed monthly income."

    return {
        "verdict": verdict,
        "reason": reason,
        "income": round(float(income), 2),
        "predicted_monthly_expense": round(float(predicted_expense), 2),
        "monthly_emi": round(float(monthly_emi), 2),
        "tenure_years": int(tenure_years),
        "total_emi_commitment": round(float(total_emi_commitment), 2),
        "current_surplus": round(float(current_surplus), 2),
        "surplus_after_emi": round(float(surplus_after_emi), 2),
        "required_monthly_buffer": round(float(required_monthly_buffer), 2),
        "emi_to_income_ratio": round(float(emi_to_income_ratio), 4),
    }


# =============================================================================
# Define and parse command-line inputs for direct backend predictions.
# =============================================================================
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Predict monthly expense.")
    parser.add_argument("--income", type=float, required=True)
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--dependents", type=int, required=True)
    parser.add_argument("--occupation", type=str, required=True)
    parser.add_argument("--city-tier", type=str, required=True)
    parser.add_argument("--emi", type=float, default=None, help="Optional monthly EMI to assess.")
    parser.add_argument("--years", type=int, default=5, help="Loan tenure in years.")
    parser.add_argument(
        "--min-savings-rate",
        type=float,
        default=0.20,
        help="Required post-EMI monthly buffer as a fraction of income.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        predicted_expense = predict_expense(
            income=args.income,
            age=args.age,
            dependents=args.dependents,
            occupation=args.occupation,
            city_tier=args.city_tier,
        )
    except ValueError as error:
        raise SystemExit(f"Input error: {error}") from error

    print(f"Predicted Monthly Expense: {predicted_expense:.2f}")
    if args.emi is not None:
        affordability = assess_affordability(
            income=args.income,
            predicted_expense=predicted_expense,
            monthly_emi=args.emi,
            tenure_years=args.years,
            min_savings_rate=args.min_savings_rate,
        )
        print(f"Affordability Verdict: {affordability['verdict']}")
        print(f"Reason: {affordability['reason']}")
        print(f"Surplus After EMI: {affordability['surplus_after_emi']:.2f}")
        print(f"Required Monthly Buffer: {affordability['required_monthly_buffer']:.2f}")
        print(f"Total EMI Commitment: {affordability['total_emi_commitment']:.2f}")
