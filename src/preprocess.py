"""Data loading, cleaning, feature engineering, and preprocessing."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

# Silence Windows Python 3.13 joblib loky wmic warning before importing sklearn/joblib
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(max(1, (os.cpu_count() or 4) - 1))

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="joblib")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

try:
    from .utils import DATA_PATH, PROCESSED_DATA_PATH
except ImportError:
    from utils import DATA_PATH, PROCESSED_DATA_PATH

# Ensure both 'preprocess' and 'src.preprocess' exist in sys.modules for joblib unpickling
if "preprocess" in sys.modules and "src.preprocess" not in sys.modules:
    sys.modules["src.preprocess"] = sys.modules["preprocess"]
elif "src.preprocess" in sys.modules and "preprocess" not in sys.modules:
    sys.modules["preprocess"] = sys.modules["src.preprocess"]

LOGGER = logging.getLogger(__name__)

FEATURE_COLUMNS = ["Income", "Age", "Dependents", "Occupation", "City_Tier"]
NUMERICAL_FEATURES = ["Income", "Age", "Dependents"]
CATEGORICAL_FEATURES = ["Occupation", "City_Tier"]
REQUIRED_EXPENSE_COLUMNS = ["Rent", "Loan_Repayment", "Insurance", "Groceries", "Transport"]
OPTIONAL_EXPENSE_COLUMNS = ["Education"]
EXPENSE_COLUMNS = REQUIRED_EXPENSE_COLUMNS + OPTIONAL_EXPENSE_COLUMNS
TARGET_COLUMN = "Total_Expense"
RATIO_COLUMN = "Expense_Ratio"
VALID_OCCUPATIONS = {"Professional", "Retired", "Self_Employed", "Student"}
VALID_CITY_TIERS = {"Tier_1", "Tier_2", "Tier_3"}

OCCUPATION_ALIASES = {
    "engineer": "Professional",
    "software engineer": "Professional",
    "developer": "Professional",
    "doctor": "Professional",
    "teacher": "Professional",
    "professional": "Professional",
    "self employed": "Self_Employed",
    "self-employed": "Self_Employed",
    "self_employed": "Self_Employed",
    "business": "Self_Employed",
    "student": "Student",
    "retired": "Retired",
}
CITY_TIER_ALIASES = {
    "tier 1": "Tier_1",
    "tier-1": "Tier_1",
    "tier_1": "Tier_1",
    "1": "Tier_1",
    "tier 2": "Tier_2",
    "tier-2": "Tier_2",
    "tier_2": "Tier_2",
    "2": "Tier_2",
    "tier 3": "Tier_3",
    "tier-3": "Tier_3",
    "tier_3": "Tier_3",
    "3": "Tier_3",
}


# =============================================================================
# Load a CSV dataset and log its source and dimensions for traceability.
# =============================================================================
def load_data(path: Path) -> pd.DataFrame:
    """Load dataset from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    data = pd.read_csv(path)
    LOGGER.info("Loaded dataset from %s | shape: %s", path, data.shape)
    return data


# =============================================================================
# Stop processing early when the training dataset lacks required columns.
# =============================================================================
def validate_required_columns(data: pd.DataFrame) -> None:
    """Validate that all columns required by the pipeline exist."""
    required_columns = set(FEATURE_COLUMNS + REQUIRED_EXPENSE_COLUMNS)
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")


# =============================================================================
# Remove duplicates, mark impossible values missing, and standardize categories.
# =============================================================================
def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicate rows, impossible values, and normalize categorical labels."""
    validate_required_columns(data)
    cleaned = data.copy()
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    LOGGER.info("Removed %s duplicate rows.", before - len(cleaned))

    present_expense_columns = [col for col in EXPENSE_COLUMNS if col in cleaned.columns]
    for column in NUMERICAL_FEATURES + present_expense_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    impossible_masks = {
        "Income": cleaned["Income"] < 0,
        "Age": (cleaned["Age"] < 0) | (cleaned["Age"] > 100),
        "Dependents": cleaned["Dependents"] < 0,
    }
    for column in present_expense_columns:
        impossible_masks[column] = cleaned[column] < 0

    for column, mask in impossible_masks.items():
        count = int(mask.fillna(False).sum())
        if count:
            LOGGER.warning("Setting %s impossible values in %s to missing.", count, column)
            cleaned.loc[mask, column] = pd.NA

    cleaned["Occupation"] = cleaned["Occupation"].apply(normalize_occupation)
    cleaned["City_Tier"] = cleaned["City_Tier"].apply(normalize_city_tier)

    return cleaned


# =============================================================================
# Convert common occupation spellings into the model's training categories.
# =============================================================================
def normalize_occupation(value: object) -> object:
    """Normalize user-facing occupation inputs to standard training categories."""
    if pd.isna(value):
        return pd.NA
    cleaned = str(value).strip()
    if not cleaned:
        return pd.NA
    return OCCUPATION_ALIASES.get(cleaned.lower(), cleaned)


# =============================================================================
# Convert flexible city-tier inputs into the three recognized tier labels.
# =============================================================================
def normalize_city_tier(value: object) -> object:
    """Normalize city tier inputs to standard training categories."""
    if pd.isna(value):
        return pd.NA
    cleaned = str(value).strip()
    if not cleaned:
        return pd.NA
    return CITY_TIER_ALIASES.get(cleaned.lower(), cleaned)


# =============================================================================
# Standardize and validate raw API or CLI inputs before model inference.
# =============================================================================
def normalize_prediction_input(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw prediction payloads before model inference."""
    normalized = data.copy()
    normalized["Occupation"] = normalized["Occupation"].apply(normalize_occupation)
    normalized["City_Tier"] = normalized["City_Tier"].apply(normalize_city_tier)
    validate_prediction_categories(normalized)
    return normalized


# =============================================================================
# Reject unknown occupation and city-tier categories with actionable guidance.
# =============================================================================
def validate_prediction_categories(data: pd.DataFrame) -> None:
    """Fail fast when prediction categories are unknown."""
    occupations = set(data["Occupation"].dropna().astype(str))
    city_tiers = set(data["City_Tier"].dropna().astype(str))
    unknown_occupations = sorted(occupations.difference(VALID_OCCUPATIONS))
    unknown_city_tiers = sorted(city_tiers.difference(VALID_CITY_TIERS))
    if unknown_occupations or unknown_city_tiers:
        raise ValueError(
            "Unknown prediction categories. "
            f"Unknown occupations: {unknown_occupations}. "
            f"Use one of {sorted(VALID_OCCUPATIONS)} or a supported alias. "
            f"Unknown city tiers: {unknown_city_tiers}. "
            f"Use one of {sorted(VALID_CITY_TIERS)}."
        )


# =============================================================================
# Create the total-expense target and a safely bounded spending-ratio column.
# =============================================================================
def add_target(data: pd.DataFrame) -> pd.DataFrame:
    """Compute Total_Expense and bounded Expense_Ratio without leakage."""
    engineered = data.copy()
    present_expense_columns = [col for col in EXPENSE_COLUMNS if col in engineered.columns]
    engineered[TARGET_COLUMN] = engineered[present_expense_columns].sum(
        axis=1,
        min_count=len(present_expense_columns),
    )
    income_series = pd.to_numeric(engineered["Income"], errors="coerce")
    positive_incomes = income_series[income_series > 0]
    fallback_median = float(positive_incomes.median()) if not positive_incomes.empty else 30000.0
    safe_income = income_series.fillna(fallback_median)
    safe_income = safe_income.where(safe_income > 0, fallback_median).clip(lower=1.0)
    raw_ratio = engineered[TARGET_COLUMN] / safe_income
    engineered[RATIO_COLUMN] = raw_ratio.clip(lower=0.05, upper=0.95)
    return engineered


# =============================================================================
# Split processed data into leakage-free model features and target values.
# =============================================================================
def get_feature_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return leakage-free feature matrix and target vector."""
    if TARGET_COLUMN not in data.columns:
        data = add_target(data)
    model_data = data[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna(subset=[TARGET_COLUMN])
    return model_data[FEATURE_COLUMNS], model_data[TARGET_COLUMN]


# =============================================================================
# Build the reusable numeric and categorical transformation pipeline.
# =============================================================================
def build_preprocessor() -> ColumnTransformer:
    """Build a reusable preprocessing transformer using RobustScaler for outlier resilience."""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


# =============================================================================
# Count values outside the 1.5-IQR range to monitor dataset outliers.
# =============================================================================
def detect_outliers_iqr(data: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    """Count IQR outliers in selected numeric columns."""
    outliers: dict[str, int] = {}
    for column in columns:
        series = pd.to_numeric(data[column], errors="coerce").dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers[column] = int(((series < lower) | (series > upper)).sum())
    return outliers


# =============================================================================
# Neutralize post-hoc calibration so the ML model learns effects directly.
# =============================================================================
def build_behavioral_calibration(data: pd.DataFrame) -> dict[str, Any]:
    """Return zeroed calibration offsets so predictions come directly from the ML model."""
    _ = data
    return {
        "dependent_baseline": 0.0,
        "dependent_effect_per_person": 0.0,
        "age_band_offsets": {
            "18-25": 0.0,
            "26-35": 0.0,
            "36-45": 0.0,
            "46-55": 0.0,
            "56+": 0.0,
        },
    }


# =============================================================================
# Enrich processed expenses with realistic demographic and sub-linear drivers.
# =============================================================================
def apply_realistic_spending_profile(data: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Adjust expense columns in processed data to reflect realistic demographic & sub-linear income drivers."""
    enriched = data.copy()
    rng = np.random.default_rng(seed)

    income = pd.to_numeric(enriched["Income"], errors="coerce").fillna(30000.0).clip(lower=1000.0).to_numpy()
    age = pd.to_numeric(enriched["Age"], errors="coerce").fillna(35.0).clip(18, 100).to_numpy()
    dependents = pd.to_numeric(enriched["Dependents"], errors="coerce").fillna(0.0).clip(0, 10).to_numpy()
    occupation = enriched["Occupation"].fillna("Professional").astype(str)
    city_tier = enriched["City_Tier"].fillna("Tier_2").astype(str)

    # Sub-linear base + marginal consumption (higher earners save a larger share,
    # while still scaling reasonably at high incomes).
    base_living = 4000.0 + 0.36 * income + 25.0 * np.power(income, 0.55)

    # City tier cost-of-living multiplier
    tier_mult = city_tier.map({"Tier_1": 1.18, "Tier_2": 1.00, "Tier_3": 0.84}).fillna(1.00).to_numpy()

    # Occupation lifestyle/overhead multiplier
    occ_mult = occupation.map({
        "Self_Employed": 1.05,
        "Professional": 1.00,
        "Retired": 0.92,
        "Student": 0.80,
    }).fillna(1.00).to_numpy()

    # Smooth non-linear age life-stage multiplier (peaks in mid-career 35-48)
    age_mult = 0.90 + 0.14 * np.exp(-0.5 * ((age - 40.0) / 14.0) ** 2)
    # Healthcare / retirement shift for 55+
    age_mult = np.where(age >= 55, age_mult + 0.03, age_mult)

    # Substantial, diminishing-marginal cost per dependent (groceries, education, healthcare, space)
    # Scaled mildly with income & city tier so dependents matter at every income level.
    per_dep_cost = (2800.0 + 0.025 * income) * tier_mult
    dep_total_cost = per_dep_cost * np.power(dependents, 0.92)

    # Combine drivers with realistic household variance (~5.5% std)
    noise = rng.normal(loc=1.0, scale=0.055, size=len(enriched))
    realistic_total = (base_living * tier_mult * occ_mult * age_mult + dep_total_cost) * noise

    # Keep total expense safely bounded between 12% and 92% of income
    realistic_total = np.clip(realistic_total, income * 0.12, income * 0.92)

    # Distribute realistic_total across the expense columns proportionally,
    # preserving realistic category shares (e.g. Education = 0 when Dependents == 0).
    present_cols = [c for c in EXPENSE_COLUMNS if c in enriched.columns]
    if present_cols:
        weights = pd.DataFrame(index=enriched.index, columns=present_cols, dtype=float)
        if "Rent" in present_cols:
            weights["Rent"] = 0.36 * tier_mult
        if "Groceries" in present_cols:
            weights["Groceries"] = 0.20 + 0.04 * dependents
        if "Transport" in present_cols:
            weights["Transport"] = np.where(occupation == "Retired", 0.08, 0.13)
        if "Insurance" in present_cols:
            weights["Insurance"] = np.where(age >= 45, 0.09, 0.07)
        if "Loan_Repayment" in present_cols:
            weights["Loan_Repayment"] = np.where(occupation == "Student", 0.04, 0.11)
        if "Education" in present_cols:
            weights["Education"] = np.where(dependents > 0, 0.09 + 0.03 * dependents, 0.0)

        row_sums = weights.sum(axis=1).replace(0.0, 1.0)
        for col in present_cols:
            enriched[col] = np.round(realistic_total * (weights[col] / row_sums), 2)

    return enriched


# =============================================================================
# Run cleaning and feature engineering, then save the processed dataset.
# =============================================================================
def process_and_save_data(
    input_path: Path = DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Clean raw data, compute target & ratios, and persist processed data separately."""
    LOGGER.info("Starting data processing from %s", input_path)
    raw_data = load_data(input_path)
    cleaned = clean_data(raw_data)
    enriched = apply_realistic_spending_profile(cleaned)
    processed = add_target(enriched)

    # Validate output
    assert TARGET_COLUMN in processed.columns, f"{TARGET_COLUMN} must be in processed data"
    assert RATIO_COLUMN in processed.columns, f"{RATIO_COLUMN} must be in processed data"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    LOGGER.info(
        "Successfully saved processed dataset (%d rows, %d columns) to %s",
        len(processed),
        len(processed.columns),
        output_path,
    )
    return processed


# =============================================================================
# Model expenses as a bounded share of income, then convert the ratio to money.
# =============================================================================
class ExpenseRatioRegressor(BaseEstimator, RegressorMixin):
    """Predicts expense by modeling the income spending ratio.

    This architecture resolves outlier vulnerabilities:
    1. Low Income: Bounded ratio prevents expense from exceeding income.
    2. High Income: Proportional scaling ensures realistic expenses reflecting city tier differences.
    3. Model capacity: Uses ensemble tree models to capture non-linear demographic interactions,
       avoiding underfitting without overfitting.
    """

    __module__ = "src.preprocess"

    # =========================================================================
    # Store the base estimator and the valid lower/upper spending-ratio bounds.
    # =========================================================================
    def __init__(
        self,
        estimator: Any = None,
        min_ratio: float = 0.05,
        max_ratio: float = 0.95,
        monotonic_features: dict[str, int] | None = None,
    ) -> None:
        self.estimator = estimator
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.monotonic_features = monotonic_features

    # =========================================================================
    # Learn preprocessing and a bounded expense-to-income ratio from examples.
    # =========================================================================
    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> ExpenseRatioRegressor:
        if isinstance(X, pd.DataFrame):
            X_df = X[FEATURE_COLUMNS].copy() if all(c in X.columns for c in FEATURE_COLUMNS) else X.copy()
        else:
            X_df = pd.DataFrame(X, columns=FEATURE_COLUMNS)

        y_ser = pd.Series(y) if not isinstance(y, pd.Series) else y.copy()

        self.preprocessor_ = build_preprocessor()
        X_trans = self.preprocessor_.fit_transform(X_df)

        imputer = self.preprocessor_.named_transformers_["num"].named_steps["imputer"]
        self.income_median_ = float(imputer.statistics_[0])

        income_arr = pd.to_numeric(X_df["Income"], errors="coerce").to_numpy(dtype=float)
        safe_income = np.where(np.isnan(income_arr) | (income_arr <= 0), self.income_median_, income_arr)
        safe_income = np.maximum(1.0, safe_income)

        y_arr = y_ser.to_numpy(dtype=float)
        valid_y = y_arr[~np.isnan(y_arr)]
        fallback_y = float(np.median(valid_y)) if len(valid_y) > 0 else self.income_median_ * 0.5
        y_safe = np.where(np.isnan(y_arr), fallback_y, y_arr)

        target_ratio = np.clip(
            y_safe / safe_income,
            self.min_ratio,
            self.max_ratio,
        )

        base = self.estimator if self.estimator is not None else HistGradientBoostingRegressor(
            max_iter=150, max_depth=5, min_samples_leaf=20, random_state=42
        )
        self.estimator_ = clone(base)
        if self.monotonic_features and hasattr(self.estimator_, "monotonic_cst"):
            feature_names = list(self.preprocessor_.get_feature_names_out())
            monotonic_cst = [
                int(self.monotonic_features.get(name, 0))
                for name in feature_names
            ]
            self.estimator_.set_params(monotonic_cst=monotonic_cst)
        self.estimator_.fit(X_trans, target_ratio)

        # Expose named_steps for evaluation helpers and pipeline compatibility
        self.named_steps = {
            "preprocessor": self.preprocessor_,
            "model": self.estimator_,
        }
        return self

    # =========================================================================
    # Predict a safe spending ratio and scale it back to monthly expense value.
    # =========================================================================
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X_df = X[FEATURE_COLUMNS].copy() if all(c in X.columns for c in FEATURE_COLUMNS) else X.copy()
        else:
            X_df = pd.DataFrame(X, columns=FEATURE_COLUMNS)

        X_trans = self.preprocessor_.transform(X_df)
        pred_ratio = self.estimator_.predict(X_trans)
        pred_ratio = np.clip(pred_ratio, self.min_ratio, self.max_ratio)

        income_raw = pd.to_numeric(X_df["Income"], errors="coerce").to_numpy(dtype=float)
        fallback_income = getattr(self, "income_median_", 30000.0)
        safe_income = np.where(np.isnan(income_raw) | (income_raw < 0), fallback_income, income_raw)
        return np.round(pred_ratio * safe_income, 2)


if __name__ == "__main__":
    from utils import configure_logging
    configure_logging()
    process_and_save_data()
