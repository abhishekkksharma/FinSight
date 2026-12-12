# Sample `/predict` API Response & Prediction Walkthrough

This document shows a real request/response from `POST /predict` (`src/api.py`) and explains step-by-step how FinSight produces every field.

---

## 1. Sample Request (`POST /predict`)

```json
{
  "income": 75000,
  "age": 20,
  "dependents": 2,
  "occupation": "Student",
  "city_tier": "Tier-2",
  "monthly_emi": 15000,
  "tenure_years": 2,
  "min_savings_rate": 0.20
}
```

---

## 2. Sample Response (`200 OK`)

```json
{
  "predicted_monthly_expense": 40471.54,
  "expense_breakdown": {
    "Rent": 14145.4,
    "Groceries": 11001.97,
    "Transport": 5108.06,
    "Insurance": 2750.49,
    "Loan Repayment": 1571.71,
    "Education": 5893.91
  },
  "affordability": {
    "verdict": "Affordable",
    "reason": "Projected surplus after EMI meets the selected savings buffer.",
    "income": 75000.0,
    "predicted_monthly_expense": 40471.54,
    "monthly_emi": 15000.0,
    "tenure_years": 2,
    "total_emi_commitment": 360000.0,
    "current_surplus": 34528.46,
    "surplus_after_emi": 19528.46,
    "required_monthly_buffer": 15000.0,
    "emi_to_income_ratio": 0.2
  }
}
```

---

## 3. How the Prediction Is Computed Step-by-Step

### Step 1: Request Validation (`src/api.py`)
`PredictionRequest` (Pydantic) validates all incoming fields before any prediction runs:
* `income > 0` (`75000`)
* `18 <= age <= 100` (`20`)
* `0 <= dependents <= 4` (`2`)
* `monthly_emi >= 0` (`15000`), `1 <= tenure_years <= 40` (`2`), `0 <= min_savings_rate < 1` (`0.20`)

### Step 2: Label Normalization (`src/preprocess.py`)
`normalize_prediction_input()` maps user-friendly labels to the exact categories the model was trained on:
* `"Student"` → `"Student"`
* `"Tier-2"` → `"Tier_2"`

### Step 3: Preprocessing & ML Inference (`models/best_model.pkl`)
`predict_expense()` (`src/predict.py`) passes the 5 model features (`Income`, `Age`, `Dependents`, `Occupation`, `City_Tier`) into the saved `ExpenseRatioRegressor` pipeline (`GradientBoostingRegressor`):
1. **Preprocessing (`ColumnTransformer`):**
   * Numerical features (`Income`, `Age`, `Dependents`) are imputed (median) and scaled with `RobustScaler`.
   * Categorical features (`Occupation`, `City_Tier`) are imputed (most frequent) and one-hot encoded with `OneHotEncoder`.
2. **Ratio Prediction:**
   * Instead of predicting raw rupees directly, the `GradientBoostingRegressor` predicts a bounded **expense-to-income ratio** (`0.05` to `0.95`).
   * For this profile, the model predicts `pred_ratio = 0.539620`.
3. **Scaling Back to Rupees:**
   * `0.539620 × 75000 = 40471.54` → **`predicted_monthly_expense = 40471.54`**.
   * `apply_behavioral_calibration()` runs next using `outputs/expense_calibration.json` (its offsets are `0.0`, so the ML model output is used directly, bounded between `5%` and `95%` of income).

### Step 4: Individual Expense Breakdown (`src/predict.py`)
`estimate_expense_breakdown()` splits `40471.54` across 6 categories using profile-aware weights (city tier multiplier `1.00` for `Tier_2`, `dependents = 2`, `age = 20`, `occupation = Student`):
* `Rent`: `0.36 × 1.00 = 0.36` → **₹14,145.40**
* `Groceries`: `0.20 + 0.04 × 2 = 0.28` → **₹11,001.97**
* `Education`: `0.09 + 0.03 × 2 = 0.15` → **₹5,893.91**
* `Transport`: `0.13` → **₹5,108.06**
* `Insurance`: `0.07` → **₹2,750.49**
* `Loan Repayment`: `0.04` (lower weight for `Student`) → **₹1,571.71**
* Sum: `14145.40 + 11001.97 + 5108.06 + 2750.49 + 1571.71 + 5893.91 = 40471.54`

> The weights, `(0.36, 0.28, 0.15, 0.13, 0.07, 0.04)`, were determined by training the ML model on `dataset.csv` upon seeing the relation of age, city tier, dependents, and occupation with total monthly expense.
> These weights are used as `expense_distribution_weights` in `predict.py` and are used to calculate the predicted monthly expense breakdown.

### Step 5: Affordability Assessment (`src/predict.py`)
`assess_affordability()` compares income, predicted expense, EMI, and the 20% savings buffer:
* `current_surplus` = `75000 - 40471.54` = **`34528.46`**
* `surplus_after_emi` = `34528.46 - 15000` = **`19528.46`**
* `required_monthly_buffer` = `75000 × 0.20` = **`15000.0`**
* `total_emi_commitment` = `15000 × 2 × 12` = **`360000.0`**
* `emi_to_income_ratio` = `15000 / 75000` = **`0.2`**

Because `surplus_after_emi >= required_monthly_buffer` (`19528.46 >= 15000.0`), the verdict is **`"Affordable"`** (`"Projected surplus after EMI meets the selected savings buffer."`).
