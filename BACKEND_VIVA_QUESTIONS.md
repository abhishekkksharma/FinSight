# Expense Prediction Backend — Viva Questions, Answers, and Notes

This guide is based on the Python backend in `src/` and the saved evaluation artifacts in `outputs/`. It is intended for explaining the project during a viva, not as a replacement for reading the source code.

## 1. Project overview

### Q1. What does this backend do?

**Answer:** It predicts a user's expected **monthly total expense** from income, age, number of dependents, occupation, and city tier. It can also decide whether an additional monthly EMI is affordable while preserving a chosen savings buffer.

### Q2. Is this a classification or regression problem? Why?

**Answer:** It is a supervised **regression** problem because the main output, `Total_Expense`, is a continuous monetary amount. The later labels `Affordable`, `Tight`, and `Not Affordable` are rule-based affordability decisions, not predictions from a classifier.

### Q3. What are the input features and the target?

**Answer:** The features are `Income`, `Age`, `Dependents`, `Occupation`, and `City_Tier`. The target is `Total_Expense`.

### Q4. How is `Total_Expense` created?

**Answer:** It is calculated as:

```text
Total_Expense = Rent + Loan_Repayment + Insurance + Groceries + Transport
```

### Q5. Why are those five component expenses excluded from the model inputs?

**Answer:** Using them would cause **target leakage**: the model could reconstruct the target directly from values that make up the target. In a real prediction request, those future monthly expenses may also be unknown. The project therefore trains only on information available before predicting expenses.

> Viva note: Say “leakage makes offline accuracy misleading because the model has access to answer-related information it would not have in production.”

## 2. Data preparation

### Q6. What validation happens before data is processed?

**Answer:** `validate_required_columns()` confirms that all required feature and expense columns exist. The loader also raises a clear `FileNotFoundError` if `data/dataset.csv` is absent.

### Q7. How does the backend clean invalid data?

**Answer:** It removes duplicate rows, converts numeric columns with `pd.to_numeric(..., errors="coerce")`, and marks impossible values as missing. Examples include negative income, negative dependents, age outside 0–100 in training data, and negative expense components.

### Q8. How are missing values handled?

**Answer:** The preprocessing pipeline uses median imputation for numerical columns and most-frequent-value imputation for categorical columns. This allows the training pipeline and model to continue without dropping every partially incomplete row.

### Q9. Why is `RobustScaler` used instead of `StandardScaler`?

**Answer:** `RobustScaler` uses the median and interquartile range, making it less sensitive to extreme income values. That is useful here because income can contain substantial outliers.

### Q10. How are categorical values prepared for the model?

**Answer:** `Occupation` and `City_Tier` are first normalized to standard labels, then transformed with `OneHotEncoder`. The encoder uses `handle_unknown="ignore"` so an unseen category does not crash the transformation stage; however, public prediction inputs are separately validated against the supported categories for clearer feedback.

### Q11. What input aliases are supported?

**Answer:** Common occupation labels such as `Engineer` or `Software Engineer` are normalized to `Professional`. City tier forms such as `Tier-1`, `Tier 1`, `Tier_1`, and `1` are normalized to `Tier_1` (and similarly for tiers 2 and 3).

### Q12. How does the project detect outliers?

**Answer:** `detect_outliers_iqr()` counts values outside the range `Q1 - 1.5 × IQR` to `Q3 + 1.5 × IQR`. It is used to monitor outliers; it does not automatically delete them.

> Viva note: Do not say IQR “removes” outliers in this project. The code records their counts and designs the model to be robust to them.

## 3. Model design

### Q13. Which models are compared during training?

**Answer:** The project compares Histogram Gradient Boosting, Gradient Boosting, Random Forest, Ridge regression, additive Linear Regression, and an additive Decision Tree. It can additionally compare XGBoost, LightGBM, and CatBoost if those libraries are installed.

### Q14. What is special about `ExpenseRatioRegressor`?

**Answer:** Instead of predicting an expense amount directly, it predicts the ratio:

```text
Expense_Ratio = Total_Expense / Income
```

The ratio is constrained from 0.05 to 0.95, then multiplied by income to obtain the final currency prediction.

### Q15. Why model the expense ratio?

**Answer:** It makes the target scale naturally with income and prevents impossible predictions such as expenses exceeding income. It is especially helpful for very low or very high incomes, where a purely additive model can behave unrealistically.

### Q16. What happens if income is missing or invalid internally?

**Answer:** During training and batch prediction, the custom regressor uses the learned median income as a fallback. At the API and CLI boundary, income must be positive; invalid values are rejected instead of silently accepted.

### Q17. What model was selected in the saved run?

**Answer:** The saved artifact reports **Histogram Gradient Boosting Regressor** as the best model. It is wrapped inside `ExpenseRatioRegressor`.

### Q18. How is the best model selected?

**Answer:** Models are ranked using test R², test RMSE, and generalization gap. Models with a generalization gap at most 0.03 are preferred. If several are within 3% of the best RMSE, the selection gives priority to robust non-linear ensemble models.

### Q19. How are hyperparameters tuned?

**Answer:** `GridSearchCV` performs 5-fold cross-validation on the selected ratio model, scoring candidates with negative RMSE. The tuning grid varies parameters such as tree depth, minimum leaf samples, estimator count, learning rate, or Ridge regularization depending on the model.

> Viva note: Cross-validation is done on the training portion. The held-out test set is used afterwards for final evaluation, which helps avoid tuning directly to test data.

## 4. Evaluation and current results

### Q20. What train-test split is used?

**Answer:** The processed dataset is split 80:20 with `random_state=42`, making the experiment reproducible.

### Q21. Which evaluation metrics are calculated?

**Answer:** The backend calculates MAE, MSE, RMSE, R², MAPE, an accuracy percentage derived from MAPE, and the percentage of predictions within 10% and 15% relative error.

### Q22. Explain MAE, RMSE, R², and MAPE.

**Answer:**

- **MAE:** average absolute currency error; easy to interpret.
- **RMSE:** square root of average squared error; penalizes large mistakes more heavily.
- **R²:** fraction of variance in actual expenses explained by the model; closer to 1 is better.
- **MAPE:** average relative error; it expresses error as a fraction of the true value.

### Q23. What are the current saved test results?

**Answer:** The saved `outputs/metrics.json` reports a test R² of **0.9653**, test RMSE of **3965.3384**, MAE of **2496.5838**, MAPE of **0.1224** (about 12.24%), and derived accuracy of **87.7551%**.

### Q24. Does the project show overfitting?

**Answer:** The saved train R² is 0.9618 and test R² is 0.9653; the reported generalization gap is 0.0036. The project therefore marks this run as `Well-Fitted (No Overfitting or Underfitting)`. This indicates similar train and test performance, though it should still be verified on future real-world data.

### Q25. What visual diagnostics are generated?

**Answer:** The backend saves EDA distributions, count plots, a correlation heatmap, boxplots, a prediction-vs-actual plot, a residual plot, feature importance, and a learning curve.

### Q26. What should a good residual plot look like?

**Answer:** Residuals should be randomly scattered around zero with a roughly consistent spread. Curves, a funnel shape, or clusters can signal bias, missing features, non-linearity not captured by the model, or unequal error variance.

## 5. Prediction and calibration

### Q27. What happens when a user requests a prediction?

**Answer:** The code validates basic numeric limits, loads `models/best_model.pkl` with Joblib, builds a one-row DataFrame in the exact feature order, normalizes categories, predicts the expense, applies bounded behavioural calibration, and rounds the final result to two decimals.

### Q28. What is behavioural calibration?

**Answer:** The training process derives small, data-based adjustments from dependents and age bands. At prediction time, these adjustments are added to the model output, then the final value is bounded between 5% and 95% of income.

### Q29. Why is calibration kept separate from the base model?

**Answer:** It makes weak but user-visible effects, such as age-band and dependent effects, explicit and inspectable. The base model still learns the main relationship, while the JSON calibration artifact allows small adjustments without retraining the whole estimator.

### Q30. Which files are persisted after training?

**Answer:** Key artifacts are `models/best_model.pkl`, `outputs/metrics.json`, `outputs/model_comparison.csv`, `outputs/expense_calibration.json`, processed data, EDA charts, diagnostic plots, feature importance, and a learning curve.

## 6. Affordability logic

### Q31. How is EMI affordability calculated?

**Answer:** The system calculates:

```text
current_surplus       = income - predicted_expense
surplus_after_emi     = current_surplus - monthly_emi
required_buffer       = income × min_savings_rate
total_emi_commitment  = monthly_emi × tenure_years × 12
```

### Q32. What do the affordability verdicts mean?

**Answer:**

- **Affordable:** surplus after EMI is at least the required savings buffer.
- **Tight:** EMI is payable, but the remaining surplus is below the buffer.
- **Not Affordable:** predicted expenses plus EMI exceed monthly income.

### Q33. What is the default savings buffer?

**Answer:** The default `min_savings_rate` is 0.20, so the user should retain 20% of monthly income after predicted expenses and EMI. It can be changed through the API or CLI, but must be from 0 inclusive to 1 exclusive.

### Q34. Is this a loan approval system?

**Answer:** No. It is an affordability-assessment aid based on predicted monthly expenses and a configurable buffer. It does not include credit score, interest rate, existing liabilities beyond available expense data, employment stability, or bank-specific underwriting rules.

## 7. API and engineering

### Q35. Which API framework is used and what are the endpoints?

**Answer:** The backend uses **FastAPI**. `GET /health` returns `{"status": "ok"}`. `POST /predict` accepts user profile and EMI information and returns the predicted monthly expense plus the affordability result.

### Q36. How does the API validate requests?

**Answer:** Pydantic's `PredictionRequest` enforces positive income; age 18–100; dependents 0–10; non-empty occupation and city tier; non-negative EMI; tenure 1–40 years; and savings rate from 0 inclusive to 1 exclusive.

### Q37. How are errors returned by the API?

**Answer:** Prediction-level `FileNotFoundError` and `ValueError` exceptions are converted to HTTP 400 responses with an explanatory `detail`. Invalid request schema values are handled by FastAPI/Pydantic validation before the endpoint logic runs.

### Q38. Why is CORS middleware configured?

**Answer:** CORS allows a browser frontend served from a different origin to call this API. The current configuration allows all origins, methods, and headers, which is convenient for development but should be restricted to trusted frontend origins in production.

### Q39. How can the API be run?

**Answer:** Train the model first with `python src/train.py`, then start the service with:

```bash
uvicorn src.api:app --reload
```

### Q40. What testing is included?

**Answer:** `tests/test_pipeline.py` uses `unittest` to test cleaning and aliases, processed data, invalid values, outlier-oriented predictions, model loading, metrics, affordability verdicts, and direct FastAPI handler behavior.

## 8. Limitations and future improvements

### Q41. What are the most important limitations?

**Answer:** Predictions depend on the representativeness and quality of the training data. Only five profile features are used, so individual spending habits, household size beyond dependents, debt details, rent location, inflation, credit history, and changing financial conditions are not represented. The affordability verdict should not be treated as financial advice or loan approval.

### Q42. What would you improve next?

**Answer:** Add valid-at-inference financial behaviour features, monitor data and concept drift, use experiment tracking such as MLflow, restrict CORS in production, add API integration tests with `TestClient`, include model versioning, and periodically retrain after checking fairness and data quality.

### Q43. How would you make this production-ready?

**Answer:** Add authentication, rate limiting, structured request logging without sensitive data, restricted CORS origins, containerization, CI tests, model/version registry, monitoring for latency and drift, retraining governance, and explicit user disclosures about limitations.

## Quick viva closing summary

> “This project is a leakage-aware expense-regression backend. It cleans and standardizes financial-profile inputs, compares several regressors, and selects a tuned ratio-based ensemble model. Predicting a bounded expense-to-income ratio makes outputs more realistic for extreme incomes. FastAPI exposes the model through validated endpoints, while a separate rule layer converts predicted expenses and EMI details into an understandable affordability assessment.”

