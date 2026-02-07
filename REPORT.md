# Final Report (5–10 pages content in compact form)

> **Note:** Convert this markdown into PDF for submission. Add screenshots of your Streamlit demo and PR curve.

## 1. Introduction
Fraud detection is critical in financial and ecommerce systems because fraudulent transactions lead to direct losses and reputational damage.  
The goal of FraudShield is to build a proof-of-concept ML model that assigns a fraud probability to transactions and flags risky cases.

## 2. System Overview
**Input:** CSV of transactions containing numeric features (e.g., amount, velocity, risk indicators).  
**Output:** Fraud probability and binary prediction (fraud/normal) based on a configurable threshold.

### Key modules
- Data loading / synthetic data generation (`src/utils.py`)
- Training & evaluation (`src/train.py`)
- Batch prediction (`src/predict.py`)
- Demo UI (`src/app_streamlit.py`)

## 3. Dataset
### 3.1 Features
The prototype uses common transaction features:
- `amount`
- `hour`, `day_of_week`
- `is_international`, `is_new_device`
- `velocity_1h`, `velocity_24h`
- `chargeback_history`
- `account_age_days`
- `merchant_risk`

### 3.2 Labels
- `label = 1`: fraudulent transaction
- `label = 0`: normal transaction

### 3.3 Class Imbalance
Fraud is rare (about ~2% in the included sample). This makes accuracy misleading; PR-AUC and recall matter more.

## 4. Methodology
### 4.1 Preprocessing
All features are numeric; we apply **StandardScaler** to normalize scales.

### 4.2 Model
We use **Logistic Regression** with:
- `class_weight="balanced"` to reduce majority-class bias
This is a strong baseline model that is explainable and quick to train.

### 4.3 Evaluation Metrics
- Precision, Recall, F1-score (for fraud class)
- PR-AUC (Average Precision) for imbalanced classification

### 4.4 Threshold Tuning
Instead of fixed 0.5 threshold, we tune threshold for best F1 and show tradeoffs for business use:
- Lower threshold → higher recall, more false positives
- Higher threshold → higher precision, more missed fraud

## 5. Results (What to attach)
- Terminal output from `python src/train.py --plot`
- `pr_curve.png` screenshot
- Streamlit UI screenshots showing:
  - uploaded CSV
  - flagged fraud count
  - top suspicious transactions

## 6. Challenges & Limitations
- Class imbalance increases false positives/negatives tradeoff.
- Synthetic data may not capture real fraud strategies; for production, real transaction history is needed.
- Model can be improved with tree-based methods (e.g., XGBoost) and anomaly detection.

## 7. Future Enhancements
- Add Isolation Forest for unsupervised anomaly detection
- Use Gradient Boosting / XGBoost for stronger performance
- Online/streaming detection and drift monitoring
- Explainability using SHAP for per-transaction explanations

## 8. Conclusion
FraudShield demonstrates an end-to-end working AI prototype for fraud detection using a reproducible ML pipeline, proper evaluation for imbalanced data, and a user-facing demo interface.

