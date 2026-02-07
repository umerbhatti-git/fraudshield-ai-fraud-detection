# FraudShield — AI Fraud Detection Engine (Prototype)

**Selected idea:** #16 *AI Fraud Detection Engine* (from *100 AI Ideas*).  
This project builds a working machine-learning prototype to flag suspicious transactions.

## What it does
- Trains a fraud classifier (Logistic Regression with imbalance handling)
- Evaluates using Precision/Recall, F1, and PR-AUC
- Supports threshold tuning (demo tradeoffs)
- Streamlit UI for live demo (CSV upload → probabilities + flagged rows)

## Folder structure
```
fraudshield_complete_project/
  data/
  models/
  src/
  requirements.txt
  README.md
  PROPOSAL.md
  REPORT.md
  AI_USAGE_DECLARATION.md
```

## Setup
```bash
pip install -r requirements.txt
```

## Step 1 — Generate sample data (optional)
Sample CSVs are already included in `data/`, but you can regenerate:
```bash
python src/make_sample_data.py
```

## Step 2 — Train the model
Using synthetic training dataset:
```bash
python src/train.py --data data/transactions_train.csv --plot
```
Artifacts:
- `models/model.joblib` (full pipeline)
- `pr_curve.png` (precision-recall curve)

## Step 3 — Predict on new data (CLI)
```bash
python src/predict.py --input data/transactions_infer.csv --threshold 0.50 --out predictions.csv
```

## Step 4 — Run Streamlit demo
```bash
streamlit run src/app_streamlit.py
```
Upload `data/transactions_infer.csv` to see results.

## Notes for viva
- Fraud is rare → we used `class_weight="balanced"` to reduce bias toward majority class.
- PR-AUC is more informative than accuracy for highly imbalanced data.
- Threshold tuning shows business tradeoff between false positives and missed fraud.

## If you have a real dataset
Replace `data/transactions_train.csv` with your real CSV that includes:
- All numeric features
- `label` column (0=normal, 1=fraud)
Then run:
```bash
python src/train.py --data data/your_real_file.csv --plot
```
