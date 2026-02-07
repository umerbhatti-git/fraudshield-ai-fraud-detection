# Term Project Proposal (Phase 1)

## Selected Idea
**Idea #16: AI Fraud Detection Engine** — Detect anomalies and fraud patterns in financial or ecommerce transactions.

## Problem Statement
Fraudulent transactions can cause significant financial loss and reduce customer trust. Manual review is slow and expensive.  
This project builds a prototype that predicts the probability of fraud for each transaction and flags high-risk cases for review.

## Scope (Narrowed)
- Binary classification: fraud (1) vs normal (0)
- Input: transaction-level numeric features (amount, velocity, risk indicators, etc.)
- Output: fraud probability + decision based on threshold
- Evaluation: Precision, Recall, F1, PR-AUC
- Demo: Streamlit interface to upload CSV and visualize flagged transactions

## Proposed Tech Stack
- Python 3
- Pandas, NumPy
- Scikit-learn (Logistic Regression, preprocessing, metrics)
- Streamlit (prototype UI)
- joblib (model persistence)

## Data Source
- Primary: any labeled transaction dataset with `label` column (0/1)
- Fallback for prototype demonstration: synthetic dataset generator included in project
