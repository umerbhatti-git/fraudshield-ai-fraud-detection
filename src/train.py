from __future__ import annotations
import argparse
import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    average_precision_score
)
import matplotlib.pyplot as plt

from utils import load_dataset

def main():
    parser = argparse.ArgumentParser(description="Train FraudShield fraud detection model.")
    parser.add_argument("--data", type=str, default=None, help="Path to CSV with 'label' column. If omitted, uses synthetic data.")
    parser.add_argument("--out_model", type=str, default="models/model.joblib")
    parser.add_argument("--plot", action="store_true", help="Save PR curve plot to pr_curve.png")
    args = parser.parse_args()

    df = load_dataset(args.data)
    y = df["label"].astype(int)
    X = df.drop(columns=["label"])

    numeric_cols = X.columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_cols)],
        remainder="drop",
    )

    # Handles class imbalance (fraud is rare)
    model = LogisticRegression(max_iter=2000, class_weight="balanced")

    clf = Pipeline(steps=[("pre", preprocessor), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]

    # Default threshold demo
    threshold = 0.5
    preds = (proba >= threshold).astype(int)

    print("\n=== Classification Report (threshold=0.5) ===")
    print(classification_report(y_test, preds, digits=4))

    ap = average_precision_score(y_test, proba)
    print(f"PR-AUC (Average Precision): {ap:.4f}")

    # Find best F1 threshold (useful for viva discussion)
    precision, recall, thresholds = precision_recall_curve(y_test, proba)
    best_f1, best_t = -1.0, 0.5
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if p + r == 0:
            continue
        f1 = 2 * p * r / (p + r)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)

    print(f"Best F1 threshold ≈ {best_t:.3f} (F1={best_f1:.4f})")

    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    joblib.dump(clf, args.out_model)
    print(f"\nSaved model pipeline: {args.out_model}")

    if args.plot:
        plt.figure()
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.tight_layout()
        plt.savefig("pr_curve.png")
        print("Saved pr_curve.png")

if __name__ == "__main__":
    main()
