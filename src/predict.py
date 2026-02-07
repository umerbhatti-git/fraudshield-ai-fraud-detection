from __future__ import annotations
import argparse
import joblib
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Run FraudShield predictions on a CSV.")
    parser.add_argument("--model", type=str, default="models/model.joblib")
    parser.add_argument("--input", type=str, required=True, help="CSV with feature columns (no label needed).")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=str, default="predictions.csv")
    args = parser.parse_args()

    clf = joblib.load(args.model)
    df = pd.read_csv(args.input)

    proba = clf.predict_proba(df)[:, 1]
    pred = (proba >= args.threshold).astype(int)

    out = df.copy()
    out["fraud_probability"] = proba
    out["fraud_pred"] = pred

    out.to_csv(args.out, index=False)

    out_sorted = out.sort_values("fraud_probability", ascending=False)
    print("\nTop 10 suspicious transactions:")
    print(out_sorted.head(10).to_string(index=False))
    print(f"\nSaved full predictions to: {args.out}")

if __name__ == "__main__":
    main()
