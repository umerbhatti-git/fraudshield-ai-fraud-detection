from __future__ import annotations
import argparse
from utils import generate_synthetic_transactions

def main():
    parser = argparse.ArgumentParser(description="Generate sample synthetic transaction CSVs.")
    parser.add_argument("--n_train", type=int, default=20000)
    parser.add_argument("--n_infer", type=int, default=2000)
    parser.add_argument("--fraud_rate", type=float, default=0.02)
    parser.add_argument("--out_train", type=str, default="data/transactions_train.csv")
    parser.add_argument("--out_infer", type=str, default="data/transactions_infer.csv")
    args = parser.parse_args()

    train_df = generate_synthetic_transactions(n=args.n_train, fraud_rate=args.fraud_rate, seed=42)
    infer_df = train_df.drop(columns=["label"]).sample(n=args.n_infer, random_state=7)

    train_df.to_csv(args.out_train, index=False)
    infer_df.to_csv(args.out_infer, index=False)

    print(f"Saved training dataset: {args.out_train}")
    print(f"Saved inference dataset: {args.out_infer}")

if __name__ == "__main__":
    main()
