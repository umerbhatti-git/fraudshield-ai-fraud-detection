from __future__ import annotations
import numpy as np
import pandas as pd

def generate_synthetic_transactions(n: int = 20000, fraud_rate: float = 0.02, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic transaction dataset with a rare fraud class.

    Columns mimic common transaction signals used in fraud detection.
    label: 0 = normal, 1 = fraud
    """
    rng = np.random.default_rng(seed)

    # Base features
    amount = rng.lognormal(mean=3.2, sigma=0.8, size=n)             # positively skewed
    hour = rng.integers(0, 24, size=n)
    day_of_week = rng.integers(0, 7, size=n)
    is_international = rng.integers(0, 2, size=n)
    is_new_device = rng.integers(0, 2, size=n)
    velocity_1h = rng.poisson(lam=1.2, size=n)                      # tx in last hour
    velocity_24h = rng.poisson(lam=3.5, size=n)                     # tx in last 24h
    chargeback_history = rng.poisson(lam=0.15, size=n)
    account_age_days = rng.integers(1, 2000, size=n)
    merchant_risk = rng.uniform(0, 1, size=n)

    # Hidden fraud propensity model (logit)
    logit = (
        0.9 * np.log1p(amount) +
        0.7 * (hour >= 22).astype(int) +
        0.6 * is_international +
        0.6 * is_new_device +
        0.25 * velocity_1h +
        0.15 * velocity_24h +
        0.45 * merchant_risk +
        0.35 * chargeback_history -
        0.0008 * account_age_days
    )

    # Calibrate to target fraud_rate by shifting logits to match percentile
    shift = np.percentile(logit, 100 * (1 - fraud_rate))
    probs = 1 / (1 + np.exp(-(logit - shift)))
    label = rng.binomial(1, probs)

    df = pd.DataFrame({
        "amount": amount,
        "hour": hour,
        "day_of_week": day_of_week,
        "is_international": is_international,
        "is_new_device": is_new_device,
        "velocity_1h": velocity_1h,
        "velocity_24h": velocity_24h,
        "chargeback_history": chargeback_history,
        "account_age_days": account_age_days,
        "merchant_risk": merchant_risk,
        "label": label
    })
    return df

def load_dataset(path: str | None) -> pd.DataFrame:
    """Load dataset from CSV. If path is None, generate synthetic dataset."""
    if path:
        df = pd.read_csv(path)
        if "label" not in df.columns:
            raise ValueError("CSV must contain a 'label' column (0=normal, 1=fraud).")
        return df
    return generate_synthetic_transactions()
