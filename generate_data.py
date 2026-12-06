"""Creates a synthetic transactions dataset (swap in the Kaggle credit-card fraud data if you prefer)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 20000
df = pd.DataFrame({
    "amount": rng.lognormal(3.5, 1.0, n).round(2),
    "hour": rng.integers(0, 24, n),
    "merchant_category": rng.choice(["grocery", "travel", "electronics", "dining", "online", "fuel"], n),
    "distance_from_home_km": rng.exponential(15, n).round(1),
    "txn_last_24h": rng.poisson(2, n),
    "card_present": rng.integers(0, 2, n),
})
risk = (0.002 * df.amount.clip(upper=2000) + 0.04 * (df.hour < 5) * 5 + 0.01 * df.distance_from_home_km
        + 0.3 * (df.txn_last_24h > 6) + 0.5 * (df.card_present == 0) + 0.4 * (df.merchant_category == "electronics") - 4.5)
df["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
df.to_csv("data/transactions.csv", index=False)
print(df.is_fraud.value_counts())
