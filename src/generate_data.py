import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_transactions(n=10000):
    data = []

    for i in range(n):
        amount = np.random.exponential(scale=2500)
        hour = np.random.randint(0, 24)
        day = np.random.randint(0, 7)
        location_risk = np.random.choice([0, 1], p=[0.85, 0.15])
        online = np.random.choice([0, 1], p=[0.45, 0.55])
        international = np.random.choice([0, 1], p=[0.90, 0.10])
        previous_failed = np.random.poisson(0.4)

        fraud_score = 0

        if amount > 10000:
            fraud_score += 1
        if hour < 5:
            fraud_score += 1
        if location_risk == 1:
            fraud_score += 1
        if international == 1:
            fraud_score += 1
        if previous_failed > 2:
            fraud_score += 1
        if online == 1 and amount > 7000:
            fraud_score += 1

        is_fraud = 1 if fraud_score >= 3 else 0

        if np.random.rand() < 0.02:
            is_fraud = 1

        data.append([
            i + 1,
            round(amount, 2),
            hour,
            day,
            location_risk,
            online,
            international,
            previous_failed,
            is_fraud
        ])

    df = pd.DataFrame(data, columns=[
        "transaction_id",
        "amount",
        "hour",
        "day",
        "location_risk",
        "online_transaction",
        "international_transaction",
        "previous_failed_transactions",
        "is_fraud"
    ])

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    print("Synthetic transaction data created successfully.")
    print(df.head())

if __name__ == "__main__":
    generate_transactions()