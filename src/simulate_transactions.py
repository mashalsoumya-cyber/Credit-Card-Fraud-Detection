from predict import predict_transaction
import random
import time

def simulate_live_transactions():
    print("Starting live transaction simulation...\n")

    for i in range(10):
        amount = random.randint(100, 25000)
        hour = random.randint(0, 23)
        day = random.randint(0, 6)
        location_risk = random.choice([0, 1])
        online_transaction = random.choice([0, 1])
        international_transaction = random.choice([0, 1])
        previous_failed_transactions = random.randint(0, 5)

        result, probability = predict_transaction(
            amount,
            hour,
            day,
            location_risk,
            online_transaction,
            international_transaction,
            previous_failed_transactions
        )

        print(f"Transaction {i+1}")
        print(f"Amount: ₹{amount}")
        print(f"Hour: {hour}")
        print(f"Prediction: {result}")
        print(f"Fraud Probability: {round(probability * 100, 2)}%")
        print("-" * 40)

        time.sleep(1)

if __name__ == "__main__":
    simulate_live_transactions()