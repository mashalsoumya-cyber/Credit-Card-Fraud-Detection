import joblib
import pandas as pd

def predict_transaction(amount, hour, day, location_risk, online_transaction,
                        international_transaction, previous_failed_transactions):

    model = joblib.load("models/fraud_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    data = pd.DataFrame([{
        "amount": amount,
        "hour": hour,
        "day": day,
        "location_risk": location_risk,
        "online_transaction": online_transaction,
        "international_transaction": international_transaction,
        "previous_failed_transactions": previous_failed_transactions
    }])

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][1]

    if prediction == 1:
        result = "FRAUD ALERT"
    else:
        result = "SAFE TRANSACTION"

    return result, probability

if __name__ == "__main__":
    result, probability = predict_transaction(
        amount=15000,
        hour=2,
        day=6,
        location_risk=1,
        online_transaction=1,
        international_transaction=1,
        previous_failed_transactions=4
    )

    print("Prediction:", result)
    print("Fraud Probability:", round(probability * 100, 2), "%")