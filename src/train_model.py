import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from preprocess import load_and_preprocess

def train_model():
    X_train, X_test, y_train, y_test, raw_X_test = load_and_preprocess()

    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train_balanced, y_train_balanced)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/fraud_model.pkl")

    print("Model trained and saved successfully.")

if __name__ == "__main__":
    train_model()