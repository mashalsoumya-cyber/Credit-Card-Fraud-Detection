import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from preprocess import load_and_preprocess

def evaluate_model():
    X_train, X_test, y_train, y_test, raw_X_test = load_and_preprocess()

    model = joblib.load("models/fraud_model.pkl")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/metrics.txt", "w") as f:
        f.write(f"Accuracy: {accuracy}\n\n")
        f.write(report)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    print("Model Evaluation Completed")
    print("Accuracy:", accuracy)
    print(report)

if __name__ == "__main__":
    evaluate_model()