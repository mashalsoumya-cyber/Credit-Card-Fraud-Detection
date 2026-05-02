import os

print("Running Credit Card Fraud Detection System...")

os.system("python src/generate_data.py")
os.system("python src/train_model.py")
os.system("python src/evaluate_model.py")
os.system("python src/predict.py")

print("Project executed successfully.")
print("Check outputs folder for confusion matrix and metrics.")