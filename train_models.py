import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "data/extracted_features.csv"
MODEL_DIR = "models"
RESULT_DIR = "results"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["fault_type"])
y = df["fault_type"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        random_state=42
    )
}

results = []

for name, model in models.items():

    print("\nTraining:", name)

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    predictions = model.predict(X_test)
    inference_time = (time.perf_counter() - start_time) / len(X_test) * 1000

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted")
    recall = recall_score(y_test, predictions, average="weighted")
    f1 = f1_score(y_test, predictions, average="weighted")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time (seconds)": training_time,
        "Inference Time (ms/sample)": inference_time
    })

    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join(MODEL_DIR, filename))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=label_encoder.classes_
        )
    )

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    display.plot(cmap="Blues", xticks_rotation=45)
    plt.title(name + " Confusion Matrix")
    plt.tight_layout()

    plot_name = name.lower().replace(" ", "_") + "_confusion_matrix.png"
    plt.savefig(os.path.join(RESULT_DIR, plot_name))
    plt.close()

joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

results_df = pd.DataFrame(results)
results_df.to_csv(
    os.path.join(REPORT_DIR, "model_comparison.csv"),
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nTraining completed successfully!")
print("Trained models saved in:", MODEL_DIR)
print("Comparison report saved in:", REPORT_DIR)
print("Confusion matrices saved in:", RESULT_DIR)