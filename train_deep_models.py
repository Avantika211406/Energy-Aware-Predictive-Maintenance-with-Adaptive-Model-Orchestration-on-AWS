import os
import time
import copy
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from scipy.signal import stft
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from torch.utils.data import TensorDataset, DataLoader


torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = "data/sensor_signals.npz"
MODEL_DIR = "models"
RESULT_DIR = "results"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

data = np.load(DATA_PATH)

signals = data["signals"]
labels = data["labels"]

encoder = LabelEncoder()
labels = encoder.fit_transform(labels)

X_train, X_test, y_train, y_test = train_test_split(
    signals,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

mean = X_train.mean(axis=(0, 2), keepdims=True)
std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

joblib.dump(
    {"mean": mean, "std": std},
    os.path.join(MODEL_DIR, "deep_model_scaler.pkl")
)

joblib.dump(
    encoder,
    os.path.join(MODEL_DIR, "deep_model_label_encoder.pkl")
)


def create_spectrograms(signals):

    spectrograms = []

    for signal in signals:

        channels = []

        for channel in signal:

            _, _, z = stft(
                channel,
                fs=4096,
                nperseg=128,
                noverlap=64
            )

            magnitude = np.abs(z)
            magnitude = np.log1p(magnitude)

            channels.append(magnitude)

        spectrograms.append(np.stack(channels))

    return np.array(spectrograms, dtype=np.float32)


X_train_spec = create_spectrograms(X_train)
X_test_spec = create_spectrograms(X_test)


class CNN1D(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 4)
        )

    def forward(self, x):

        x = self.features(x)
        return self.classifier(x)


class LSTMModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=3,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 4)
        )

    def forward(self, x):

        x = x.transpose(1, 2)
        x = x[:, ::4, :]

        output, _ = self.lstm(x)

        return self.classifier(output[:, -1, :])


class SpectrogramCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 4)
        )

    def forward(self, x):

        x = self.features(x)
        return self.classifier(x)


def train_model(name, model, train_data, test_data):

    Xtr, ytr = train_data
    Xte, yte = test_data

    train_dataset = TensorDataset(
        torch.tensor(Xtr, dtype=torch.float32),
        torch.tensor(ytr, dtype=torch.long)
    )

    test_dataset = TensorDataset(
        torch.tensor(Xte, dtype=torch.float32),
        torch.tensor(yte, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = 0
    best_weights = copy.deepcopy(model.state_dict())

    history = []

    start_training = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        model.eval()

        predictions = []
        actual = []

        with torch.no_grad():

            for inputs, targets in test_loader:

                inputs = inputs.to(DEVICE)

                outputs = model(inputs)

                predicted = torch.argmax(outputs, dim=1)

                predictions.extend(predicted.cpu().numpy())
                actual.extend(targets.numpy())

        accuracy = accuracy_score(actual, predictions)

        history.append({
            "epoch": epoch + 1,
            "loss": total_loss / len(train_loader),
            "accuracy": accuracy
        })

        print(
            f"{name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {total_loss / len(train_loader):.4f} "
            f"| Accuracy: {accuracy:.4f}"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_weights = copy.deepcopy(model.state_dict())

    training_time = time.perf_counter() - start_training

    model.load_state_dict(best_weights)
    model.eval()

    predictions = []
    actual = []

    inference_times = []

    with torch.no_grad():

        for inputs, targets in test_loader:

            inputs = inputs.to(DEVICE)

            start = time.perf_counter()

            outputs = model(inputs)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            inference_times.append(
                elapsed / len(inputs) * 1000
            )

            predicted = torch.argmax(outputs, dim=1)

            predictions.extend(predicted.cpu().numpy())
            actual.extend(targets.numpy())

    accuracy = accuracy_score(actual, predictions)

    precision = precision_score(
        actual,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        actual,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n", name, "Classification Report")

    print(
        classification_report(
            actual,
            predictions,
            target_names=encoder.classes_,
            zero_division=0
        )
    )

    cm = confusion_matrix(actual, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=encoder.classes_
    )

    display.plot(cmap="Blues", xticks_rotation=45)

    plt.title(name + " Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            filename + "_confusion_matrix.png"
        )
    )

    plt.close()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": name,
            "classes": encoder.classes_.tolist()
        },
        os.path.join(MODEL_DIR, filename + ".pth")
    )

    pd.DataFrame(history).to_csv(
        os.path.join(
            REPORT_DIR,
            filename + "_training_history.csv"
        ),
        index=False
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time (seconds)": training_time,
        "Inference Time (ms/sample)": np.mean(inference_times)
    }


models = [
    (
        "1D CNN",
        CNN1D(),
        (X_train, y_train),
        (X_test, y_test)
    ),
    (
        "LSTM",
        LSTMModel(),
        (X_train, y_train),
        (X_test, y_test)
    ),
    (
        "Spectrogram CNN",
        SpectrogramCNN(),
        (X_train_spec, y_train),
        (X_test_spec, y_test)
    )
]

results = []

print("Running on:", DEVICE)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Spectrogram shape:", X_train_spec.shape)

for name, model, train_data, test_data in models:

    print("\n================================")
    print("Training", name)
    print("================================")

    result = train_model(
        name,
        model,
        train_data,
        test_data
    )

    results.append(result)


results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        REPORT_DIR,
        "deep_learning_comparison.csv"
    ),
    index=False
)

print("\nDEEP LEARNING MODEL COMPARISON")

print(results_df.to_string(index=False))

print("\nAll deep learning models trained successfully!")

print("Models saved in:", MODEL_DIR)
print("Results saved in:", RESULT_DIR)
print("Reports saved in:", REPORT_DIR)