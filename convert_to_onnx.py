
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

from scipy.signal import stft
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxmltools import convert_xgboost as convert_xgboost_model
from onnxmltools.convert.common.data_types import FloatTensorType as XGBFloatTensorType


MODEL_DIR = "models"
DATA_DIR = "data"
ONNX_DIR = os.path.join(MODEL_DIR, "onnx")

OPSET = 17

DEVICE = torch.device("cpu")

os.makedirs(ONNX_DIR, exist_ok=True)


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


def check_onnx_file(path):

    model = onnx.load(path)

    onnx.checker.check_model(model)

    print("ONNX structure verified:", path)


def convert_random_forest():

    print("\nConverting Random Forest...")

    model = joblib.load(
        os.path.join(MODEL_DIR, "random_forest.pkl")
    )

    initial_types = [
        ("input", FloatTensorType([None, 21]))
    ]

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_types,
        options={id(model): {"zipmap": False}},
        target_opset=OPSET
    )

    path = os.path.join(
        ONNX_DIR,
        "random_forest.onnx"
    )

    with open(path, "wb") as file:

        file.write(
            onnx_model.SerializeToString()
        )

    check_onnx_file(path)

    print("Random Forest conversion completed.")



def convert_xgboost():

    print("\nConverting XGBoost...")

    model = joblib.load(
        os.path.join(MODEL_DIR, "xgboost.pkl")
    )

    booster = model.get_booster()

    booster.feature_names = [
        f"f{i}" for i in range(21)
    ]

    initial_types = [
        ("input", XGBFloatTensorType([None, 21]))
    ]

    onnx_model = convert_xgboost_model(
        model,
        initial_types=initial_types
    )

    path = os.path.join(
        ONNX_DIR,
        "xgboost.onnx"
    )

    with open(path, "wb") as file:

        file.write(
            onnx_model.SerializeToString()
        )

    check_onnx_file(path)

    print("XGBoost conversion completed.")



def load_checkpoint(model, filename):

    checkpoint = torch.load(
        os.path.join(MODEL_DIR, filename),
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def export_pytorch_model(
    model,
    input_shape,
    filename,
    model_name
):

    print("\nExporting", model_name, "...")

    model.eval()

    dummy_input = torch.randn(
        *input_shape,
        dtype=torch.float32
    )

    output_path = os.path.join(
        ONNX_DIR,
        filename
    )

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=OPSET,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {
                0: "batch_size"
            },
            "output": {
                0: "batch_size"
            }
        },
        dynamo=False
    )

    check_onnx_file(output_path)

    print(model_name, "conversion completed.")


def convert_cnn1d():

    model = CNN1D()

    model = load_checkpoint(
        model,
        "1d_cnn.pth"
    )

    export_pytorch_model(
        model,
        (1, 3, 2048),
        "1d_cnn.onnx",
        "1D CNN"
    )


def convert_lstm():

    model = LSTMModel()

    model = load_checkpoint(
        model,
        "lstm.pth"
    )

    export_pytorch_model(
        model,
        (1, 3, 2048),
        "lstm.onnx",
        "LSTM"
    )


def convert_spectrogram_cnn():

    model = SpectrogramCNN()

    model = load_checkpoint(
        model,
        "spectrogram_cnn.pth"
    )

    export_pytorch_model(
        model,
        (1, 3, 65, 33),
        "spectrogram_cnn.onnx",
        "Spectrogram CNN"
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

        spectrograms.append(
            np.stack(channels)
        )

    return np.asarray(
        spectrograms,
        dtype=np.float32
    )


def get_onnx_session(filename):

    path = os.path.join(
        ONNX_DIR,
        filename
    )

    return ort.InferenceSession(
        path,
        providers=["CPUExecutionProvider"]
    )


def get_onnx_output(session, inputs):

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {
            input_name: inputs.astype(np.float32)
        }
    )

    return outputs


def get_classical_predictions(outputs):

    labels = np.asarray(outputs[0]).reshape(-1)

    return labels.astype(np.int64)


def verify_classical_models():

    print("\n===================================")
    print("VERIFYING CLASSICAL MODELS")
    print("===================================")

    df = pd.read_csv(
        os.path.join(
            DATA_DIR,
            "extracted_features.csv"
        )
    )

    X = df.drop(
        columns=["fault_type"]
    ).values.astype(np.float32)

    X = X[:32]

    models = [
        ("Random Forest", "random_forest", "random_forest.pkl"),
        ("XGBoost", "xgboost", "xgboost.pkl")
    ]

    for display_name, onnx_name, pkl_name in models:

        print("\nChecking:", display_name)

        original_model = joblib.load(
            os.path.join(
                MODEL_DIR,
                pkl_name
            )
        )

        session = get_onnx_session(
            onnx_name + ".onnx"
        )

        original_predictions = original_model.predict(X)

        outputs = get_onnx_output(
            session,
            X
        )

        onnx_predictions = get_classical_predictions(
            outputs
        )

        agreement = np.mean(
            original_predictions == onnx_predictions
        )

        print(
            "Prediction agreement:",
            round(agreement * 100, 2),
            "%"
        )

        if agreement == 1.0:

            print("Verification successful.")

        else:

            print("Warning: Predictions do not completely match.")


def verify_deep_models():

    print("\n===================================")
    print("VERIFYING DEEP LEARNING MODELS")
    print("===================================")

    data = np.load(
        os.path.join(
            DATA_DIR,
            "sensor_signals.npz"
        )
    )

    signals = data["signals"][:32].astype(
        np.float32
    )

    scaler = joblib.load(
        os.path.join(
            MODEL_DIR,
            "deep_model_scaler.pkl"
        )
    )

    signals = (
        signals - scaler["mean"]
    ) / scaler["std"]

    signals = signals.astype(np.float32)

    spectrograms = create_spectrograms(
        signals
    )

    models = [
        (
            "1D CNN",
            "1d_cnn",
            CNN1D(),
            signals
        ),
        (
            "LSTM",
            "lstm",
            LSTMModel(),
            signals
        ),
        (
            "Spectrogram CNN",
            "spectrogram_cnn",
            SpectrogramCNN(),
            spectrograms
        )
    ]

    for display_name, filename, model, inputs in models:

        print("\nChecking:", display_name)

        checkpoint = torch.load(
            os.path.join(
                MODEL_DIR,
                filename + ".pth"
            ),
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

        session = get_onnx_session(
            filename + ".onnx"
        )

        with torch.no_grad():

            original_output = model(
                torch.from_numpy(inputs)
            ).numpy()

        onnx_outputs = get_onnx_output(
            session,
            inputs
        )

        onnx_output = np.asarray(
            onnx_outputs[0]
        )

        original_predictions = np.argmax(
            original_output,
            axis=1
        )

        onnx_predictions = np.argmax(
            onnx_output,
            axis=1
        )

        agreement = np.mean(
            original_predictions == onnx_predictions
        )

        difference = np.max(
            np.abs(
                original_output - onnx_output
            )
        )

        print(
            "Prediction agreement:",
            round(agreement * 100, 2),
            "%"
        )

        print(
            "Maximum output difference:",
            float(difference)
        )

        if agreement == 1.0:

            print("Verification successful.")

        else:

            print("Warning: Predictions do not completely match.")


def show_model_sizes():

    print("\n===================================")
    print("ONNX MODEL SIZES")
    print("===================================")

    for filename in sorted(os.listdir(ONNX_DIR)):

        if filename.endswith(".onnx"):

            path = os.path.join(
                ONNX_DIR,
                filename
            )

            size_mb = (
                os.path.getsize(path) / (1024 * 1024)
            )

            print(
                filename,
                ":",
                round(size_mb, 4),
                "MB"
            )


def main():

    print("===================================")
    print("ONNX MODEL CONVERSION")
    print("===================================")

    convert_random_forest()

    convert_xgboost()

    convert_cnn1d()

    convert_lstm()

    convert_spectrogram_cnn()

    print("\n===================================")
    print("ALL FIVE MODELS CONVERTED")
    print("===================================")

    verify_classical_models()

    verify_deep_models()

    show_model_sizes()

    print("\n===================================")
    print("ONNX CONVERSION PROCESS COMPLETED")
    print("===================================")


if __name__ == "__main__":

    main()
