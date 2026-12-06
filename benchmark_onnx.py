
import os
import gc
import json
import time
import platform
import numpy as np
import pandas as pd
import onnxruntime as ort
import joblib
import psutil

from datetime import datetime
from sklearn.model_selection import train_test_split
from scipy.signal import stft


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
ONNX_DIR = os.path.join(MODEL_DIR, "onnx")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

FEATURE_FILE = os.path.join(DATA_DIR, "extracted_features.csv")
SIGNAL_FILE = os.path.join(DATA_DIR, "sensor_signals.npz")

SCALER_FILE = os.path.join(MODEL_DIR, "deep_model_scaler.pkl")
LABEL_ENCODER_FILE = os.path.join(
    MODEL_DIR, "deep_model_label_encoder.pkl"
)

WARMUP_RUNS = 50
BENCHMARK_RUNS = 1000

EDGE_SLOWDOWN = 1.0
DEVICE_POWER_WATTS = 5.0

RANDOM_STATE = 42

os.makedirs(RESULTS_DIR, exist_ok=True)


def get_process_memory_mb():

    process = psutil.Process(os.getpid())

    return process.memory_info().rss / (1024 * 1024)


def create_onnx_session(model_path):

    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    return session


def prepare_classical_data():

    print("\nPreparing classical model test data...")

    df = pd.read_csv(FEATURE_FILE)

    X = df.drop(columns=["fault_type"]).astype(np.float32)

    encoder = joblib.load(
        os.path.join(MODEL_DIR, "label_encoder.pkl")
    )

    y = encoder.transform(df["fault_type"])

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_test.to_numpy(dtype=np.float32), y_test


def prepare_deep_learning_data():

    print("\nPreparing deep learning test data...")

    data = np.load(SIGNAL_FILE)

    signals = data["signals"]
    labels = data["labels"]

    encoder = joblib.load(LABEL_ENCODER_FILE)

    y = encoder.transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        signals,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    scaler = joblib.load(SCALER_FILE)

    mean = np.asarray(
        scaler["mean"],
        dtype=np.float32
    ).reshape(1, 3, 1)

    std = np.asarray(
        scaler["std"],
        dtype=np.float32
    ).reshape(1, 3, 1)

    X_test = (
        X_test - mean
    ) / (std + 1e-8)

    X_test = np.asarray(
        X_test,
        dtype=np.float32
    )

    print("Prepared deep test data:", X_test.shape)

    print("Prepared labels:", y_test.shape)

    return X_test, y_test

def create_spectrograms(signals):

    spectrograms = []

    for signal in signals:

        channels = []

        for channel in signal:

            _, _, Zxx = stft(
                channel,
                fs=4096,
                nperseg=128,
                noverlap=64
            )

            spec = np.abs(Zxx)

            spec = np.log1p(spec)

            channels.append(spec)

        spectrograms.append(
            np.asarray(channels, dtype=np.float32)
        )

    return np.asarray(spectrograms, dtype=np.float32)




def get_prediction(session, input_data):

    input_name = session.get_inputs()[0].name

    input_data = np.asarray(
        input_data,
        dtype=np.float32
    )

    expected_rank = len(session.get_inputs()[0].shape)

    if input_data.ndim == expected_rank - 1:

        input_data = np.expand_dims(
            input_data,
            axis=0
        )

    if input_data.ndim != expected_rank:

        raise ValueError(
            f"Expected input rank {expected_rank}, "
            f"received {input_data.ndim}. "
            f"Input shape: {input_data.shape}"
        )

    outputs = session.run(
        None,
        {input_name: input_data}
    )

    output = np.asarray(outputs[0])

    if output.ndim == 2 and output.shape[1] == 1:

        prediction = int(output[0, 0])

    elif output.ndim == 1 and output.size == 1:

        prediction = int(output[0])

    elif output.ndim == 2:

        prediction = int(np.argmax(output[0]))

    elif output.ndim == 1:

        prediction = int(np.argmax(output))

    else:

        raise ValueError(
            f"Unexpected ONNX output shape: {output.shape}"
        )

    return prediction

def calculate_accuracy(session, X_test, y_test):
    print("\n--- ACCURACY DEBUG ---")
    print("Input data shape:", np.asarray(X_test).shape)
    print("Labels shape:", np.asarray(y_test).shape)
    print("ONNX input name:", session.get_inputs()[0].name)
    print("ONNX expected input shape:", session.get_inputs()[0].shape)
    print("ONNX expected input rank:", len(session.get_inputs()[0].shape))
    print("----------------------\n")

    predictions = []

    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)

    expected_rank = len(session.get_inputs()[0].shape)

    if X_test.ndim == expected_rank + 1:

        if X_test.shape[0] == 1:

            X_test = X_test[0]

        else:

            raise ValueError(
                f"Unexpected test data shape: {X_test.shape}"
            )

    if X_test.shape[0] != len(y_test):

        raise ValueError(
            f"Test data contains {X_test.shape[0]} samples, "
            f"but labels contain {len(y_test)} samples."
        )

    for sample in X_test:

        prediction = get_prediction(
            session,
            sample
        )

        predictions.append(prediction)

    predictions = np.asarray(predictions)

    accuracy = np.mean(
        predictions == y_test
    ) * 100

    return accuracy, predictions




def benchmark_latency(session, X_test):

    total_samples = len(X_test)

    print("Running warm-up...")

    for i in range(WARMUP_RUNS):

        sample = X_test[i % total_samples]

        get_prediction(
            session,
            sample
        )

    print("Running latency measurements...")

    latencies = []

    for i in range(BENCHMARK_RUNS):

        sample = X_test[i % total_samples]

        start_time = time.perf_counter()

        get_prediction(
            session,
            sample
        )

        end_time = time.perf_counter()

        latency_ms = (
            end_time - start_time
        ) * 1000

        latencies.append(latency_ms)

    latencies = np.asarray(latencies)

    mean_latency = np.mean(latencies)

    median_latency = np.median(latencies)

    p95_latency = np.percentile(latencies, 95)

    p99_latency = np.percentile(latencies, 99)

    std_latency = np.std(latencies)

    throughput = (
        1000 / mean_latency
        if mean_latency > 0
        else 0
    )

    return {
        "mean_latency_ms": float(mean_latency),
        "median_latency_ms": float(median_latency),
        "p95_latency_ms": float(p95_latency),
        "p99_latency_ms": float(p99_latency),
        "std_latency_ms": float(std_latency),
        "throughput_samples_per_second": float(throughput)
    }


def get_model_size_mb(model_path):

    size_bytes = os.path.getsize(model_path)

    return size_bytes / (1024 * 1024)


def calculate_energy(latency_ms):

    energy_mj = (
        latency_ms
        * EDGE_SLOWDOWN
        * DEVICE_POWER_WATTS
    )

    return energy_mj


def benchmark_model(
    model_name,
    model_file,
    X_test,
    y_test
):

    model_path = os.path.join(
        ONNX_DIR,
        model_file
    )

    print("\n" + "=" * 55)

    print("BENCHMARKING:", model_name)

    print("=" * 55)

    if not os.path.exists(model_path):

        print("Model file not found:", model_path)

        return None

    gc.collect()

    memory_before = get_process_memory_mb()

    session = create_onnx_session(model_path)

    memory_after = get_process_memory_mb()

    memory_used = max(
        0,
        memory_after - memory_before
    )

    print("\nCalculating prediction accuracy...")

    accuracy, predictions = calculate_accuracy(
        session,
        X_test,
        y_test
    )

    print("Accuracy:", round(accuracy, 4), "%")

    latency_results = benchmark_latency(
        session,
        X_test
    )

    model_size = get_model_size_mb(model_path)

    energy = calculate_energy(
        latency_results["mean_latency_ms"]
    )

    result = {
        "model": model_name,
        "accuracy_percent": float(accuracy),
        "mean_latency_ms": latency_results["mean_latency_ms"],
        "median_latency_ms": latency_results["median_latency_ms"],
        "p95_latency_ms": latency_results["p95_latency_ms"],
        "p99_latency_ms": latency_results["p99_latency_ms"],
        "latency_std_ms": latency_results["std_latency_ms"],
        "throughput_samples_per_second": (
            latency_results["throughput_samples_per_second"]
        ),
        "memory_increase_mb": float(memory_used),
        "model_size_mb": float(model_size),
        "estimated_energy_mj_per_inference": float(energy)
    }

    print("\nBenchmark Results")

    for key, value in result.items():

        print(f"{key}: {value}")

    del session

    gc.collect()

    return result


def main():

    print("\n")
    print("=" * 65)
    print("ENERGY-AWARE PREDICTIVE MAINTENANCE")
    print("UNIFIED ONNX PERFORMANCE BENCHMARK")
    print("=" * 65)

    print("\nSystem Information")

    print("Operating System:", platform.system())

    print("Processor:", platform.processor())

    print("Python Version:", platform.python_version())

    print("ONNX Runtime Version:", ort.__version__)

    print("Execution Provider: CPUExecutionProvider")

    print("\nBenchmark Configuration")

    print("Warm-up Runs:", WARMUP_RUNS)

    print("Benchmark Runs:", BENCHMARK_RUNS)

    print("Edge Slowdown Factor:", EDGE_SLOWDOWN)

    print("Assumed Device Power:", DEVICE_POWER_WATTS, "W")

    classical_X, classical_y = prepare_classical_data()

    deep_X, deep_y = prepare_deep_learning_data()
    print("\nDEEP DATA SHAPE CHECK")
    print("deep_X shape:", deep_X.shape)
    print("deep_y shape:", deep_y.shape)
    spectrogram_X = create_spectrograms(deep_X)
    print("\nSPECTROGRAM DATA SHAPE CHECK")
    print("spectrogram_X shape:", spectrogram_X.shape)
    assert deep_X.shape == (400, 3, 2048), (
    f"Unexpected deep_X shape: {deep_X.shape}"
)
    assert deep_y.shape == (400,), (
    f"Unexpected deep_y shape: {deep_y.shape}"
)
    assert spectrogram_X.shape[0] == 400, (
    f"Unexpected spectrogram sample count: {spectrogram_X.shape}"
)

    benchmark_results = []

    classical_models = [
        (
            "Random Forest",
            "random_forest.onnx"
        ),
        (
            "XGBoost",
            "xgboost.onnx"
        )
    ]

    deep_models = [
        (
            "1D CNN",
            "1d_cnn.onnx",
            deep_X,
            deep_y
        ),
        (
            "LSTM",
            "lstm.onnx",
            deep_X,
            deep_y
        ),
        (
            "Spectrogram CNN",
            "spectrogram_cnn.onnx",
            spectrogram_X,
            deep_y
        )
    ]

    for model_name, model_file in classical_models:

        result = benchmark_model(
            model_name,
            model_file,
            classical_X,
            classical_y
        )

        if result is not None:

            benchmark_results.append(result)

    for model_name, model_file, X_test, y_test in deep_models:

        result = benchmark_model(
            model_name,
            model_file,
            X_test,
            y_test
        )

        if result is not None:

            benchmark_results.append(result)

    if not benchmark_results:

        print("\nNo models were successfully benchmarked.")

        return

    results_df = pd.DataFrame(benchmark_results)

    csv_path = os.path.join(
        RESULTS_DIR,
        "onnx_benchmark_results.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    summary = {
        "benchmark_timestamp": datetime.now().isoformat(),
        "operating_system": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "execution_provider": "CPUExecutionProvider",
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "edge_slowdown_factor": EDGE_SLOWDOWN,
        "assumed_device_power_watts": DEVICE_POWER_WATTS,
        "models": benchmark_results
    }

    json_path = os.path.join(
        RESULTS_DIR,
        "onnx_benchmark_summary.json"
    )

    with open(json_path, "w") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n")
    print("=" * 75)
    print("FINAL ONNX BENCHMARK COMPARISON")
    print("=" * 75)

    display_columns = [
        "model",
        "accuracy_percent",
        "mean_latency_ms",
        "p95_latency_ms",
        "throughput_samples_per_second",
        "memory_increase_mb",
        "model_size_mb",
        "estimated_energy_mj_per_inference"
    ]

    print(
        results_df[display_columns].to_string(
            index=False
        )
    )

    print("\nBenchmark completed successfully.")

    print("\nResults saved to:")

    print(csv_path)

    print(json_path)

    print("\nAll five models have been benchmarked.")


if __name__ == "__main__":

    main()
