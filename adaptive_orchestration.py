
import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import onnxruntime as ort
import joblib

from scipy.signal import stft
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split

from orchestration_config import (
    SIGNAL_DATA_PATH,
    MODEL_PATHS,
    BENCHMARK_RESULTS_PATH,
    RESULTS_DIR,
    REPORTS_DIR,
    BASE_ENERGY_MJ,
    MISSION_WINDOWS,
    BATTERY_LEVELS,
    RANDOM_SEEDS,
    CASCADE_CONFIDENCE_THRESHOLD,
    ALERT_CONFIDENCE_THRESHOLD,
    ALERT_COOLDOWN_WINDOWS,
    THRESHOLD_POLICY_SWITCH_LEVEL
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.path.join(PROJECT_ROOT, "models", "deep_model_scaler.pkl")
CLASSICAL_ENCODER_PATH = os.path.join(
    PROJECT_ROOT, "models", "label_encoder.pkl"
)
DEEP_ENCODER_PATH = os.path.join(
    PROJECT_ROOT, "models", "deep_model_label_encoder.pkl"
)

CLASS_NAMES = [
    "normal",
    "imbalance",
    "misalignment",
    "looseness"
]

PARETO_MODELS = [
    "random_forest",
    "xgboost"
]

ALL_MODELS = [
    "random_forest",
    "xgboost",
    "cnn1d",
    "lstm",
    "spec_cnn"
]

MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "cnn1d": "1D CNN",
    "lstm": "LSTM",
    "spec_cnn": "Spectrogram CNN"
}


def load_dataset():

    if not os.path.exists(SIGNAL_DATA_PATH):
        raise FileNotFoundError(
            f"Sensor dataset not found: {SIGNAL_DATA_PATH}"
        )

    data = np.load(SIGNAL_DATA_PATH)

    signals = data["signals"]
    labels = data["labels"]

    if signals.ndim != 3:
        raise ValueError(
            f"Expected signals with 3 dimensions, got {signals.shape}"
        )

    if signals.shape[1] != 3:
        raise ValueError(
            f"Expected 3 sensor channels, got {signals.shape[1]}"
        )

    if len(signals) != len(labels):
        raise ValueError(
            "Number of signals and labels does not match."
        )

    return signals.astype(np.float32), np.asarray(labels)


def normalize_labels(labels):
    normalized = []

    for label in labels:
        if isinstance(label, bytes):
            label = label.decode("utf-8")

        if isinstance(label, np.generic):
            label = label.item()

        label = str(label).strip().lower()

        if label not in CLASS_NAMES:
            raise ValueError(f"Unsupported fault label: {label}")

        normalized.append(label)

    return np.asarray(normalized)


def load_encoders():
    for path in [CLASSICAL_ENCODER_PATH, DEEP_ENCODER_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required label encoder not found: {path}")

    classical_encoder = joblib.load(CLASSICAL_ENCODER_PATH)
    deep_encoder = joblib.load(DEEP_ENCODER_PATH)

    classical_classes = [str(x).lower() for x in classical_encoder.classes_]
    deep_classes = [str(x).lower() for x in deep_encoder.classes_]

    print("Classical encoder classes:", classical_classes)
    print("Deep-learning encoder classes:", deep_classes)

    if set(classical_classes) != set(CLASS_NAMES):
        raise ValueError("Classical encoder classes do not match expected fault classes.")

    if set(deep_classes) != set(CLASS_NAMES):
        raise ValueError("Deep-learning encoder classes do not match expected fault classes.")

    return {
        "random_forest": classical_encoder,
        "xgboost": classical_encoder,
        "cnn1d": deep_encoder,
        "lstm": deep_encoder,
        "spec_cnn": deep_encoder
    }


def load_deep_scaler():
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Deep-model scaler not found: {SCALER_PATH}")

    scaler = joblib.load(SCALER_PATH)
    mean = np.asarray(scaler["mean"], dtype=np.float32).reshape(1, 3, 1)
    std = np.asarray(scaler["std"], dtype=np.float32).reshape(1, 3, 1)

    return mean, std


def extract_time_features(signals):

    feature_rows = []

    for signal in signals:

        features = []

        for channel in signal:

            features.extend([
                np.mean(channel),
                np.std(channel),
                np.sqrt(np.mean(np.square(channel))),
                np.max(np.abs(channel)),
                np.ptp(channel),
                skew(channel),
                kurtosis(channel)
            ])

        feature_rows.append(features)

    return np.asarray(feature_rows, dtype=np.float32)


def load_benchmark_results():

    if not os.path.exists(BENCHMARK_RESULTS_PATH):
        raise FileNotFoundError(
            f"Benchmark results not found: {BENCHMARK_RESULTS_PATH}"
        )

    df = pd.read_csv(BENCHMARK_RESULTS_PATH)

    required_columns = [
        "model",
        "accuracy_percent",
        "mean_latency_ms",
        "estimated_energy_mj_per_inference",
        "model_size_mb"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Benchmark CSV is missing columns: {missing}"
        )

    return df


def create_model_sessions():

    sessions = {}

    for model_name, model_path in MODEL_PATHS.items():

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"ONNX model not found: {model_path}"
            )

        session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        sessions[model_name] = session

        print(
            f"Loaded {MODEL_DISPLAY_NAMES[model_name]}"
        )

    return sessions


def create_spectrograms(normalized_signals):
    spectrograms = []

    for signal in normalized_signals:
        channel_spectrograms = []

        for channel in signal:
            _, _, zxx = stft(
                channel,
                fs=4096,
                nperseg=128,
                noverlap=64
            )
            channel_spectrograms.append(
                np.log1p(np.abs(zxx)).astype(np.float32)
            )

        spectrograms.append(np.stack(channel_spectrograms, axis=0))

    return np.asarray(spectrograms, dtype=np.float32)


def prepare_model_inputs(signals, features, mean, std):
    normalized_signals = np.asarray(
        (signals - mean) / (std + 1e-8),
        dtype=np.float32
    )
    spectrograms = create_spectrograms(normalized_signals)

    return normalized_signals, spectrograms


def decode_probability_output(output):
    if isinstance(output, list) and output and isinstance(output[0], dict):
        values = np.zeros(4, dtype=np.float64)
        for key, value in output[0].items():
            try:
                values[int(key)] = float(value)
            except (TypeError, ValueError):
                continue
        if values.sum() > 0:
            return values / values.sum()

    array = np.asarray(output)

    if array.dtype == object:
        flat = array.reshape(-1)
        if flat.size == 1 and isinstance(flat[0], dict):
            return decode_probability_output([flat[0]])
        return None

    if array.ndim < 2:
        return None

    flattened = array.reshape(array.shape[0], -1)

    if flattened.shape[0] != 1 or flattened.shape[1] != 4:
        return None

    values = flattened[0].astype(np.float64)

    if (
        np.all(values >= 0)
        and np.all(values <= 1)
        and np.isclose(values.sum(), 1.0, atol=1e-3)
    ):
        return values

    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def get_model_prediction(model_name, session, sample, encoders):
    input_info = session.get_inputs()[0]
    input_data = np.asarray(sample, dtype=np.float32)

    expected_rank = len(input_info.shape)
    if input_data.ndim == expected_rank - 1:
        input_data = np.expand_dims(input_data, axis=0)

    if input_data.ndim != expected_rank:
        raise ValueError(
            f"{MODEL_DISPLAY_NAMES[model_name]} expects rank {expected_rank}; "
            f"received shape {input_data.shape}."
        )

    input_data = np.ascontiguousarray(input_data)
    outputs = session.run(None, {input_info.name: input_data})

    numeric_prediction = None
    probabilities = None

    for output in outputs:
        candidate = decode_probability_output(output)
        if candidate is not None:
            probabilities = candidate
            continue

        array = np.asarray(output)
        if array.dtype != object and array.size == 1:
            numeric_prediction = int(array.reshape(-1)[0])

    encoder_classes = [
        str(value).lower() for value in encoders[model_name].classes_
    ]

    if probabilities is None:
        if numeric_prediction is None:
            raise RuntimeError(
                f"Could not interpret ONNX outputs for {MODEL_DISPLAY_NAMES[model_name]}."
            )
        if not 0 <= numeric_prediction < len(encoder_classes):
            raise ValueError(
                f"Invalid class index {numeric_prediction} from {MODEL_DISPLAY_NAMES[model_name]}."
            )
        probabilities = np.zeros(len(encoder_classes), dtype=np.float64)
        probabilities[numeric_prediction] = 1.0

    if numeric_prediction is None:
        numeric_prediction = int(np.argmax(probabilities))

    if not 0 <= numeric_prediction < len(encoder_classes):
        raise ValueError(
            f"Invalid class index {numeric_prediction} from {MODEL_DISPLAY_NAMES[model_name]}."
        )

    class_name = encoder_classes[numeric_prediction]
    if class_name not in CLASS_NAMES:
        raise ValueError(f"Unknown predicted class: {class_name}")

    canonical_prediction = CLASS_NAMES.index(class_name)
    confidence = float(np.max(probabilities))

    return canonical_prediction, confidence, probabilities


def get_sample_for_model(model_name, timeline, index):
    if model_name in ["random_forest", "xgboost"]:
        return timeline["features"][index]
    if model_name in ["cnn1d", "lstm"]:
        return timeline["normalized_signals"][index]
    if model_name == "spec_cnn":
        return timeline["spectrograms"][index]
    raise ValueError(f"Unknown model: {model_name}")


def predict_with_model(model_name, timeline, index, sessions, encoders):
    sample = get_sample_for_model(model_name, timeline, index)
    return get_model_prediction(
        model_name,
        sessions[model_name],
        sample,
        encoders
    )


def prepare_mission_data(signals, labels, mean, std):
    indices = np.arange(len(signals))

    _, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    test_signals = signals[test_indices]

    test_label_names = normalize_labels(labels[test_indices])
    class_to_index = {
        class_name: index
        for index, class_name in enumerate(CLASS_NAMES)
    }
    test_labels = np.asarray(
        [class_to_index[label] for label in test_label_names],
        dtype=np.int64
    )

    features = extract_time_features(test_signals)
    normalized_signals, spectrograms = prepare_model_inputs(
        test_signals,
        features,
        mean,
        std
    )

    return (
        test_signals,
        features,
        normalized_signals,
        spectrograms,
        test_labels
    )


def generate_fault_timeline(
    signals,
    features,
    normalized_signals,
    spectrograms,
    labels,
    mission_windows,
    seed
):
    rng = np.random.default_rng(seed)

    timeline_indices = rng.integers(
        0,
        len(signals),
        size=mission_windows
    )

    return {
        "signals": signals[timeline_indices],
        "features": features[timeline_indices],
        "normalized_signals": normalized_signals[timeline_indices],
        "spectrograms": spectrograms[timeline_indices],
        "labels": labels[timeline_indices]
    }


def load_model_energy(benchmark_df):

    energy = {}

    for model_name in ALL_MODELS:

        display_name = MODEL_DISPLAY_NAMES[model_name]

        matching = benchmark_df[
            benchmark_df["model"].astype(str).str.lower()
            == display_name.lower()
        ]

        if matching.empty:
            raise ValueError(
                f"No benchmark energy found for {display_name}"
            )

        energy[model_name] = float(
            matching.iloc[0][
                "estimated_energy_mj_per_inference"
            ]
        )

    return energy


def calculate_battery_capacity(
    mission_windows,
    model_energy,
    battery_level
):

    cheapest_energy = min(model_energy.values())
    costliest_energy = max(model_energy.values())

    minimum_budget = mission_windows * (
        BASE_ENERGY_MJ + cheapest_energy
    )

    maximum_budget = mission_windows * (
        BASE_ENERGY_MJ + costliest_energy
    )

    return minimum_budget + battery_level * (
        maximum_budget - minimum_budget
    )


def select_affordable_model(
    remaining_energy,
    remaining_windows,
    model_energy,
    preferred_models
):

    affordable = []

    for model_name in preferred_models:

        required_energy = remaining_windows * (
            BASE_ENERGY_MJ + model_energy[model_name]
        )

        if required_energy <= remaining_energy + 1e-9:
            affordable.append(model_name)

    if not affordable:
        return None

    return max(
        affordable,
        key=lambda name: model_energy[name]
    )


def choose_threshold_model(
    remaining_energy,
    remaining_windows,
    model_energy,
    mission_windows
):

    if remaining_windows <= 0:
        return None

    maximum_mission_budget = calculate_battery_capacity(
        mission_windows,
        model_energy,
        1.0
    )

    remaining_battery_fraction = (
        remaining_energy / maximum_mission_budget
        if maximum_mission_budget > 0
        else 0.0
    )

    preferred_model = (
        "xgboost"
        if remaining_battery_fraction >= THRESHOLD_POLICY_SWITCH_LEVEL
        else "random_forest"
    )

    required_energy = remaining_windows * (
        BASE_ENERGY_MJ + model_energy[preferred_model]
    )

    if required_energy <= remaining_energy + 1e-9:
        return preferred_model

    fallback_model = "random_forest"
    fallback_required = remaining_windows * (
        BASE_ENERGY_MJ + model_energy[fallback_model]
    )

    if fallback_required <= remaining_energy + 1e-9:
        return fallback_model

    return None


def choose_pacing_model(
    remaining_energy,
    remaining_windows,
    model_energy
):

    if remaining_windows <= 0:
        return None

    cheapest_model = min(
        model_energy,
        key=model_energy.get
    )

    minimum_required = remaining_windows * (
        BASE_ENERGY_MJ + model_energy[cheapest_model]
    )

    spare_energy = max(
        0.0,
        remaining_energy - minimum_required
    )

    spare_per_window = spare_energy / remaining_windows

    affordable_models = [
        model_name
        for model_name, energy in model_energy.items()
        if energy <= (
            model_energy[cheapest_model] + spare_per_window
        )
    ]

    if not affordable_models:
        return cheapest_model

    return max(
        affordable_models,
        key=lambda name: model_energy[name]
    )


def calculate_metrics(
    predictions,
    true_labels,
    monitored_mask,
    total_windows
):
    predictions = np.asarray(predictions, dtype=np.int64)
    true_labels = np.asarray(true_labels, dtype=np.int64)
    monitored_mask = np.asarray(monitored_mask, dtype=bool)

    if not (
        len(predictions) == len(true_labels)
        == len(monitored_mask) == total_windows
    ):
        raise ValueError(
            "Predictions, true labels, monitored mask, and total_windows "
            "must all have the same length."
        )

    if np.any((true_labels < 0) | (true_labels >= len(CLASS_NAMES))):
        raise ValueError(
            "True labels must use canonical class IDs: "
            "0=normal, 1=imbalance, 2=misalignment, 3=looseness."
        )

    if np.any(monitored_mask & (
        (predictions < 0) | (predictions >= len(CLASS_NAMES))
    )):
        raise ValueError(
            "Every monitored prediction must contain a valid class ID."
        )

    monitored_predictions = predictions[monitored_mask]
    monitored_labels = true_labels[monitored_mask]

    monitored_count = int(np.sum(monitored_mask))
    correct = int(np.sum(monitored_predictions == monitored_labels))

    effective_accuracy = correct / total_windows if total_windows else 0.0
    uptime = monitored_count / total_windows if total_windows else 0.0

    all_fault_mask = true_labels != 0
    all_healthy_mask = true_labels == 0

    detected_faults = np.sum(
        (predictions != 0) & all_fault_mask & monitored_mask
    )
    total_faults = int(np.sum(all_fault_mask))
    fault_recall = (
        detected_faults / total_faults if total_faults else 0.0
    )

    false_alarms = np.sum(
        (predictions != 0) & all_healthy_mask & monitored_mask
    )
    total_healthy = int(np.sum(all_healthy_mask))
    false_alarm_rate = (
        false_alarms / total_healthy if total_healthy else 0.0
    )

    monitored_accuracy = (
        correct / monitored_count if monitored_count else 0.0
    )

    return {
        "uptime_percent": uptime * 100,
        "effective_accuracy_percent": effective_accuracy * 100,
        "monitored_accuracy_percent": monitored_accuracy * 100,
        "fault_recall_percent": fault_recall * 100,
        "false_alarm_rate_percent": false_alarm_rate * 100
    }


def run_policy(
    policy_name,
    timeline,
    sessions,
    encoders,
    model_energy,
    battery_level,
    mission_windows,
    seed
):

    signals = timeline["signals"]
    features = timeline["features"]
    true_labels = timeline["labels"]

    if not 0.0 <= battery_level <= 1.0:
        raise ValueError("battery_level must be between 0.0 and 1.0.")

    if mission_windows <= 0:
        raise ValueError("mission_windows must be greater than zero.")

    if any((not np.isfinite(value)) or value < 0 for value in model_energy.values()):
        raise ValueError("Every model energy value must be finite and non-negative.")

    battery_capacity = calculate_battery_capacity(
        mission_windows,
        model_energy,
        battery_level
    )

    remaining_energy = battery_capacity

    predictions = np.full(
        mission_windows,
        -1,
        dtype=np.int64
    )

    monitored_mask = np.zeros(
        mission_windows,
        dtype=bool
    )

    total_energy = 0.0
    escalation_count = 0
    alerts = []
    model_usage = {
        model_name: 0
        for model_name in ALL_MODELS
    }

    last_alert_window = -ALERT_COOLDOWN_WINDOWS

    cheapest_model = min(
        model_energy,
        key=model_energy.get
    )

    for index in range(mission_windows):

        remaining_windows = mission_windows - index

        if policy_name.startswith("static:"):

            selected_model = policy_name.split(":")[1]

        elif policy_name == "threshold":

            selected_model = choose_threshold_model(
                remaining_energy,
                remaining_windows,
                model_energy,
                mission_windows
            )

        elif policy_name == "pacing":

            selected_model = choose_pacing_model(
                remaining_energy,
                remaining_windows,
                model_energy
            )

        elif policy_name == "cascade":

            selected_model = cheapest_model

        else:
            raise ValueError(
                f"Unknown policy: {policy_name}"
            )

        if selected_model is None:
            break

        step_energy = BASE_ENERGY_MJ

        model_runs = []

        if policy_name == "cascade":

            cheapest_step_cost = (
                BASE_ENERGY_MJ + model_energy[cheapest_model]
            )

            reserve_for_remaining_windows = (
                remaining_windows - 1
            ) * cheapest_step_cost

            if (
                remaining_energy
                < cheapest_step_cost + reserve_for_remaining_windows - 1e-9
            ):
                break

            prediction, confidence, probabilities = (
                predict_with_model(
                    cheapest_model,
                    timeline,
                    index,
                    sessions,
                    encoders
                )
            )

            step_energy += model_energy[cheapest_model]
            model_runs.append(cheapest_model)

            suspicious = (
                prediction != 0
                or confidence < CASCADE_CONFIDENCE_THRESHOLD
            )

            if suspicious:

                preferred = [
                    model_name
                    for model_name in PARETO_MODELS
                    if model_name != cheapest_model
                ]

                if preferred:

                    candidate = preferred[0]

                    reserve = (
                        remaining_windows - 1
                    ) * cheapest_step_cost

                    escalation_cost = model_energy[candidate]

                    if (
                        remaining_energy
                        >= step_energy + escalation_cost + reserve - 1e-9
                    ):

                        prediction, confidence, probabilities = (
                            predict_with_model(
                                candidate,
                                timeline,
                                index,
                                sessions,
                                encoders
                            )
                        )

                        step_energy += escalation_cost
                        model_runs.append(candidate)
                        escalation_count += 1

        else:

            prediction, confidence, probabilities = (
                predict_with_model(
                    selected_model,
                    timeline,
                    index,
                    sessions,
                    encoders
                )
            )

            step_energy += model_energy[selected_model]
            model_runs.append(selected_model)

        if step_energy > remaining_energy + 1e-9:
            break

        remaining_energy -= step_energy
        total_energy += step_energy

        predictions[index] = prediction
        monitored_mask[index] = True

        for model_name in model_runs:
            model_usage[model_name] += 1

        if (
            prediction != 0
            and confidence >= ALERT_CONFIDENCE_THRESHOLD
            and index - last_alert_window
            >= ALERT_COOLDOWN_WINDOWS
        ):

            alerts.append({
                "window": index,
                "predicted_fault": CLASS_NAMES[prediction],
                "confidence": confidence
            })

            last_alert_window = index

    metrics = calculate_metrics(
        predictions,
        true_labels,
        monitored_mask,
        mission_windows
    )

    return {
        "policy": policy_name,
        "battery_level": battery_level,
        "seed": seed,
        "mission_windows": mission_windows,
        "monitored_windows": int(np.sum(monitored_mask)),
        "unmonitored_windows": int(
            mission_windows - np.sum(monitored_mask)
        ),
        "total_energy_mj": total_energy,
        "total_energy_j": total_energy / 1000,
        "remaining_energy_mj": remaining_energy,
        "escalation_count": escalation_count,
        "alert_count": len(alerts),
        "model_usage": json.dumps(model_usage),
        "alerts": json.dumps(alerts),
        **metrics
    }


def run_all_experiments():

    print("=" * 65)
    print("ENERGY-AWARE PREDICTIVE MAINTENANCE")
    print("ADAPTIVE MODEL ORCHESTRATION")
    print("=" * 65)

    print("\nLoading sensor dataset...")

    signals, raw_labels = load_dataset()

    labels = normalize_labels(raw_labels)

    print("Dataset shape:", signals.shape)
    print("Labels shape:", labels.shape)

    print("\nLoading saved label encoders...")
    encoders = load_encoders()

    print("\nLoading deep-model scaler...")
    mean, std = load_deep_scaler()
    print("Scaler mean shape:", mean.shape)
    print("Scaler standard deviation shape:", std.shape)

    print("\nPreparing mission data...")

    (
        test_signals,
        features,
        normalized_signals,
        spectrograms,
        test_labels
    ) = prepare_mission_data(
        signals,
        labels,
        mean,
        std
    )

    print("Test signals:", test_signals.shape)
    print("Test features:", features.shape)
    print("Normalized deep signals:", normalized_signals.shape)
    print("Spectrograms:", spectrograms.shape)

    print("\nLoading benchmark results...")

    benchmark_df = load_benchmark_results()

    model_energy = load_model_energy(benchmark_df)

    for model_name, energy in model_energy.items():

        print(
            f"{MODEL_DISPLAY_NAMES[model_name]}: "
            f"{energy:.6f} mJ"
        )

    print("\nLoading ONNX models...")

    sessions = create_model_sessions()

    print("\nChecking one prediction per model...")
    test_timeline = {
        "features": features,
        "normalized_signals": normalized_signals,
        "spectrograms": spectrograms
    }

    for model_name in ALL_MODELS:
        prediction, confidence, _ = predict_with_model(
            model_name,
            test_timeline,
            0,
            sessions,
            encoders
        )
        print(
            f"{MODEL_DISPLAY_NAMES[model_name]} test prediction: "
            f"{CLASS_NAMES[prediction]} "
            f"(confidence={confidence:.4f})"
        )

    policies = [
        "static:random_forest",
        "static:xgboost",
        "static:cnn1d",
        "static:lstm",
        "static:spec_cnn",
        "threshold",
        "pacing",
        "cascade"
    ]

    results = []

    total_experiments = (
        len(policies)
        * len(BATTERY_LEVELS)
        * len(RANDOM_SEEDS)
    )

    completed = 0

    print("\nStarting battery mission experiments...")

    for battery_level in BATTERY_LEVELS:

        for seed in RANDOM_SEEDS:

            timeline = generate_fault_timeline(
                test_signals,
                features,
                normalized_signals,
                spectrograms,
                test_labels,
                MISSION_WINDOWS,
                seed
            )

            for policy in policies:

                result = run_policy(
                    policy,
                    timeline,
                    sessions,
                    encoders,
                    model_energy,
                    battery_level,
                    MISSION_WINDOWS,
                    seed
                )

                results.append(result)

                completed += 1

                print(
                    f"[{completed}/{total_experiments}] "
                    f"{policy} | "
                    f"Battery={battery_level:.2f} | "
                    f"Uptime={result['uptime_percent']:.2f}% | "
                    f"Accuracy={result['effective_accuracy_percent']:.2f}%"
                )

    results_df = pd.DataFrame(results)

    csv_path = os.path.join(
        RESULTS_DIR,
        "orchestration_results.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False
    )

    summary = (
        results_df
        .groupby(["policy", "battery_level"])
        .agg({
            "uptime_percent": "mean",
            "effective_accuracy_percent": "mean",
            "monitored_accuracy_percent": "mean",
            "fault_recall_percent": "mean",
            "false_alarm_rate_percent": "mean",
            "total_energy_j": "mean",
            "escalation_count": "mean",
            "alert_count": "mean"
        })
        .reset_index()
    )

    summary_path = os.path.join(
        RESULTS_DIR,
        "orchestration_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    json_path = os.path.join(
        RESULTS_DIR,
        "orchestration_summary.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            {
                "mission_windows": MISSION_WINDOWS,
                "battery_levels": BATTERY_LEVELS,
                "random_seeds": RANDOM_SEEDS,
                "base_energy_mj": BASE_ENERGY_MJ,
                "cascade_threshold": CASCADE_CONFIDENCE_THRESHOLD,
                "threshold_policy_switch_level": THRESHOLD_POLICY_SWITCH_LEVEL,
                "alert_threshold": ALERT_CONFIDENCE_THRESHOLD,
                "alert_cooldown": ALERT_COOLDOWN_WINDOWS,
                "model_energy_mj": model_energy,
                "results": summary.to_dict(orient="records")
            },
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("ORCHESTRATION EXPERIMENTS COMPLETED")
    print("=" * 65)

    print("\nAverage results:")
    print(summary.to_string(index=False))

    print("\nGenerated files:")
    print(csv_path)
    print(summary_path)
    print(json_path)


if __name__ == "__main__":
    run_all_experiments()
