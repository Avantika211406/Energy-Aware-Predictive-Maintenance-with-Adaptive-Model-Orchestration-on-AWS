import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
ONNX_DIR = os.path.join(MODEL_DIR, "onnx")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

SIGNAL_DATA_PATH = os.path.join(DATA_DIR, "sensor_signals.npz")
FEATURE_DATA_PATH = os.path.join(DATA_DIR, "extracted_features.csv")

LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
DEEP_LABEL_ENCODER_PATH = os.path.join(
    MODEL_DIR, "deep_model_label_encoder.pkl"
)

MODEL_PATHS = {
    "random_forest": os.path.join(ONNX_DIR, "random_forest.onnx"),
    "xgboost": os.path.join(ONNX_DIR, "xgboost.onnx"),
    "cnn1d": os.path.join(ONNX_DIR, "1d_cnn.onnx"),
    "lstm": os.path.join(ONNX_DIR, "lstm.onnx"),
    "spec_cnn": os.path.join(ONNX_DIR, "spectrogram_cnn.onnx")
}

BENCHMARK_RESULTS_PATH = os.path.join(
    RESULTS_DIR, "onnx_benchmark_results.csv"
)

BASE_ENERGY_MJ = 3.0

DEVICE_POWER_WATTS = 5.0
EDGE_SLOWDOWN = 1.0

MISSION_WINDOWS = 3000
LIVE_WINDOWS = 300

BATTERY_LEVELS = [0.02, 0.1, 0.25, 0.5, 0.75, 1.0]

RANDOM_SEEDS = [42, 123, 456, 789, 2026]

CASCADE_CONFIDENCE_THRESHOLD = 0.85

ALERT_CONFIDENCE_THRESHOLD = 0.70
ALERT_COOLDOWN_WINDOWS = 20

THRESHOLD_POLICY_SWITCH_LEVEL = 0.50

WARMUP_RUNS = 10

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)