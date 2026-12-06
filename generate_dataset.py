import os
import numpy as np
import pandas as pd

np.random.seed(42)

OUTPUT_DIR = "data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

SAMPLING_RATE = 4096
SAMPLES_PER_WINDOW = 2048
WINDOWS_PER_CLASS = 500

CLASSES = ["normal", "imbalance", "misalignment", "looseness"]

signals = []
labels = []
metadata = []

time = np.arange(SAMPLES_PER_WINDOW) / SAMPLING_RATE

def generate_signal(fault_type):
    base_frequency = 50
    noise_level = 0.15

    if fault_type == "normal":
        acc_x = 0.5 * np.sin(2 * np.pi * base_frequency * time)
        acc_y = 0.4 * np.sin(2 * np.pi * base_frequency * time)
        mic = 0.2 * np.sin(2 * np.pi * 200 * time)

    elif fault_type == "imbalance":
        acc_x = 1.5 * np.sin(2 * np.pi * base_frequency * time)
        acc_y = 0.8 * np.sin(2 * np.pi * base_frequency * time)
        mic = 0.5 * np.sin(2 * np.pi * 200 * time)

    elif fault_type == "misalignment":
        acc_x = (
            0.8 * np.sin(2 * np.pi * base_frequency * time)
            + 0.7 * np.sin(2 * np.pi * 2 * base_frequency * time)
        )
        acc_y = (
            0.9 * np.sin(2 * np.pi * base_frequency * time)
            + 0.6 * np.sin(2 * np.pi * 2 * base_frequency * time)
        )
        mic = 0.7 * np.sin(2 * np.pi * 300 * time)

    else:
        acc_x = (
            0.6 * np.sin(2 * np.pi * base_frequency * time)
            + 0.8 * np.sin(2 * np.pi * 3 * base_frequency * time)
        )
        acc_y = (
            0.5 * np.sin(2 * np.pi * base_frequency * time)
            + 0.9 * np.sin(2 * np.pi * 3 * base_frequency * time)
        )
        mic = 1.0 * np.sin(2 * np.pi * 400 * time)

    acc_x += np.random.normal(0, noise_level, SAMPLES_PER_WINDOW)
    acc_y += np.random.normal(0, noise_level, SAMPLES_PER_WINDOW)
    mic += np.random.normal(0, noise_level, SAMPLES_PER_WINDOW)

    return np.stack([acc_x, acc_y, mic]).astype(np.float32)

window_id = 0

for fault_type in CLASSES:
    for _ in range(WINDOWS_PER_CLASS):
        signal = generate_signal(fault_type)

        signals.append(signal)
        labels.append(fault_type)

        metadata.append({
            "window_id": window_id,
            "fault_type": fault_type,
            "sampling_rate": SAMPLING_RATE,
            "samples_per_channel": SAMPLES_PER_WINDOW
        })

        window_id += 1

signals = np.array(signals, dtype=np.float32)
labels = np.array(labels)

metadata_df = pd.DataFrame(metadata)

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "sensor_signals.npz"),
    signals=signals,
    labels=labels
)

metadata_df.to_csv(
    os.path.join(OUTPUT_DIR, "metadata.csv"),
    index=False
)

print("Dataset generation completed successfully!")
print("Total windows:", len(signals))
print("Signal shape:", signals.shape)
print("Classes:", CLASSES)
print("Sampling rate:", SAMPLING_RATE)
print("Samples per window:", SAMPLES_PER_WINDOW)
print("\nClass distribution:")
print(metadata_df["fault_type"].value_counts())