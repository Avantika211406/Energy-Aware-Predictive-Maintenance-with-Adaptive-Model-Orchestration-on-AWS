import os
import numpy as np
import pandas as pd

from scipy.stats import skew, kurtosis

DATA_PATH = "data/sensor_signals.npz"
OUTPUT_DIR = "data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

data = np.load(DATA_PATH)

signals = data["signals"]
labels = data["labels"]

feature_rows = []

for i, signal in enumerate(signals):

    row = {}

    channel_names = ["acc_x", "acc_y", "mic"]

    for channel_index, channel_name in enumerate(channel_names):

        x = signal[channel_index]

        row[f"{channel_name}_mean"] = np.mean(x)
        row[f"{channel_name}_std"] = np.std(x)
        row[f"{channel_name}_rms"] = np.sqrt(np.mean(x ** 2))
        row[f"{channel_name}_peak"] = np.max(np.abs(x))
        row[f"{channel_name}_ptp"] = np.ptp(x)
        row[f"{channel_name}_skewness"] = skew(x)
        row[f"{channel_name}_kurtosis"] = kurtosis(x)

    row["fault_type"] = labels[i]

    feature_rows.append(row)

df = pd.DataFrame(feature_rows)

output_path = os.path.join(OUTPUT_DIR, "extracted_features.csv")

df.to_csv(output_path, index=False)

print("Feature extraction completed!")
print("Total samples:", len(df))
print("Total features:", len(df.columns) - 1)

print("\nFeature dataset shape:")
print(df.shape)

print("\nClass distribution:")
print(df["fault_type"].value_counts())

print("\nSaved to:", output_path)