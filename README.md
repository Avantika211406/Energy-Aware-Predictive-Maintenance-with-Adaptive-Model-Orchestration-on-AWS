# Energy-Aware Predictive Maintenance with Adaptive Model Orchestration

An intelligent predictive maintenance framework that combines Machine Learning, Deep Learning, ONNX-based model optimization, and adaptive model orchestration to identify machine faults while considering inference latency, energy consumption, and model performance.

## Overview

Traditional predictive maintenance systems primarily focus on identifying equipment failures through sensor data. However, deploying machine learning models in resource-constrained environments introduces additional challenges, particularly regarding computational efficiency, inference latency, and energy consumption.

This project explores an energy-aware predictive maintenance framework that integrates multiple machine learning and deep learning models with an adaptive model orchestration mechanism.

The system analyzes simulated machine sensor signals, identifies potential mechanical faults, evaluates model performance, and explores how different models can be selected based on performance and energy-related constraints.

## Key Features

- **Synthetic Sensor Dataset Generation:** Generates multi-channel sensor signals representing different machine operating conditions and mechanical faults.

- **Feature Extraction:** Extracts statistical features from vibration and acoustic signals.

- **Classical Machine Learning:** Implements Random Forest and XGBoost classifiers for fault detection.

- **Deep Learning:** Implements 1D CNN, LSTM, and Spectrogram-based CNN architectures for sensor signal classification.

- **ONNX Model Conversion:** Converts trained models into ONNX format for standardized inference and performance evaluation.

- **Performance Benchmarking:** Evaluates models using accuracy, inference latency, throughput, memory usage, and model size.

- **Energy Estimation:** Estimates energy consumption per inference using measured latency and an assumed device power value.

- **Adaptive Model Orchestration:** Evaluates different model orchestration policies under varying battery conditions and performance constraints.

- **Pareto Analysis:** Studies trade-offs between model accuracy, inference latency, energy consumption, and model size.

- **Interactive Dashboard:** Provides a Streamlit-based interface to explore sensor signals, model benchmarks, orchestration results, and Pareto analysis.

## System Architecture

The project follows a multi-stage workflow:

```text
       Synthetic Sensor Data
                 |
                 v
        Dataset Generation
                 |
                 v
          Feature Extraction
                 |
          +------+------+
          |             |
          v             v
    Classical ML    Deep Learning
          |             |
     Random Forest   1D CNN
     XGBoost         LSTM
                     Spectrogram CNN
          |             |
          +------+------+
                 |
                 v
          Trained Models
                 |
                 v
          ONNX Conversion
                 |
                 v
       ONNX Model Benchmarking
                 |
                 v
       Adaptive Model Orchestration
                 |
                 v
           Pareto Analysis
                 |
                 v
       Interactive Streamlit Dashboard
```

## Dataset Description

The project uses a synthetically generated multi-channel sensor dataset.

Each sensor window contains three channels:

| Channel | Description |
|---|---|
| acc_x | Acceleration signal along the X-axis |
| acc_y | Acceleration signal along the Y-axis |
| mic | Microphone/acoustic signal |

### Dataset Configuration

| Parameter | Value |
|---|---|
| Sampling Rate | 4096 Hz |
| Samples per Window | 2048 |
| Windows per Class | 500 |
| Total Windows | 2000 |
| Number of Channels | 3 |

### Fault Categories

The dataset contains four operating conditions:

1. Normal
2. Imbalance
3. Misalignment
4. Looseness

The generated signals include simulated vibration and acoustic characteristics with added noise.

**Note:** The dataset is synthetically generated and is intended for experimentation and evaluation. Results obtained using this dataset should not be interpreted as proof of real-world predictive maintenance performance.

## Machine Learning Models

The classical machine learning pipeline uses statistical features extracted from the sensor signals.

The implemented algorithms are:

- Random Forest
- XGBoost

The extracted features include:

- Mean
- Standard Deviation
- Root Mean Square (RMS)
- Peak Amplitude
- Peak-to-Peak Value
- Skewness
- Kurtosis

These features are extracted independently from all three sensor channels.

## Deep Learning Models

The project implements three deep learning architectures:

| Model | Description |
|---|---|
| 1D CNN | Learns local patterns directly from multi-channel sensor signals |
| LSTM | Captures sequential dependencies in sensor signals |
| Spectrogram CNN | Learns patterns from time-frequency representations of sensor signals |

The models are trained and evaluated using a stratified train-test split.

Performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## ONNX Conversion and Benchmarking

Trained models are converted into ONNX format to enable standardized model inference and performance comparison.

The benchmarking module evaluates:

- Classification Accuracy
- Mean Inference Latency
- 95th Percentile Latency
- Throughput
- Memory Usage
- Model Size
- Estimated Energy per Inference

The benchmark uses ONNX Runtime for model inference.

Energy consumption is estimated using:

**Energy (Joules) = Power (Watts) × Time (Seconds)**

The project uses an assumed device power value during benchmarking. Therefore, energy values represent estimates rather than direct hardware power measurements.

## Adaptive Model Orchestration

A major component of this project is its adaptive model orchestration mechanism.

Instead of relying on a single model for every inference request, the orchestration framework evaluates model selection strategies under different operating conditions.

The experiments consider:

- Different model performance characteristics
- Confidence-based decisions
- Battery availability
- Energy consumption
- System uptime
- Fault detection performance
- Alert generation and escalation

The orchestration experiments evaluate multiple policies under varying initial battery levels.

The resulting metrics are stored and used for comparative analysis.

## Pareto Analysis

The project incorporates Pareto analysis to examine trade-offs between competing objectives.

The analysis considers:

- Model Accuracy
- Inference Latency
- Estimated Energy Consumption
- Model Size

The Pareto frontier helps identify non-dominated model configurations that offer different balances between predictive performance and computational efficiency.

Generated visualizations include:

- Accuracy vs Energy
- Latency vs Energy

## Interactive Dashboard

The project includes a Streamlit dashboard for exploring the experimental results.

The dashboard provides the following sections:

### 1. Machine Monitoring
- Visualizes multi-channel sensor signals.
- Displays the selected sensor window.
- Shows the corresponding dataset category.
- Presents dataset class distribution.

### 2. Model Benchmark
- Compares ONNX model performance.
- Displays model accuracy and latency.
- Shows estimated energy consumption.
- Compares model sizes.

### 3. Adaptive Orchestration
- Allows selection of orchestration policies.
- Allows exploration of different battery levels.
- Displays uptime, effective accuracy, fault recall, energy consumption, and alert metrics.
- Compares policy performance.

### 4. Pareto Analysis
- Displays Pareto frontier results.
- Visualizes accuracy-energy trade-offs.
- Visualizes latency-energy trade-offs.

The dashboard displays previously generated experimental results rather than launching new training or orchestration experiments.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Model Optimization | ONNX, ONNX Runtime |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Model Serialization | Joblib |
| Statistical Processing | SciPy |

## Project Structure

```text
Energy-Aware-Predictive-Maintenance/
│
├── data/
│   ├── sensor_signals.npz
│   ├── metadata.csv
│   └── extracted_features.csv
│
├── models/
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── 1d_cnn.pth
│   ├── lstm.pth
│   ├── spectrogram_cnn.pth
│   └── onnx/
│       ├── random_forest.onnx
│       ├── xgboost.onnx
│       ├── 1d_cnn.onnx
│       ├── lstm.onnx
│       └── spectrogram_cnn.onnx
│
├── reports/
│   ├── model_comparison.csv
│   ├── deep_learning_comparison.csv
│   ├── accuracy_energy_pareto.png
│   └── latency_energy_pareto.png
│
├── results/
│   ├── onnx_benchmark_results.csv
│   ├── onnx_benchmark_summary.json
│   ├── orchestration_results.csv
│   ├── orchestration_summary.json
│   └── confusion matrices
│
├── generate_dataset.py
├── feature_extraction.py
├── train_models.py
├── train_deep_models.py
├── convert_to_onnx.py
├── benchmark_onnx.py
├── adaptive_orchestration.py
├── orchestration_config.py
├── pareto_analysis.py
├── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Avantika211406/Energy-Aware-Predictive-Maintenance-with-Adaptive-Model-Orchestration-on-AWS.git
```

### 2. Navigate to the Project Directory

```bash
cd Energy-Aware-Predictive-Maintenance-with-Adaptive-Model-Orchestration-on-AWS
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

The repository includes generated datasets, trained models, ONNX models, and experimental results.

To reproduce the workflow from the beginning, execute the following scripts in order.

### Step 1: Generate the Dataset

```bash
python generate_dataset.py
```

### Step 2: Extract Features

```bash
python feature_extraction.py
```

### Step 3: Train Classical Machine Learning Models

```bash
python train_models.py
```

### Step 4: Train Deep Learning Models

```bash
python train_deep_models.py
```

### Step 5: Convert Models to ONNX

```bash
python convert_to_onnx.py
```

### Step 6: Benchmark ONNX Models

```bash
python benchmark_onnx.py
```

### Step 7: Run Adaptive Model Orchestration

```bash
python adaptive_orchestration.py
```

### Step 8: Perform Pareto Analysis

```bash
python pareto_analysis.py
```

### Step 9: Launch the Dashboard

```bash
streamlit run app.py
```

**Note:** The repository already contains generated experimental artifacts. If you only want to explore the dashboard, you do not need to retrain the models or regenerate the experimental results. Run the dashboard directly after installing its dependencies.

## Experimental Results

The project generates experimental outputs covering:

- Classical ML model comparison
- Deep learning model comparison
- Confusion matrices
- ONNX inference benchmarks
- Adaptive orchestration performance
- Battery-dependent orchestration experiments
- Pareto frontier analysis

Detailed results are available in the `reports/` and `results/` directories.

## Limitations

- The sensor dataset is synthetically generated and does not represent actual industrial sensor recordings.
- Energy consumption is estimated using inference latency and assumed device power rather than measured using physical power-monitoring hardware.
- Experimental performance on synthetic data does not establish generalization to real industrial machinery.
- Dashboard orchestration visualizations use previously generated experiment results.

## Future Improvements

- Integration with real industrial sensor datasets.
- Deployment on AWS cloud infrastructure.
- Real-time sensor data ingestion and monitoring.
- Integration with edge computing devices.
- Hardware-based energy measurement.
- Further optimization of adaptive model selection strategies.
- Continuous model monitoring and retraining.

## Author

**Avantika G.**

GitHub: [@Avantika211406](https://github.com/Avantika211406)

## License

This project is available for educational and research purposes. A formal license can be added to define reuse and distribution permissions.
