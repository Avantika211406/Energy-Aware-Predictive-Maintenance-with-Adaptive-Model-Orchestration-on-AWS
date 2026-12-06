import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(BASE_DIR, "results")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

INPUT_FILE = os.path.join(
    RESULTS_DIR,
    "onnx_benchmark_results.csv"
)

PARETO_FILE = os.path.join(
    RESULTS_DIR,
    "pareto_frontier.csv"
)

SUMMARY_FILE = os.path.join(
    RESULTS_DIR,
    "pareto_analysis_summary.json"
)

ACCURACY_ENERGY_PLOT = os.path.join(
    REPORTS_DIR,
    "accuracy_energy_pareto.png"
)

LATENCY_ENERGY_PLOT = os.path.join(
    REPORTS_DIR,
    "latency_energy_pareto.png"
)


def load_benchmark_results():

    if not os.path.exists(INPUT_FILE):

        raise FileNotFoundError(
            f"Benchmark results not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "model",
        "accuracy_percent",
        "mean_latency_ms",
        "estimated_energy_mj_per_inference",
        "model_size_mb"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():

        raise ValueError(
            "Benchmark results contain missing values."
        )

    if not np.isfinite(
        df[required_columns[1:]].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Benchmark results contain invalid numerical values."
        )

    return df


def is_dominated(candidate, other):

    candidate_values = np.array([
        candidate["accuracy_percent"],
        candidate["mean_latency_ms"],
        candidate["estimated_energy_mj_per_inference"],
        candidate["model_size_mb"]
    ], dtype=float)

    other_values = np.array([
        other["accuracy_percent"],
        other["mean_latency_ms"],
        other["estimated_energy_mj_per_inference"],
        other["model_size_mb"]
    ], dtype=float)

    better_or_equal = (
        other_values[0] >= candidate_values[0]
        and other_values[1] <= candidate_values[1]
        and other_values[2] <= candidate_values[2]
        and other_values[3] <= candidate_values[3]
    )

    strictly_better = (
        other_values[0] > candidate_values[0]
        or other_values[1] < candidate_values[1]
        or other_values[2] < candidate_values[2]
        or other_values[3] < candidate_values[3]
    )

    return better_or_equal and strictly_better


def calculate_pareto_frontier(df):

    frontier = []

    for index, candidate in df.iterrows():

        dominated = False

        for other_index, other in df.iterrows():

            if index == other_index:

                continue

            if is_dominated(candidate, other):

                dominated = True

                break

        if not dominated:

            frontier.append(candidate["model"])

    result = df.copy()

    result["pareto_optimal"] = result["model"].isin(frontier)

    result = result.sort_values(
        by="estimated_energy_mj_per_inference"
    )

    return result


def generate_accuracy_energy_plot(df):

    plt.figure(figsize=(10, 7))

    dominated = df[
        df["pareto_optimal"] == False
    ]

    frontier = df[
        df["pareto_optimal"] == True
    ]

    plt.scatter(
        dominated["estimated_energy_mj_per_inference"],
        dominated["accuracy_percent"],
        s=100,
        label="Dominated Models"
    )

    plt.scatter(
        frontier["estimated_energy_mj_per_inference"],
        frontier["accuracy_percent"],
        s=150,
        marker="*",
        label="Pareto Optimal Models"
    )

    for _, row in df.iterrows():

        plt.annotate(
            row["model"],
            (
                row["estimated_energy_mj_per_inference"],
                row["accuracy_percent"]
            ),
            xytext=(7, 7),
            textcoords="offset points"
        )

    plt.xlabel("Estimated Energy (mJ per inference)")

    plt.ylabel("Accuracy (%)")

    plt.title("Accuracy vs Energy - Pareto Frontier")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        ACCURACY_ENERGY_PLOT,
        dpi=300
    )

    plt.close()


def generate_latency_energy_plot(df):

    plt.figure(figsize=(10, 7))

    dominated = df[
        df["pareto_optimal"] == False
    ]

    frontier = df[
        df["pareto_optimal"] == True
    ]

    plt.scatter(
        dominated["mean_latency_ms"],
        dominated["estimated_energy_mj_per_inference"],
        s=100,
        label="Dominated Models"
    )

    plt.scatter(
        frontier["mean_latency_ms"],
        frontier["estimated_energy_mj_per_inference"],
        s=150,
        marker="*",
        label="Pareto Optimal Models"
    )

    for _, row in df.iterrows():

        plt.annotate(
            row["model"],
            (
                row["mean_latency_ms"],
                row["estimated_energy_mj_per_inference"]
            ),
            xytext=(7, 7),
            textcoords="offset points"
        )

    plt.xlabel("Mean Inference Latency (ms)")

    plt.ylabel("Estimated Energy (mJ per inference)")

    plt.title("Latency vs Energy - Pareto Frontier")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        LATENCY_ENERGY_PLOT,
        dpi=300
    )

    plt.close()


def generate_summary(df):

    frontier = df[
        df["pareto_optimal"] == True
    ]

    dominated = df[
        df["pareto_optimal"] == False
    ]

    summary = {

        "analysis_timestamp": datetime.now().isoformat(),

        "total_models": int(len(df)),

        "pareto_optimal_models": frontier[
            "model"
        ].tolist(),

        "dominated_models": dominated[
            "model"
        ].tolist(),

        "optimization_objectives": {

            "accuracy": "maximize",

            "mean_latency_ms": "minimize",

            "estimated_energy_mj_per_inference": "minimize",

            "model_size_mb": "minimize"

        },

        "model_results": df.to_dict(
            orient="records"
        )

    }

    with open(
        SUMMARY_FILE,
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary


def main():

    print("\n")
    print("=" * 65)

    print("ENERGY-AWARE PREDICTIVE MAINTENANCE")

    print("PARETO FRONTIER ANALYSIS")

    print("=" * 65)

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    os.makedirs(
        REPORTS_DIR,
        exist_ok=True
    )

    print("\nLoading ONNX benchmark results...")

    df = load_benchmark_results()

    print("\nBenchmark data loaded successfully.")

    print("\nCalculating Pareto frontier...")

    result = calculate_pareto_frontier(df)

    result.to_csv(
        PARETO_FILE,
        index=False
    )

    print("\nModel Classification")

    for _, row in result.iterrows():

        status = (
            "PARETO OPTIMAL"
            if row["pareto_optimal"]
            else "DOMINATED"
        )

        print(
            f"{row['model']}: {status}"
        )

    print("\nGenerating Pareto visualizations...")

    generate_accuracy_energy_plot(result)

    generate_latency_energy_plot(result)

    print("\nGenerating analysis summary...")

    summary = generate_summary(result)

    print("\n")
    print("=" * 65)

    print("PARETO FRONTIER RESULTS")

    print("=" * 65)

    print(
        result[
            [
                "model",
                "accuracy_percent",
                "mean_latency_ms",
                "estimated_energy_mj_per_inference",
                "model_size_mb",
                "pareto_optimal"
            ]
        ].to_string(index=False)
    )

    print("\nPareto Optimal Models:")

    for model in summary["pareto_optimal_models"]:

        print("-", model)

    print("\nDominated Models:")

    for model in summary["dominated_models"]:

        print("-", model)

    print("\nAnalysis completed successfully.")

    print("\nGenerated files:")

    print(PARETO_FILE)

    print(SUMMARY_FILE)

    print(ACCURACY_ENERGY_PLOT)

    print(LATENCY_ENERGY_PLOT)


if __name__ == "__main__":

    main()