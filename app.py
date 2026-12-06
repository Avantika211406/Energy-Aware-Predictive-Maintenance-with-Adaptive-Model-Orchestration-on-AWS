from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(
    page_title="Energy-Aware Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)


st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #eaf1ff;
}

[data-testid="stMetric"] {
    background-color: #142238;
    border: 1px solid #30445f;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    background-color: #101b2c;
}

h1, h2, h3 {
    color: #eaf1ff;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_sensor_data():
    data = np.load(DATA_DIR / "sensor_signals.npz")
    return data["signals"], data["labels"]


def show_metric(row, column, label, suffix=""):
    value = row[column]
    st.metric(label, f"{value:.2f}{suffix}")


benchmark_file = RESULTS_DIR / "onnx_benchmark_results.csv"
orchestration_file = RESULTS_DIR / "orchestration_summary(2).csv"
pareto_file = RESULTS_DIR / "pareto_frontier.csv"

required_files = [
    benchmark_file,
    orchestration_file,
    pareto_file,
    DATA_DIR / "sensor_signals.npz"
]

missing_files = [str(f.relative_to(ROOT)) for f in required_files if not f.exists()]

if missing_files:
    st.error("Some required project files are missing:")
    for file in missing_files:
        st.write(f"- {file}")
    st.stop()


benchmark = load_csv(benchmark_file)
orchestration = load_csv(orchestration_file)
pareto = load_csv(pareto_file)


st.sidebar.title("⚙️ Predictive Maintenance")

page = st.sidebar.radio(
    "Dashboard Navigation",
    [
        "Overview",
        "Machine Monitoring",
        "Model Benchmark",
        "Adaptive Orchestration",
        "Pareto Analysis"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Energy-Aware Predictive Maintenance")
st.sidebar.caption("AWS MLOps Project")


st.title("⚙️ Energy-Aware Predictive Maintenance")

st.caption(
    "Adaptive Model Orchestration for Energy-Efficient Machine Monitoring"
)


if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Sensor Windows", "2,000")
    col2.metric("Fault Categories", "4")
    col3.metric("Trained Models", "5")
    col4.metric("Orchestration Runs", "240")

    st.markdown("---")

    st.subheader("System Description")

    st.write("""
    This project implements an energy-aware predictive maintenance system
    for rotating machinery.

    The system uses three sensor channels:

    - Acceleration X (acc_x)
    - Acceleration Y (acc_y)
    - Microphone (mic)

    Five machine learning and deep learning models are used to identify
    machine operating conditions.

    An adaptive orchestration mechanism selects models based on battery
    availability and inference requirements.
    """)

    st.subheader("Fault Categories")

    c1, c2, c3, c4 = st.columns(4)

    c1.info("Normal")
    c2.warning("Imbalance")
    c3.error("Misalignment")
    c4.success("Looseness")

    st.subheader("Model Benchmark Summary")

    st.dataframe(
        benchmark,
        use_container_width=True,
        hide_index=True
    )

    st.info("""
    Important: The current dataset is synthetically generated.
    Its high classification accuracy should not be interpreted as
    demonstrated real-world generalization.
    Energy consumption is estimated using inference latency and
    assumed device power.
    """)


elif page == "Machine Monitoring":

    st.header("Machine Sensor Monitoring")

    signals, labels = load_sensor_data()

    sample_number = st.slider(
        "Select Sensor Window",
        min_value=0,
        max_value=len(signals) - 1,
        value=0
    )

    selected_label = labels[sample_number]

    if isinstance(selected_label, bytes):
        selected_label = selected_label.decode()

    st.success(f"Detected Dataset Category: {selected_label}")

    channel_names = ["acc_x", "acc_y", "mic"]

    columns = st.columns(3)

    for index, column in enumerate(columns):

        with column:

            figure = go.Figure()

            figure.add_trace(
                go.Scatter(
                    y=signals[sample_number, index],
                    mode="lines",
                    name=channel_names[index]
                )
            )

            figure.update_layout(
                title=channel_names[index],
                xaxis_title="Sample Index",
                yaxis_title="Amplitude",
                height=320
            )

            st.plotly_chart(
                figure,
                use_container_width=True
            )

    st.markdown("---")

    st.subheader("Dataset Class Distribution")

    decoded_labels = [
        label.decode() if isinstance(label, bytes) else str(label)
        for label in labels
    ]

    distribution = (
        pd.Series(decoded_labels)
        .value_counts()
        .rename_axis("Fault Category")
        .reset_index(name="Number of Windows")
    )

    figure = px.bar(
        distribution,
        x="Fault Category",
        y="Number of Windows",
        color="Fault Category",
        title="Sensor Dataset Distribution"
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )


elif page == "Model Benchmark":

    st.header("ONNX Model Performance")

    fastest_model = benchmark.loc[
        benchmark["mean_latency_ms"].idxmin()
    ]

    smallest_model = benchmark.loc[
        benchmark["model_size_mb"].idxmin()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Accuracy",
        f'{benchmark["accuracy_percent"].max():.2f}%'
    )

    col2.metric(
        "Fastest Model",
        str(fastest_model["model"]),
        f'{fastest_model["mean_latency_ms"]:.4f} ms'
    )

    col3.metric(
        "Smallest Model",
        str(smallest_model["model"]),
        f'{smallest_model["model_size_mb"]:.4f} MB'
    )

    st.markdown("---")

    st.subheader("Complete Benchmark Results")

    st.dataframe(
        benchmark,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Inference Latency Comparison")

    figure = px.bar(
        benchmark,
        x="model",
        y="mean_latency_ms",
        color="model",
        title="Mean Inference Latency"
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    st.subheader("Estimated Energy Consumption")

    figure = px.bar(
        benchmark,
        x="model",
        y="estimated_energy_mj_per_inference",
        color="model",
        title="Estimated Energy Per Inference"
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    st.caption(
        "Energy values are estimates, not direct physical measurements."
    )


elif page == "Adaptive Orchestration":

    st.header("Adaptive Model Orchestration")

    st.write("""
    Explore how different orchestration policies perform under
    different initial battery levels.
    """)

    available_policies = sorted(
        orchestration["policy"].unique()
    )

    selected_policy = st.selectbox(
        "Select Orchestration Policy",
        available_policies,
        index=(
            available_policies.index("cascade")
            if "cascade" in available_policies
            else 0
        )
    )

    battery_levels = sorted(
        orchestration["battery_level"].unique()
    )

    selected_battery = st.select_slider(
        "Select Initial Battery Level",
        options=battery_levels,
        value=(
            0.25
            if 0.25 in battery_levels
            else battery_levels[0]
        )
    )

    selected_result = orchestration[
        (orchestration["policy"] == selected_policy)
        &
        (orchestration["battery_level"] == selected_battery)
    ]

    if selected_result.empty:

        st.warning("No experiment result found for this selection.")

    else:

        result = selected_result.iloc[0]

        st.subheader("Mission Performance")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Uptime",
            f'{result["uptime_percent"]:.2f}%'
        )

        col2.metric(
            "Effective Accuracy",
            f'{result["effective_accuracy_percent"]:.2f}%'
        )

        col3.metric(
            "Fault Recall",
            f'{result["fault_recall_percent"]:.2f}%'
        )

        col4.metric(
            "Energy Consumed",
            f'{result["total_energy_j"]:.3f} J'
        )

        col5, col6, col7 = st.columns(3)

        col5.metric(
            "False Alarm Rate",
            f'{result["false_alarm_rate_percent"]:.2f}%'
        )

        col6.metric(
            "Escalations",
            f'{result["escalation_count"]:.1f}'
        )

        col7.metric(
            "Alerts",
            f'{result["alert_count"]:.1f}'
        )

        st.progress(
            min(
                max(float(result["uptime_percent"]) / 100, 0),
                1
            ),
            text="Monitored Uptime"
        )

    st.markdown("---")

    st.subheader("Policy Comparison")

    comparison = orchestration[
        orchestration["battery_level"] == selected_battery
    ]

    figure = px.bar(
        comparison,
        x="policy",
        y="effective_accuracy_percent",
        color="policy",
        title="Effective Accuracy by Policy"
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    figure = px.bar(
        comparison,
        x="policy",
        y="total_energy_j",
        color="policy",
        title="Energy Consumption by Policy"
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    st.info("""
    These values are loaded from your completed orchestration experiments.
    Selecting a policy or battery level changes the displayed experiment
    results; it does not launch a new simulation.
    """)


elif page == "Pareto Analysis":

    st.header("Pareto Analysis")

    st.write("""
    Pareto analysis evaluates the trade-off between model accuracy,
    inference latency, estimated energy consumption and model size.
    """)

    st.subheader("Pareto Frontier Results")

    st.dataframe(
        pareto,
        use_container_width=True,
        hide_index=True
    )

    pareto_image = REPORTS_DIR / "accuracy_energy_pareto.png"

    if pareto_image.exists():

        st.subheader("Accuracy vs Energy")

        st.image(
            str(pareto_image),
            use_container_width=True
        )

    latency_image = REPORTS_DIR / "latency_energy_pareto.png"

    if latency_image.exists():

        st.subheader("Latency vs Energy")

        st.image(
            str(latency_image),
            use_container_width=True
        )

    st.caption(
        "The Pareto frontier identifies models that offer non-dominated "
        "trade-offs across the selected performance objectives."
    )


st.markdown("---")

st.caption(
    "Energy-Aware Predictive Maintenance | Adaptive Model Orchestration"
)