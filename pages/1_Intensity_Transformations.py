"""Compare classical intensity methods under low contrast and uneven light."""

from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis import plot_histogram
from src.degradation import add_uneven_illumination
from src.enhancement import contrast_stretching, gamma_correction, histogram_equalization
from src.metrics import calculate_psnr, calculate_ssim, measure_execution_time


st.set_page_config(page_title="Intensity Transformation Comparison", page_icon="🌗", layout="wide")
st.title("Intensity Transformations under Low Contrast and Uneven Illumination")
st.write(
    "Compare gamma correction, contrast stretching, and histogram equalization. "
    "Use development images for method and parameter decisions; do not tune on the held-out test set."
)


def find_dataset_root():
    project_root = Path(__file__).resolve().parents[1]
    for candidate in (
        project_root / "Low_Light_Dataset" / "Low_Light_Dataset",
        project_root / "Low_Light_Dataset",
        project_root / "dataset",
    ):
        if (candidate / "metadata" / "dataset_manifest.csv").is_file():
            return candidate
    return None


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save image: {path}")


def make_low_contrast(image, factor):
    adjusted = (image.astype(np.float32) - 127.5) * factor + 127.5
    return np.clip(adjusted, 0, 255).astype(np.uint8)


dataset_root = find_dataset_root()
source_mode = st.radio("Input source", ["Development clean image", "Upload image"], horizontal=True)
reference = None
source_description = "uploaded image"

if source_mode == "Development clean image":
    if dataset_root is None:
        st.error("Development dataset not found.")
        st.stop()
    manifest = pd.read_csv(dataset_root / "metadata" / "dataset_manifest.csv")
    clean_rows = manifest[(manifest["split"] == "development") & (manifest["type"] == "clean_reference")]
    names = clean_rows["file"].tolist()
    selected_file = st.selectbox("Development image", names)
    reference = load_rgb(dataset_root / selected_file)
    image = reference.copy()
    source_description = selected_file
else:
    uploaded = st.file_uploader("Upload a clean or low-contrast image", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        st.info("Upload an image to continue.")
        st.stop()
    raw = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Could not decode the uploaded image.")
        st.stop()
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    source_description = uploaded.name
    reference_upload = st.file_uploader("Optional clean reference", type=["png", "jpg", "jpeg"], key="intensity_reference")
    if reference_upload is not None:
        reference_bgr = cv2.imdecode(np.frombuffer(reference_upload.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if reference_bgr is not None:
            reference = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)

scenario = st.selectbox("Controlled input condition", ["Low contrast", "Uneven illumination"])
if scenario == "Low contrast":
    contrast_factor = st.slider("Contrast factor (lower values reduce contrast more)", 0.20, 0.80, 0.45, 0.05)
    seed = None
else:
    illumination_strength = st.slider("Illumination strength", 0.0, 1.0, 0.8, 0.05)
    seed = int(st.number_input("Illumination seed", min_value=0, max_value=2147483647, value=42, step=1))

gamma = st.slider("Gamma value", 0.1, 1.5, 0.6, 0.1)
methods = {
    "Gamma correction": (gamma_correction, {"gamma": gamma}),
    "Contrast stretching": (contrast_stretching, {}),
    "Histogram equalization": (histogram_equalization, {}),
}

if st.button("Run intensity comparison", type="primary"):
    if scenario == "Low contrast":
        degraded = make_low_contrast(image, contrast_factor)
        scenario_parameters = {"contrast_factor": contrast_factor}
    else:
        degraded = add_uneven_illumination(image, strength=illumination_strength, seed=seed)
        scenario_parameters = {"illumination_strength": illumination_strength, "seed": seed}

    run_folder = Path("outputs") / "intensity_comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    save_rgb(degraded, run_folder / "degraded_input.png")
    if reference is not None and reference.shape == image.shape:
        save_rgb(reference, run_folder / "clean_reference.png")

    rows = []
    outputs = []
    for method_name, (function, parameters) in methods.items():
        output, elapsed = measure_execution_time(function, degraded, **parameters)
        output_path = run_folder / f"{method_name.lower().replace(' ', '_')}.png"
        save_rgb(output, output_path)
        row = {
            "Scenario": scenario,
            "Method": method_name,
            "Parameters": json.dumps(parameters),
            "Runtime (seconds)": elapsed,
            "Output": output_path.name,
        }
        if reference is not None and reference.shape == output.shape:
            row["PSNR (dB)"] = calculate_psnr(reference, output)
            row["SSIM"] = calculate_ssim(reference, output)
        rows.append(row)
        outputs.append((method_name, output, elapsed))

    results = pd.DataFrame(rows)
    results.to_csv(run_folder / "comparison.csv", index=False)
    metadata = {
        "experiment": "intensity_methods_low_contrast_and_uneven_illumination",
        "source": source_description,
        "split": "development" if source_mode == "Development clean image" else "user_upload",
        "scenario": scenario,
        "scenario_parameters": scenario_parameters,
        "methods": [{"name": name, "parameters": params} for name, (_, params) in methods.items()],
        "reference_metrics_available": bool(reference is not None and reference.shape == image.shape),
    }
    (run_folder / "experiment_details.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    st.success(f"Images, comparison.csv, and metadata saved to {run_folder}")

    st.subheader("Input and enhancement results")
    columns = st.columns(4)
    columns[0].image(degraded, caption=f"{scenario} input", width="stretch")
    for column, (method_name, output, elapsed) in zip(columns[1:], outputs):
        column.image(output, caption=method_name, width="stretch")
        column.metric("Runtime", f"{elapsed:.5f} s")
        if reference is not None and reference.shape == output.shape:
            column.metric("PSNR", f"{calculate_psnr(reference, output):.2f} dB")
            column.metric("SSIM", f"{calculate_ssim(reference, output):.4f}")

    st.subheader("RGB histograms")
    histogram_columns = st.columns(4)
    for column, (name, current) in zip(histogram_columns, [("Input", degraded)] + [(name, out) for name, out, _ in outputs]):
        column.markdown(f"**{name}**")
        figure = plot_histogram(current)
        column.pyplot(figure)
        import matplotlib.pyplot as plt
        plt.close(figure)

    st.subheader("Comparison table")
    st.dataframe(results.round(5), width="stretch", hide_index=True)
    st.download_button("Download comparison CSV", results.to_csv(index=False).encode("utf-8"), "intensity_comparison.csv", "text/csv")
    st.info(
        "An enhancement can worsen an image: gamma may brighten noise, global contrast stretching may amplify a narrow noisy range, "
        "and histogram equalization may over-expand shadows or clip bright regions. Inspect the output and metrics together."
    )
