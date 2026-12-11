
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.enhancement import (
    gamma_correction,
    contrast_stretching,
    histogram_equalization
)

from src.spatial_filters import (
    mean_filter,
    median_filter,
    gaussian_filter
)

from src.frequency_filters import low_pass_filter


st.set_page_config(
    page_title="Test Set Evaluation",
    page_icon="🧪",
    layout="wide"
)

st.title("Test Set Evaluation")
st.write(
    "Evaluate enhancement methods using the reserved test dataset."
)


def find_dataset_root():
    project_root = Path(__file__).resolve().parents[1]

    candidates = [
        project_root / "Low_Light_Dataset" / "Low_Light_Dataset",
        project_root / "Low_Light_Dataset",
        project_root / "dataset"
    ]

    for candidate in candidates:
        manifest = candidate / "metadata" / "dataset_manifest.csv"
        if manifest.exists():
            return candidate

    return None


def load_rgb_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def calculate_metrics(reference, processed):
    psnr = peak_signal_noise_ratio(
        reference,
        processed,
        data_range=255
    )

    ssim = structural_similarity(
        reference,
        processed,
        channel_axis=2,
        data_range=255
    )

    return float(psnr), float(ssim)


def get_methods():
    return {
        "Gamma Correction": lambda image: gamma_correction(
            image, gamma=0.5
        ),
        "Contrast Stretching": lambda image: contrast_stretching(
            image
        ),
        "Histogram Equalization": lambda image: histogram_equalization(
            image
        ),
        "Mean Filter": lambda image: mean_filter(
            image, kernel_size=3
        ),
        "Median Filter": lambda image: median_filter(
            image, kernel_size=3
        ),
        "Gaussian Filter": lambda image: gaussian_filter(
            image, kernel_size=3, sigma=0
        ),
        "Low-Pass Filter": lambda image: low_pass_filter(
            image, cutoff=30
        )
    }


dataset_root = find_dataset_root()

if dataset_root is None:
    st.error(
        "Dataset not found. Check the Low_Light_Dataset folder location."
    )
    st.stop()


manifest_path = dataset_root / "metadata" / "dataset_manifest.csv"
manifest = pd.read_csv(manifest_path)

test_data = manifest[
    (manifest["split"] == "test") &
    (manifest["type"] == "controlled_degradation")
].copy()

test_data = test_data.reset_index(drop=True)

st.subheader("Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Test Images", len(test_data))

with col2:
    st.metric("Degradation Types", test_data["degradation"].nunique())

with col3:
    st.metric("Clean References", test_data["paired_with_clean"].nunique())


st.subheader("Select Enhancement Methods")

available_methods = list(get_methods().keys())

selected_methods = st.multiselect(
    "Methods to evaluate",
    available_methods,
    default=available_methods
)

if not selected_methods:
    st.warning("Select at least one enhancement method.")
    st.stop()


st.info(
    "The evaluation uses controlled degraded images and their "
    "corresponding clean reference images."
)


if st.button("Run Test Set Evaluation", type="primary"):

    methods = get_methods()
    results = []
    preview_data = []

    progress = st.progress(0)
    status = st.empty()

    total_tasks = len(test_data) * (len(selected_methods) + 1)
    completed_tasks = 0

    try:
        for _, row in test_data.iterrows():

            degraded_path = dataset_root / row["file"]
            clean_path = dataset_root / row["paired_with_clean"]

            degraded = load_rgb_image(degraded_path)
            clean = load_rgb_image(clean_path)

            if degraded.shape != clean.shape:
                raise ValueError(
                    f"Image dimensions do not match: {row['file']}"
                )

            baseline_psnr, baseline_ssim = calculate_metrics(
                clean, degraded
            )

            results.append({
                "Image": Path(row["file"]).name,
                "Degradation": row["degradation"],
                "Method": "Original Degraded",
                "PSNR": baseline_psnr,
                "SSIM": baseline_ssim,
                "Time (seconds)": 0.0
            })

            completed_tasks += 1
            progress.progress(completed_tasks / total_tasks)

            for method_name in selected_methods:

                start_time = time.perf_counter()

                processed = methods[method_name](degraded)

                elapsed_time = time.perf_counter() - start_time

                psnr, ssim = calculate_metrics(
                    clean, processed
                )

                results.append({
                    "Image": Path(row["file"]).name,
                    "Degradation": row["degradation"],
                    "Method": method_name,
                    "PSNR": psnr,
                    "SSIM": ssim,
                    "Time (seconds)": elapsed_time
                })

                if len(preview_data) < 3:
                    preview_data.append({
                        "name": method_name,
                        "original": degraded,
                        "processed": processed,
                        "reference": clean
                    })

                completed_tasks += 1
                progress.progress(completed_tasks / total_tasks)

        results_df = pd.DataFrame(results)

        st.session_state["test_results"] = results_df
        st.session_state["test_previews"] = preview_data

        status.success("Test Set Evaluation completed successfully!")

    except Exception as error:
        st.error(f"Evaluation failed: {error}")
        st.stop()


if "test_results" in st.session_state:

    results_df = st.session_state["test_results"]

    st.divider()
    st.subheader("Detailed Results")

    st.dataframe(
        results_df.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Average Performance by Method")

    summary = (
        results_df
        .groupby("Method")
        .agg({
            "PSNR": "mean",
            "SSIM": "mean",
            "Time (seconds)": "mean"
        })
        .reset_index()
        .sort_values("PSNR", ascending=False)
    )

    st.dataframe(
        summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Performance by Degradation Type")

    degradation_summary = (
        results_df
        .groupby(["Degradation", "Method"])
        .agg({
            "PSNR": "mean",
            "SSIM": "mean",
            "Time (seconds)": "mean"
        })
        .reset_index()
    )

    st.dataframe(
        degradation_summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("PSNR Comparison")

    psnr_chart = summary.set_index("Method")[["PSNR"]]
    st.bar_chart(psnr_chart)

    st.subheader("SSIM Comparison")

    ssim_chart = summary.set_index("Method")[["SSIM"]]
    st.bar_chart(ssim_chart)

    csv_data = results_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Detailed Results (CSV)",
        data=csv_data,
        file_name="test_set_results.csv",
        mime="text/csv"
    )

    summary_csv = summary.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Summary (CSV)",
        data=summary_csv,
        file_name="test_set_summary.csv",
        mime="text/csv"
    )

    st.divider()
    st.subheader("Visual Examples")

    previews = st.session_state.get("test_previews", [])

    if previews:
        selected_preview = st.selectbox(
            "Select a method",
            list(range(len(previews))),
            format_func=lambda index: previews[index]["name"]
        )

        preview = previews[selected_preview]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                preview["reference"],
                caption="Clean Reference",
                use_container_width=True
            )

        with col2:
            st.image(
                preview["original"],
                caption="Degraded Image",
                use_container_width=True
            )

        with col3:
            st.image(
                preview["processed"],
                caption=preview["name"],
                use_container_width=True
            )
