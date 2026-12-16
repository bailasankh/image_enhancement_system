"""Held-out evaluation of the development-selected, frozen pipeline."""

from datetime import datetime
from pathlib import Path
import json
import time

import cv2
import pandas as pd
import streamlit as st

from src.enhancement import gamma_correction, histogram_equalization
from src.metrics import calculate_psnr, calculate_ssim
from src.pipeline import apply_pipeline
from src.spatial_filters import median_filter


st.set_page_config(page_title="Frozen Pipeline Test Evaluation", page_icon="🧪", layout="wide")
st.title("Held-Out Test Evaluation")

PIPELINE = [
    (median_filter, {"kernel_size": 3}),
    (gamma_correction, {"gamma": 0.6}),
    (histogram_equalization, {}),
]
PIPELINE_DESCRIPTION = "Median filter (3×3) → gamma correction (0.6) → histogram equalization"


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


def load_rgb_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save image: {path}")


dataset_root = find_dataset_root()
if dataset_root is None:
    st.error("Dataset not found. Check the Low_Light_Dataset folder location.")
    st.stop()

manifest = pd.read_csv(dataset_root / "metadata" / "dataset_manifest.csv")
test_clean = manifest[
    (manifest["split"] == "test") & (manifest["type"] == "clean_reference")
]
test_degraded = manifest[
    (manifest["split"] == "test") & (manifest["type"] == "controlled_degradation")
]
test_real = manifest[
    (manifest["split"] == "test") & (manifest["type"] == "real_low_light")
]

st.markdown(f"**Frozen pipeline:** {PIPELINE_DESCRIPTION}")
st.caption(
    "Pipeline order and parameters were selected using development images only. "
    "This page evaluates that fixed choice; it has no method or parameter controls."
)
st.write(
    "Development comparison used 80 paired controlled degradations. Pipelines 1 and 2 "
    "had the same mean PSNR/SSIM to the reported precision. Pipeline 2 was retained as the "
    "preliminary candidate; runtime differences were small and varied between runs."
)
st.write(
    f"Held-out data available: {len(test_clean)} clean references, "
    f"{len(test_degraded)} controlled degraded images, and {len(test_real)} unpaired real low-light images."
)
st.info(
    "PSNR and SSIM are reported only for controlled degradations with paired clean references. "
    "Real low-light images are shown for visual review and receive no fabricated reference metrics."
)

if st.button("Run Frozen Pipeline on Test Set", type="primary"):
    run_folder = Path("outputs") / "test_set_evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    controlled_rows = []
    real_rows = []
    previews = []
    progress = st.progress(0.0)
    total = len(test_degraded) + len(test_real)
    try:
        for index, (_, row) in enumerate(test_degraded.iterrows(), start=1):
            degraded = load_rgb_image(dataset_root / row["file"])
            clean = load_rgb_image(dataset_root / row["paired_with_clean"])
            if clean.shape != degraded.shape:
                raise ValueError(f"Image dimensions do not match for {row['file']}")
            start = time.perf_counter()
            processed = apply_pipeline(degraded, PIPELINE)
            elapsed = time.perf_counter() - start
            output_name = Path(row["file"]).stem + "_frozen_pipeline.png"
            save_rgb_image(processed, run_folder / "controlled" / output_name)
            controlled_rows.append({
                "Image": Path(row["file"]).name,
                "Degradation": row["degradation"],
                "PSNR (dB)": calculate_psnr(clean, processed),
                "SSIM": calculate_ssim(clean, processed),
                "Runtime (seconds)": elapsed,
                "Output": str(Path("controlled") / output_name),
            })
            if len(previews) < 4:
                previews.append((Path(row["file"]).name, clean, degraded, processed))
            progress.progress(index / total)

        for index, (_, row) in enumerate(test_real.iterrows(), start=1):
            source = load_rgb_image(dataset_root / row["file"])
            start = time.perf_counter()
            processed = apply_pipeline(source, PIPELINE)
            elapsed = time.perf_counter() - start
            output_name = Path(row["file"]).stem + "_frozen_pipeline.png"
            save_rgb_image(processed, run_folder / "real_low_light" / output_name)
            real_rows.append({
                "Image": Path(row["file"]).name,
                "Runtime (seconds)": elapsed,
                "Output": str(Path("real_low_light") / output_name),
            })
            if len(previews) < 7:
                previews.append((Path(row["file"]).name, None, source, processed))
            progress.progress((len(test_degraded) + index) / total)

        controlled_df = pd.DataFrame(controlled_rows)
        real_df = pd.DataFrame(real_rows)
        controlled_df.to_csv(run_folder / "controlled_metrics.csv", index=False)
        real_df.to_csv(run_folder / "real_low_light_runtime.csv", index=False)
        metadata = {
            "evaluation": "frozen_pipeline_test_set",
            "pipeline": [
                {"method": fn.__name__, "parameters": params} for fn, params in PIPELINE
            ],
            "selection_split": "development",
            "evaluation_split": "test",
            "controlled_pairs": len(controlled_rows),
            "real_low_light_images_without_reference": len(real_rows),
            "outputs_directory": str(run_folder),
        }
        (run_folder / "evaluation_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        st.session_state["frozen_eval"] = (controlled_df, real_df, previews, str(run_folder))
    except Exception as error:
        st.error(f"Evaluation failed: {error}")
        st.stop()

if "frozen_eval" in st.session_state:
    controlled_df, real_df, previews, run_folder = st.session_state["frozen_eval"]
    st.success(f"Evaluation outputs saved in {run_folder}")
    st.subheader("Controlled Test Degradations")
    st.dataframe(controlled_df.round(4), width="stretch", hide_index=True)
    summary = controlled_df.groupby("Degradation").agg(
        Images=("Image", "count"),
        **{"Mean PSNR (dB)": ("PSNR (dB)", "mean"), "Mean SSIM": ("SSIM", "mean"), "Mean runtime (s)": ("Runtime (seconds)", "mean")},
    ).reset_index()
    st.dataframe(summary.round(4), width="stretch", hide_index=True)
    st.download_button(
        "Download controlled test metrics",
        controlled_df.to_csv(index=False).encode("utf-8"),
        "frozen_pipeline_test_metrics.csv", "text/csv",
    )
    st.subheader("Unpaired Real Low-Light Images")
    st.dataframe(real_df.round(4), width="stretch", hide_index=True)
    st.caption("These images have no clean reference in the dataset, so only runtime and visual examples are reported.")
    selected = st.selectbox("Visual example", list(range(len(previews))), format_func=lambda i: previews[i][0])
    name, reference, source, processed = previews[selected]
    columns = st.columns(3 if reference is not None else 2)
    if reference is not None:
        columns[0].image(reference, caption="Clean reference", width="stretch")
        columns[1].image(source, caption="Degraded input", width="stretch")
        columns[2].image(processed, caption="Frozen pipeline", width="stretch")
    else:
        columns[0].image(source, caption="Real low-light input", width="stretch")
        columns[1].image(processed, caption="Frozen pipeline", width="stretch")
