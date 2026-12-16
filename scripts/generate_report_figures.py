"""Create reproducible report figures from the included image dataset."""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.enhancement import gamma_correction, histogram_equalization
from src.pipeline import apply_pipeline
from src.spatial_filters import median_filter


PIPELINE = [
    (median_filter, {"kernel_size": 3}),
    (gamma_correction, {"gamma": 0.6}),
    (histogram_equalization, {}),
]


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path,
        default=PROJECT_ROOT / "Low_Light_Dataset" / "Low_Light_Dataset",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "report" / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = args.dataset_root / "development" / "clean" / "image_001_clean.png"
    degraded_path = args.dataset_root / "development" / "controlled_degradations" / "image_001_uneven_illumination_strength0.8.png"
    clean, degraded = read_rgb(clean_path), read_rgb(degraded_path)
    enhanced = apply_pipeline(degraded, PIPELINE)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, image, title in zip(
        axes, (clean, degraded, enhanced),
        ("Clean reference", "Uneven illumination", "Frozen pipeline output"),
    ):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Development example: image_001")
    fig.tight_layout()
    fig.savefig(args.output_dir / "development_before_after.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, image, title in ((axes[0], degraded, "Degraded input"), (axes[1], enhanced, "Pipeline output")):
        for index, (name, color) in enumerate((("Red", "red"), ("Green", "green"), ("Blue", "blue"))):
            hist = np.bincount(image[:, :, index].ravel(), minlength=256)
            ax.plot(hist, color=color, linewidth=0.9, label=name)
        ax.set_title(title)
        ax.set_xlabel("Intensity (0–255)")
        ax.set_ylabel("Pixel count")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "development_rgb_histograms.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    gray = cv2.cvtColor(degraded, cv2.COLOR_RGB2GRAY)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = 20 * np.log10(np.abs(spectrum) + 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(magnitude, cmap="gray")
    ax.set_title("Centered FFT magnitude spectrum (development input)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output_dir / "development_frequency_spectrum.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    real_path = args.dataset_root / "test" / "real_low_light" / "real_DICM_01.png"
    real_input = read_rgb(real_path)
    real_output = apply_pipeline(real_input, PIPELINE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(real_input)
    axes[0].set_title("Unpaired real low-light test input")
    axes[1].imshow(real_output)
    axes[1].set_title("Frozen pipeline output")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output_dir / "real_low_light_test_visual_only.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Report figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
