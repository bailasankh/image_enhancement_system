"""Compare gamma, contrast stretching, and equalization on development data."""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.degradation import add_uneven_illumination
from src.enhancement import contrast_stretching, gamma_correction, histogram_equalization
from src.metrics import calculate_psnr, calculate_ssim


METHODS = {
    "Gamma correction": lambda image: gamma_correction(image, gamma=0.6),
    "Contrast stretching": contrast_stretching,
    "Histogram equalization": histogram_equalization,
}


def reduce_contrast(image, factor=0.45):
    centered = (image.astype(np.float32) - 127.5) * factor + 127.5
    return np.clip(centered, 0, 255).astype(np.uint8)


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "Low_Light_Dataset" / "Low_Light_Dataset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "experiments" / "results")
    parser.add_argument("--contrast-factor", type=float, default=0.45)
    parser.add_argument("--illum-strength", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.contrast_factor < 1:
        parser.error("--contrast-factor must be between 0 and 1")
    if not 0 <= args.illum_strength <= 1:
        parser.error("--illum-strength must be between 0 and 1")

    clean_dir = args.dataset_root / "development" / "clean"
    rows = []
    for clean_path in sorted(clean_dir.glob("*.png")):
        reference = load_rgb(clean_path)
        inputs = {
            "Low contrast": reduce_contrast(reference, args.contrast_factor),
            "Uneven illumination": add_uneven_illumination(
                reference, strength=args.illum_strength, seed=args.seed
            ),
        }
        for scenario, degraded in inputs.items():
            for method, function in METHODS.items():
                start = time.perf_counter()
                result = function(degraded)
                elapsed = time.perf_counter() - start
                rows.append({
                    "image": clean_path.name,
                    "split": "development",
                    "scenario": scenario,
                    "method": method,
                    "contrast_factor": args.contrast_factor if scenario == "Low contrast" else "",
                    "illum_strength": args.illum_strength if scenario == "Uneven illumination" else "",
                    "seed": args.seed if scenario == "Uneven illumination" else "",
                    "psnr_db": calculate_psnr(reference, result),
                    "ssim": calculate_ssim(reference, result),
                    "runtime_seconds": elapsed,
                })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail = args.output_dir / "intensity_development_detailed.csv"
    with detail.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for scenario in ("Low contrast", "Uneven illumination"):
        for method in METHODS:
            group = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            summary.append({
                "scenario": scenario,
                "method": method,
                "images": len(group),
                "mean_psnr_db": sum(r["psnr_db"] for r in group) / len(group),
                "mean_ssim": sum(r["ssim"] for r in group) / len(group),
                "mean_runtime_seconds": sum(r["runtime_seconds"] for r in group) / len(group),
            })
    summary_path = args.output_dir / "intensity_development_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(
            f"{row['scenario']} / {row['method']}: n={row['images']}, "
            f"PSNR={row['mean_psnr_db']:.4f} dB, SSIM={row['mean_ssim']:.6f}, "
            f"runtime={row['mean_runtime_seconds']:.6f} s/image"
        )
    print(f"Detailed results: {detail}; summary: {summary_path}")


if __name__ == "__main__":
    main()
