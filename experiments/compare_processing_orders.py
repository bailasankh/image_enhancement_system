"""Compare three fixed processing orders using development images only."""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.enhancement import gamma_correction, histogram_equalization
from src.metrics import calculate_psnr, calculate_ssim
from src.pipeline import apply_pipeline
from src.spatial_filters import median_filter


PIPELINES = {
    "Pipeline 1": [
        (gamma_correction, {"gamma": 0.6}),
        (median_filter, {"kernel_size": 3}),
        (histogram_equalization, {}),
    ],
    "Pipeline 2": [
        (median_filter, {"kernel_size": 3}),
        (gamma_correction, {"gamma": 0.6}),
        (histogram_equalization, {}),
    ],
    "Pipeline 3": [
        (histogram_equalization, {}),
        (gamma_correction, {"gamma": 0.6}),
        (median_filter, {"kernel_size": 3}),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path,
        default=PROJECT_ROOT / "Low_Light_Dataset" / "Low_Light_Dataset",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "experiments" / "results",
    )
    args = parser.parse_args()
    manifest = args.dataset_root / "metadata" / "dataset_manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8", newline="")))
    rows = [r for r in rows if r["split"] == "development" and r["type"] == "controlled_degradation"]
    if not rows:
        parser.error("No development controlled degradations found in the manifest")

    results = []
    for row in rows:
        degraded_path = args.dataset_root / row["file"]
        clean_path = args.dataset_root / row["paired_with_clean"]
        degraded_bgr = cv2.imread(str(degraded_path), cv2.IMREAD_COLOR)
        clean_bgr = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
        if degraded_bgr is None or clean_bgr is None:
            parser.error(f"Could not read clean/degraded pair for {row['file']}")
        degraded = cv2.cvtColor(degraded_bgr, cv2.COLOR_BGR2RGB)
        clean = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        if clean.shape != degraded.shape:
            parser.error(f"Dimension mismatch for {row['file']}")
        for name, steps in PIPELINES.items():
            start = time.perf_counter()
            output = apply_pipeline(degraded, steps)
            elapsed = time.perf_counter() - start
            results.append({
                "image": Path(row["file"]).name,
                "degradation": row["degradation"],
                "pipeline": name,
                "psnr_db": calculate_psnr(clean, output),
                "ssim": calculate_ssim(clean, output),
                "runtime_seconds": elapsed,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "development_pipeline_comparison.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    summary = []
    for name in PIPELINES:
        group = [r for r in results if r["pipeline"] == name]
        summary.append({
            "pipeline": name,
            "images": len(group),
            "mean_psnr_db": sum(r["psnr_db"] for r in group) / len(group),
            "mean_ssim": sum(r["ssim"] for r in group) / len(group),
            "mean_runtime_seconds": sum(r["runtime_seconds"] for r in group) / len(group),
        })
    summary_path = args.output_dir / "development_pipeline_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Evaluated {len(rows)} development pairs; outputs: {detail_path}, {summary_path}")
    for row in summary:
        print(
            f"{row['pipeline']}: n={row['images']}, PSNR={row['mean_psnr_db']:.4f} dB, "
            f"SSIM={row['mean_ssim']:.6f}, runtime={row['mean_runtime_seconds']:.6f} s/image"
        )


if __name__ == "__main__":
    main()
