"""Evaluate the frozen pipeline on held-out test pairs; never tune here."""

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


PIPELINE = [
    (median_filter, {"kernel_size": 3}),
    (gamma_correction, {"gamma": 0.6}),
    (histogram_equalization, {}),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path,
        default=PROJECT_ROOT / "Low_Light_Dataset" / "Low_Light_Dataset",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "frozen_pipeline_test.csv",
    )
    args = parser.parse_args()
    manifest = args.dataset_root / "metadata" / "dataset_manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8", newline="")))
    rows = [r for r in rows if r["split"] == "test" and r["type"] == "controlled_degradation"]
    if not rows:
        parser.error("No test controlled degradations found in the manifest")

    results = []
    for row in rows:
        source_path = args.dataset_root / row["file"]
        reference_path = args.dataset_root / row["paired_with_clean"]
        source_bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        reference_bgr = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
        if source_bgr is None or reference_bgr is None:
            parser.error(f"Could not read clean/degraded pair for {row['file']}")
        source = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
        reference = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
        if source.shape != reference.shape:
            parser.error(f"Dimension mismatch for {row['file']}")
        start = time.perf_counter()
        output = apply_pipeline(source, PIPELINE)
        elapsed = time.perf_counter() - start
        results.append({
            "image": Path(row["file"]).name,
            "degradation": row["degradation"],
            "psnr_db": calculate_psnr(reference, output),
            "ssim": calculate_ssim(reference, output),
            "runtime_seconds": elapsed,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Frozen pipeline evaluated on {len(results)} held-out pairs: {args.output}")
    for degradation in sorted({r["degradation"] for r in results}):
        group = [r for r in results if r["degradation"] == degradation]
        print(
            f"{degradation}: n={len(group)}, "
            f"PSNR={sum(r['psnr_db'] for r in group)/len(group):.4f} dB, "
            f"SSIM={sum(r['ssim'] for r in group)/len(group):.6f}, "
            f"runtime={sum(r['runtime_seconds'] for r in group)/len(group):.6f} s/image"
        )
    print("Do not change the frozen settings based on this test evaluation.")


if __name__ == "__main__":
    main()
