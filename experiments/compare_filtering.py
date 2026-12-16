"""Compare spatial kernel sizes and FFT cutoffs on two development noise types."""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.frequency_filters import low_pass_filter
from src.metrics import calculate_psnr, calculate_ssim
from src.spatial_filters import gaussian_filter, mean_filter, median_filter


SPATIAL = {"Mean": mean_filter, "Median": median_filter, "Gaussian": gaussian_filter}
KERNELS = (3, 5, 7)
CUTOFFS = (10, 30, 50)
NOISE_FILES = {
    "Gaussian noise": "gaussian_noise_sigma25",
    "Salt-and-pepper": "salt_pepper_amount0.05",
}


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "Low_Light_Dataset" / "Low_Light_Dataset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "experiments" / "results")
    args = parser.parse_args()
    manifest = list(csv.DictReader((args.dataset_root / "metadata" / "dataset_manifest.csv").open(encoding="utf-8", newline="")))
    pairs = [r for r in manifest if r["split"] == "development" and r["type"] == "controlled_degradation"]
    rows = []
    for row in pairs:
        if row["degradation"] not in ("gaussian_noise", "salt_pepper"):
            continue
        noise_type = "Gaussian noise" if row["degradation"] == "gaussian_noise" else "Salt-and-pepper"
        source = read_rgb(args.dataset_root / row["file"])
        reference = read_rgb(args.dataset_root / row["paired_with_clean"])
        experiments = []
        for method, function in SPATIAL.items():
            for kernel in KERNELS:
                experiments.append((f"{method} {kernel}x{kernel}", "spatial", function, {"kernel_size": kernel}))
        for cutoff in CUTOFFS:
            experiments.append((f"Low-pass cutoff {cutoff}", "frequency", low_pass_filter, {"cutoff": cutoff}))
        for name, domain, function, parameters in experiments:
            start = time.perf_counter()
            result = function(source, **parameters)
            elapsed = time.perf_counter() - start
            rows.append({
                "image": Path(row["file"]).name,
                "noise_type": noise_type,
                "method": name,
                "domain": domain,
                "kernel_size": parameters.get("kernel_size", ""),
                "cutoff": parameters.get("cutoff", ""),
                "psnr_db": calculate_psnr(reference, result),
                "ssim": calculate_ssim(reference, result),
                "runtime_seconds": elapsed,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail = args.output_dir / "filtering_development_detailed.csv"
    with detail.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for noise_type in NOISE_FILES:
        for method in [f"{name} {kernel}x{kernel}" for name in SPATIAL for kernel in KERNELS] + [f"Low-pass cutoff {cutoff}" for cutoff in CUTOFFS]:
            group = [r for r in rows if r["noise_type"] == noise_type and r["method"] == method]
            summary.append({
                "noise_type": noise_type,
                "method": method,
                "images": len(group),
                "mean_psnr_db": sum(r["psnr_db"] for r in group) / len(group),
                "mean_ssim": sum(r["ssim"] for r in group) / len(group),
                "mean_runtime_seconds": sum(r["runtime_seconds"] for r in group) / len(group),
            })
    summary_path = args.output_dir / "filtering_development_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for noise_type in NOISE_FILES:
        print(f"\n{noise_type}")
        for row in [r for r in summary if r["noise_type"] == noise_type]:
            print(
                f"{row['method']}: PSNR={row['mean_psnr_db']:.4f} dB, "
                f"SSIM={row['mean_ssim']:.6f}, runtime={row['mean_runtime_seconds']:.6f} s/image"
            )
    print(f"Detailed results: {detail}; summary: {summary_path}")


if __name__ == "__main__":
    main()
