"""Compare NumPy implementations with OpenCV on a development image."""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.enhancement import histogram_equalization
from src.from_scratch import gaussian_convolution_from_scratch, histogram_equalization_from_scratch
from src.metrics import calculate_psnr, calculate_ssim


def gaussian_opencv(image):
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def average_time(function, image, repetitions):
    timings = []
    result = None
    for _ in range(repetitions):
        start = time.perf_counter()
        result = function(image)
        timings.append(time.perf_counter() - start)
    return result, sum(timings) / len(timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=PROJECT_ROOT / "Low_Light_Dataset" / "Low_Light_Dataset" / "development" / "clean" / "image_001_clean.png",
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "scratch_vs_opencv.csv",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if bgr is None:
        parser.error(f"Could not read input: {args.input}")
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    experiments = [
        ("Histogram equalization", histogram_equalization_from_scratch, histogram_equalization),
        ("Gaussian convolution", gaussian_convolution_from_scratch, gaussian_opencv),
    ]
    rows = []
    for name, scratch, opencv in experiments:
        scratch_result, scratch_seconds = average_time(scratch, image, args.repetitions)
        opencv_result, opencv_seconds = average_time(opencv, image, args.repetitions)
        rows.append({
            "image": args.input.name,
            "split": "development",
            "algorithm": name,
            "repetitions": args.repetitions,
            "numpy_mean_seconds": scratch_seconds,
            "opencv_mean_seconds": opencv_seconds,
            "output_psnr_db": calculate_psnr(opencv_result, scratch_result),
            "output_ssim": calculate_ssim(opencv_result, scratch_result),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['algorithm']}: NumPy={row['numpy_mean_seconds']:.6f}s, "
            f"OpenCV={row['opencv_mean_seconds']:.6f}s, "
            f"output agreement PSNR={row['output_psnr_db']:.4f}dB, SSIM={row['output_ssim']:.6f}"
        )
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
