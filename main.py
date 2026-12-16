"""Command-line interface for the classical image-processing pipeline."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2

from src.enhancement import (
    contrast_stretching,
    gamma_correction,
    histogram_equalization,
)
from src.frequency_filters import high_pass_filter, low_pass_filter
from src.pipeline import apply_pipeline
from src.spatial_filters import gaussian_filter, mean_filter, median_filter


METHODS = {
    "gamma": gamma_correction,
    "contrast": contrast_stretching,
    "histogram": histogram_equalization,
    "mean": mean_filter,
    "median": median_filter,
    "gaussian": gaussian_filter,
    "lowpass": low_pass_filter,
    "highpass": high_pass_filter,
}


def build_steps(method_names, gamma, kernel_size, cutoff):
    """Map method names, in their supplied order, to pipeline callables."""
    steps = []
    for name in method_names:
        function = METHODS[name]
        if name == "gamma":
            parameters = {"gamma": gamma}
        elif name in {"mean", "median", "gaussian"}:
            parameters = {"kernel_size": kernel_size}
        elif name in {"lowpass", "highpass"}:
            parameters = {"cutoff": cutoff}
        else:
            parameters = {}
        steps.append((function, parameters))
    return steps


def save_rgb_image(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image_bgr):
        raise OSError(f"Could not save image: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Apply classical image-processing steps in the order supplied."
    )
    parser.add_argument("--input", required=True, help="Path to the input image")
    parser.add_argument(
        "--steps", nargs="+", required=True, choices=METHODS,
        help="Ordered steps: gamma contrast histogram mean median gaussian lowpass highpass",
    )
    parser.add_argument("--gamma", type=float, default=0.6, help="Gamma value (> 0)")
    parser.add_argument(
        "--kernel-size", type=int, default=3, choices=(3, 5, 7),
        help="Odd spatial-filter kernel size",
    )
    parser.add_argument("--cutoff", type=float, default=30, help="FFT cutoff radius (> 0)")
    parser.add_argument(
        "--output", default="outputs/cli", help="Parent folder for this run's files"
    )
    args = parser.parse_args(argv)

    if args.gamma <= 0:
        parser.error("--gamma must be greater than zero")
    if args.cutoff <= 0:
        parser.error("--cutoff must be greater than zero")

    input_path = Path(args.input).expanduser()
    if not input_path.is_file():
        parser.error(f"Input image does not exist or is not a file: {input_path}")
    image_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        parser.error(f"Could not decode input image: {input_path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    steps = build_steps(args.steps, args.gamma, args.kernel_size, args.cutoff)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path(args.output).expanduser() / run_id
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
        save_rgb_image(image, output_dir / "00_original.png")

        result = image.copy()
        step_records = []
        for index, (function, parameters) in enumerate(steps, start=1):
            result = function(result, **parameters)
            output_path = output_dir / f"{index:02d}_{function.__name__}.png"
            save_rgb_image(result, output_path)
            step_records.append({
                "order": index,
                "method": function.__name__,
                "parameters": parameters,
                "output": output_path.name,
            })

        save_rgb_image(result, output_dir / "final_result.png")
        metadata = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_image": str(input_path.resolve()),
            "input_size_pixels": {"width": int(image.shape[1]), "height": int(image.shape[0])},
            "color_order": "RGB in memory; PNG files encoded from BGR",
            "steps": step_records,
            "final_output": "final_result.png",
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
    except (OSError, ValueError, cv2.error) as error:
        parser.error(f"Processing failed: {error}")

    print(f"Processing completed. Results: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
