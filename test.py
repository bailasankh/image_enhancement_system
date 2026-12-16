"""Dependency-free smoke checks for the main classical DIP operations."""

import numpy as np

from src.analysis import get_neighbors
from src.degradation import add_gaussian_noise, add_salt_pepper_noise
from src.enhancement import gamma_correction, histogram_equalization
from src.frequency_filters import high_pass_filter, low_pass_filter
from src.from_scratch import gaussian_convolution_from_scratch
from src.metrics import calculate_psnr, calculate_ssim
from src.spatial_filters import gaussian_filter, mean_filter, median_filter


def run_checks():
    image = np.zeros((16, 18, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(18, dtype=np.uint8)[None, :] * 12
    image[:, :, 1] = np.arange(16, dtype=np.uint8)[:, None] * 14
    image[4:12, 5:14, 2] = 220

    for result in (
        gamma_correction(image, 0.7),
        histogram_equalization(image),
        mean_filter(image, 3),
        median_filter(image, 5),
        gaussian_filter(image, 7),
        gaussian_convolution_from_scratch(image),
        low_pass_filter(image, 8),
        high_pass_filter(image, 8),
    ):
        assert result.shape == image.shape and result.dtype == np.uint8

    assert len(get_neighbors(image, 0, 0, 4)) == 2
    assert len(get_neighbors(image, 0, 0, 8)) == 3
    assert np.array_equal(
        add_gaussian_noise(image, sigma=10, seed=42),
        add_gaussian_noise(image, sigma=10, seed=42),
    )
    assert np.array_equal(
        add_salt_pepper_noise(image, amount=0.1, seed=42),
        add_salt_pepper_noise(image, amount=0.1, seed=42),
    )
    assert np.isinf(calculate_psnr(image, image.copy()))
    assert abs(calculate_ssim(image, image.copy()) - 1.0) < 1e-6

    for operation in (
        lambda: gamma_correction(image, 0),
        lambda: mean_filter(image, 4),
        lambda: median_filter(image, 1),
        lambda: high_pass_filter(image, 0),
        lambda: add_salt_pepper_noise(image, amount=1.1),
        lambda: get_neighbors(image, -1, 0, 4),
    ):
        try:
            operation()
        except ValueError:
            continue
        raise AssertionError("Invalid parameters should raise ValueError")

    print("All image-processing smoke checks passed.")


if __name__ == "__main__":
    run_checks()
