#seven
import numpy as np


def create_frequency_mask(shape, cutoff, filter_type="low"):
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape must contain positive image height and width")
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be a finite number greater than zero")
    height, width = shape

    center_y = height // 2
    center_x = width // 2

    y, x = np.ogrid[:height, :width]

    distance = np.sqrt(
        (y - center_y) ** 2 + (x - center_x) ** 2
    )

    if filter_type == "low":
        mask = distance <= cutoff

    elif filter_type == "high":
        mask = distance > cutoff

    else:
        raise ValueError("Filter type must be low or high")

    return mask.astype(np.float32)


def frequency_filter(image, cutoff=30, filter_type="low"):
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("frequency_filter expects an RGB image with 3 channels")
    image = image.astype(np.float32)

    height, width = image.shape[:2]

    mask = create_frequency_mask(
        (height, width),
        cutoff,
        filter_type
    )

    output = np.zeros_like(image)

    for channel in range(3):
        # Fourier Transform
        fft_image = np.fft.fft2(image[:, :, channel])

        # Move low frequencies to the center
        shifted = np.fft.fftshift(fft_image)

        # Apply frequency mask
        filtered = shifted * mask

        # Move frequencies back
        unshifted = np.fft.ifftshift(filtered)

        # Inverse Fourier Transform
        restored = np.fft.ifft2(unshifted)

        output[:, :, channel] = np.real(restored)

    if filter_type == "high":
        # Center signed high-frequency detail at mid-gray for uint8 display.
        output = output + 127.5
    return np.clip(output, 0, 255).astype(np.uint8)


def low_pass_filter(image, cutoff=30):
    return frequency_filter(image, cutoff, "low")


def high_pass_filter(image, cutoff=30):
    return frequency_filter(image, cutoff, "high")
