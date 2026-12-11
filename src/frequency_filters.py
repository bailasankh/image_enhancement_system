#seven
import numpy as np


def create_frequency_mask(shape, cutoff, filter_type="low"):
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

    return np.clip(output, 0, 255).astype(np.uint8)


def low_pass_filter(image, cutoff=30):
    return frequency_filter(image, cutoff, "low")


def high_pass_filter(image, cutoff=30):
    return frequency_filter(image, cutoff, "high")