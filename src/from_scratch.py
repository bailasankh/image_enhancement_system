#six 
import numpy as np
import cv2


def histogram_equalization_from_scratch(image):
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    y_channel, cr, cb = cv2.split(ycrcb)

    # Step 1: Calculate histogram
    histogram = np.zeros(256, dtype=np.int64)

    for pixel in y_channel.flatten():
        histogram[pixel] += 1

    # Step 2: Calculate cumulative distribution
    cdf = np.cumsum(histogram)

    # Step 3: Normalize CDF
    cdf_min = cdf[cdf > 0][0]
    total_pixels = y_channel.size

    if total_pixels == cdf_min:
        return image.copy()

    lookup_table = np.round(
        (cdf - cdf_min) / (total_pixels - cdf_min) * 255
    )

    lookup_table = np.clip(lookup_table, 0, 255).astype(np.uint8)

    # Step 4: Apply mapping
    equalized_y = lookup_table[y_channel]

    # Step 5: Reconstruct RGB image
    result = cv2.merge((equalized_y, cr, cb))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2RGB)


def convolution_filter(image, kernel):
    kernel = np.array(kernel, dtype=np.float32)

    if kernel.ndim != 2:
        raise ValueError("Kernel must be 2D")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be an RGB array with three channels")

    if not np.isfinite(kernel).all():
        raise ValueError("Kernel values must be finite")

    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("Kernel dimensions must be odd")

    image = image.astype(np.float32)

    height, width, channels = image.shape
    kh, kw = kernel.shape

    pad_h = kh // 2
    pad_w = kw // 2

    output = np.zeros_like(image)

    for channel in range(channels):
        padded = np.pad(
            image[:, :, channel],
            ((pad_h, pad_h), (pad_w, pad_w)),
            mode="edge"
        )

        for i in range(height):
            for j in range(width):
                region = padded[i:i + kh, j:j + kw]
                # Flip the kernel because convolution reverses both axes.
                output[i, j, channel] = np.sum(region * kernel[::-1, ::-1])

    return np.clip(output, 0, 255).astype(np.uint8)


def gaussian_convolution_from_scratch(image):
    kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32) / 16

    return convolution_filter(image, kernel)
