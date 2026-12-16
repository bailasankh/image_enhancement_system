#fifth 
#spatial filters : mean filters , median , Gaussian 
import cv2


def _validate_kernel_size(kernel_size):
    if not isinstance(kernel_size, int) or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer of at least 3")


def mean_filter(image, kernel_size=3):
    _validate_kernel_size(kernel_size)
    return cv2.blur(image, (kernel_size, kernel_size))


def median_filter(image, kernel_size=3):
    _validate_kernel_size(kernel_size)
    return cv2.medianBlur(image, kernel_size)


def gaussian_filter(image, kernel_size=3, sigma=0):
    _validate_kernel_size(kernel_size)
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigma
    )

