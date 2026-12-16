#forth 
#image enhancment 
#intensity transformation 
#1- gamma correction    2- contrast stretching 
#histogram equalization
import numpy as np
import cv2

def gamma_correction(image, gamma=0.5):
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite number greater than zero")
    if image.size == 0:
        raise ValueError("image must not be empty")

    normalized = image.astype(np.float32) / 255.0

    corrected = np.power(normalized, gamma)

    result = np.clip(corrected * 255, 0, 255)

    return result.astype(np.uint8)


def contrast_stretching(image):
    if image.size == 0:
        raise ValueError("image must not be empty")
    min_value = np.min(image)
    max_value = np.max(image)

    if max_value == min_value:
        return image.copy()

    stretched = (image.astype(np.float32) - min_value)
    stretched = stretched / (max_value - min_value)
    stretched = stretched * 255

    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization(image):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("histogram_equalization expects a uint8 RGB image")
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    y_channel, cr, cb = cv2.split(ycrcb)
    equalized_y = cv2.equalizeHist(y_channel)
    result = cv2.merge((equalized_y , cr , cb))
    return cv2.cvtColor(result , cv2.COLOR_YCrCb2RGB)
