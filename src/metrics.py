#ninth 
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity
import time


def calculate_psnr(original, processed):
    return peak_signal_noise_ratio(
        original,
        processed,
        data_range=255
    )


def calculate_ssim(original, processed):
    return structural_similarity(
        original,
        processed,
        channel_axis=2,
        data_range=255
    )


def measure_execution_time(function, *args, **kwargs):
    start_time = time.perf_counter()

    result = function(*args, **kwargs)

    end_time = time.perf_counter()

    execution_time = end_time - start_time

    return result, execution_time