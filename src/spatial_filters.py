#fifth 
#spatial filters : mean filters , median , Gaussian 
import cv2
import numpy as np


def mean_filter(image, kernel_size=3):
    return cv2.blur(image, (kernel_size, kernel_size))


def median_filter(image, kernel_size=3):
    return cv2.medianBlur(image, kernel_size)


def gaussian_filter(image, kernel_size=3, sigma=0):
    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigma
    )

