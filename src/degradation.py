#second
#if we want to do specific degradation without duplicate the degradation code in teh scrpts thats for the dataset

import cv2
import numpy as np


def add_gaussian_noise(image, mean=0, sigma=20):
    noise = np.random.normal(
        mean, sigma, image.shape
    )
    noisy = image.astype(np.float32) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.05):
    noisy = image.copy()
    height, width = image.shape[:2]

    number_of_pixels = int(amount * height * width)

    # Salt noise (white pixels)
    salt_y = np.random.randint(0, height, number_of_pixels)
    salt_x = np.random.randint(0, width, number_of_pixels)
    noisy[salt_y, salt_x] = 255

    # Pepper noise (black pixels)
    pepper_y = np.random.randint(0, height, number_of_pixels)
    pepper_x = np.random.randint(0, width, number_of_pixels)
    noisy[pepper_y, pepper_x] = 0

    return noisy


def add_uneven_illumination(image, strength=0.5):
    height, width = image.shape[:2]

    y, x = np.mgrid[0:height, 0:width]

    center_x = width * 0.5
    center_y = height * 0.5

    distance = np.sqrt(
        ((x - center_x) / width) ** 2 +
        ((y - center_y) / height) ** 2
    )

    illumination = 1 - strength * distance
    illumination = np.clip(illumination, 0.3, 1)

    result = image.astype(np.float32) * illumination[:, :, np.newaxis]

    return np.clip(result, 0, 255).astype(np.uint8)


def add_blur(image, kernel_size=5):
    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )