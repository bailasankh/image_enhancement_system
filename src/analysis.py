#third 
#light dirtibution 
#is the image light or dark ?
#how ditribute the pixels
#how the pixels are different form their neighbours 
import numpy as np
import matplotlib.pyplot as plt

def intensity_range(image):
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("intensity_range expects a non-empty RGB image")
    channels = {
        "Red": image[:, :, 0],
        "Green": image[:, :, 1],
        "Blue": image[:, :, 2]
    }

    result = {}

    for name, channel in channels.items():
        result[name] = {
            "min": int(np.min(channel)),
            "max": int(np.max(channel))
        }

    return result


def plot_histogram(image):
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("plot_histogram expects a non-empty RGB image")

    colors = ("Red", "Green", "Blue")

    fig, ax = plt.subplots(figsize=(8, 4))

    for i, color in enumerate(colors):
        histogram = np.histogram(
            image[:, :, i],
            bins=256,
            range=(0, 256)
        )[0]

        ax.plot(histogram, label=color)

    ax.set_title("RGB Histogram")
    ax.set_xlabel("Intensity Value")
    ax.set_ylabel("Number of Pixels")
    ax.set_xlim(0, 255)
    ax.legend()
    ax.grid()

    fig.tight_layout()

    return fig

def get_neighbors(image, row, col, connectivity=4):
    height, width = image.shape[:2]
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError("row and col must identify a pixel inside the image")

    if connectivity == 4:
        directions = [
            (-1, 0),  # Up
            (1, 0),   # Down
            (0, -1),  # Left
            (0, 1)    # Right
        ]

    elif connectivity == 8:
        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

    else:
        raise ValueError("Connectivity must be 4 or 8")

    neighbors = []

    for dr, dc in directions:
        r = row + dr
        c = col + dc

        if 0 <= r < height and 0 <= c < width:
            neighbors.append((r, c))

    return neighbors
