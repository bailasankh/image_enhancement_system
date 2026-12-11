#first
#loading the images
#convert the colors BGR and RGB
#display the photo 
#save the image
import cv2 
from pathlib import Path 
import matplotlib.pyplot as plt

def load_image(image_path):
    image = cv2.imread(str(image_path) , cv2.IMREAD_COLOR)
    if image is None :
        raise FileNotFoundError(f"Could not load : {image_path}")
    return image

def convert_to_rgb(image):
    return cv2.cvtColor(image , cv2.COLOR_BGR2RGB)

def convert_to_bgr(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

def display_image(image, title="Image"):
    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.title(title)
    plt.axis("off")
    plt.show()

def save_image(image, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise IOError(f"Could not save image: {output_path}")


#done