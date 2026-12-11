# Robust Image Enhancement and Restoration System

A classical Digital Image Processing project developed using Python, OpenCV, NumPy, and Streamlit.

The system aims to improve degraded images affected by low illumination, noise, and blur using traditional image processing techniques without relying on pretrained AI enhancement models.

## 1. Project Objectives

- Analyze image properties using histograms and intensity ranges.
- Apply intensity transformation and histogram equalization techniques.
- Reduce noise using spatial and frequency-domain filters.
- Implement selected image processing algorithms from scratch using NumPy.
- Compare custom implementations with OpenCV.
- Evaluate enhancement quality using PSNR and SSIM.
- Provide an interactive interface for image processing and experimentation.

## 2. Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Pandas
- Scikit-image
- Streamlit

## 3. Image Processing Techniques

### Intensity Enhancement

- Gamma Correction
- Contrast Stretching
- Histogram Equalization

### Spatial Filtering

- Mean Filter
- Median Filter
- Gaussian Filter

### Frequency-Domain Filtering

- Discrete Fourier Transform (DFT) using FFT
- Low-Pass Filtering
- High-Pass Filtering
- Frequency Magnitude Spectrum Visualization

### From-Scratch Implementations

- Histogram Equalization using NumPy
- Spatial Convolution using NumPy
- Explicit boundary handling

## 4. Dataset

The project uses a dataset containing:

- Clean reference images.
- Real low-light images.
- Controlled degraded images.

Controlled degradations include:

- Gaussian Noise
- Salt-and-Pepper Noise
- Uneven Illumination
- Blur

The dataset is divided into:

- Development Set: used for implementation and experimentation.
- Test Set: reserved for final evaluation.

Dataset information and image relationships are documented in the metadata directory.

## 5. Project Structure

```text
Image_Enhancement_and_Restoration_System/
│
├── app.py
├── requirements.txt
├── README.md
├── test.py
│
├── src/
│   ├── image_io.py
│   ├── analysis.py
│   ├── enhancement.py
│   ├── spatial_filters.py
│   ├── from_scratch.py
│   ├── frequency_filters.py
│   ├── degradation.py
│   ├── pipeline.py
│   └── metrics.py
│
├── pages/
│   ├── 2_Spatial_vs_Frequency.py
│   ├── 3_From_Scratch_vs_OpenCV.py
│   └── 4_Test_Set_Evaluation.py
│
└── Low_Light_Dataset/
    └── Low_Light_Dataset/
        ├── development/
        ├── test/
        ├── metadata/
        └── scripts/
```

## 6. Installation

Clone the repository:

```bash
git clone <https://github.com/bailasankh/image_enhancement_system >
```

Navigate to the project directory:

```bash
cd Image_Enhancement_and_Restoration_System
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 7. Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application provides multiple pages for image enhancement, filtering comparisons, from-scratch implementation evaluation, and test set evaluation.

## 8. Evaluation Metrics

The system uses:

- **PSNR (Peak Signal-to-Noise Ratio):** Measures pixel-level reconstruction quality.
- **SSIM (Structural Similarity Index):** Measures structural similarity between images.
- **Execution Time:** Measures the processing time of enhancement methods.

These metrics are used when clean reference images are available. Real low-light images without corresponding clean references are evaluated visually.

## 9. Experiments

The project includes experiments involving:

- Comparison of enhancement methods.
- Spatial versus frequency-domain filtering.
- From-scratch versus OpenCV implementations.
- Noise filtering comparisons.
- Processing order comparisons.
- Evaluation on held-out test images.

## 10. Project Team

Developed as a semester project for the Digital Image Processing course.

An-Najah National University  
Computer Engineering Department
