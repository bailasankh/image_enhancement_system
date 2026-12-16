# Experiment Log

**Run date:** 16 December 2026
**Project:** Robust Image Enhancement and Restoration System
**Dataset root:** `Low_Light_Dataset/Low_Light_Dataset`

## Data and split controls

- Method selection and parameter comparisons used development images only.
- The development split contains 20 clean references and 80 paired controlled degradations.
- The held-out test split contains 10 clean references, 40 paired controlled degradations, and 6 unpaired real low-light images.
- The final pipeline was fixed as median 3×3 → gamma 0.6 → luminance histogram equalization before the test evaluation.
- Real low-light images without references were reviewed visually; no PSNR or SSIM was computed for them.

## Controlled experiment runs

| Experiment | Inputs and settings | Output files |
|---|---|---|
| Intensity transforms | 20 clean development images; low contrast factor 0.45; uneven illumination strength 0.8 and seed 42; gamma 0.6; contrast stretching; histogram equalization | `experiments/results/intensity_development_detailed.csv`, `intensity_development_summary.csv` |
| Spatial and frequency filters | Gaussian noise σ=25 and salt-and-pepper amount=0.05; 20 development images per noise type; mean, median, Gaussian kernels 3/5/7; FFT low-pass cutoffs 10/30/50 | `experiments/results/filtering_development_detailed.csv`, `filtering_development_summary.csv` |
| Processing order | All 80 paired development controlled degradations; three orders; PSNR, SSIM, and runtime | `experiments/results/development_pipeline_comparison.csv`, `development_pipeline_summary.csv` |
| NumPy versus OpenCV | Development image `image_001_clean.png`; histogram equalization and Gaussian convolution; three timing repetitions | `experiments/results/scratch_vs_opencv.csv` |
| Frozen pipeline evaluation | Fixed Pipeline 2 on all 40 paired test degradations; 10 per degradation type | `experiments/results/frozen_pipeline_test.csv` |

## Main results

- Low-contrast comparison (mean PSNR/SSIM, 20 images): gamma 12.4495 dB/0.688076; contrast stretching 46.4080 dB/0.992878; histogram equalization 15.1844 dB/0.718685.
- Uneven-illumination comparison (mean PSNR/SSIM, 20 images): gamma 20.7123 dB/0.922770; contrast stretching 17.5105 dB/0.907281; histogram equalization 14.2802 dB/0.774277.
- Gaussian noise: the 5×5 Gaussian filter reached mean PSNR 26.6989 dB and SSIM 0.671931. Salt-and-pepper noise: the 3×3 median filter reached mean PSNR 30.1941 dB and SSIM 0.873736.
- Processing-order selection: Pipeline 1 and Pipeline 2 tied to the shown precision on mean development PSNR (14.5058 dB) and SSIM (0.579491). Pipeline 2 was retained as the preliminary candidate; runtime differences were small and varied between runs.
- Frozen test results: mean PSNR 14.9503 dB, mean SSIM 0.590510, mean runtime 0.045080 s/image on this run.
- Visual failure case: the unpaired real low-light example shows over-brightening, amplified noise, and highlight clipping. This was recorded after freezing the pipeline and did not drive parameter changes.

All runtimes depend on hardware and load. The detailed CSV files contain per-image measurements; do not treat one timing run as a hardware-independent benchmark.

## AI assistance disclosure

AI assistance was used to inspect and modify source code, create experiment scripts, analyze generated results, and draft documentation and the technical report. The project uses classical image-processing operations and no pretrained enhancement model. The student team must independently review, reproduce, explain, and take responsibility for all submitted work.

## Remaining student actions

- Fill in the actual student names and division of work in `individual_contribution_statement.md`.
- Capture and insert genuine Streamlit screenshots if requested by the course or earlier project brief.
- Render the Word report in Microsoft Word or LibreOffice and confirm the final page count and figure/table layout.
- Verify image redistribution permissions from the original dataset sources; the included metadata currently marks licenses unverified.
