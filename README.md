# Robust Image Enhancement and Restoration System

A classical Digital Image Processing project for low-light enhancement and controlled image-restoration experiments. The implementation uses Python, NumPy, OpenCV, scikit-image, Matplotlib, Pandas, and Streamlit. It uses no pretrained enhancement or deep-learning model.

## Features

- RGB image analysis: per-channel intensity ranges, RGB histograms, and selectable 4- or 8-adjacent pixel neighborhoods.
- Intensity enhancement: gamma correction, global contrast stretching, and luminance-channel histogram equalization.
- Spatial filters: mean, median, and Gaussian filters with odd kernel sizes (3, 5, or 7 in the interface and CLI). OpenCV's default reflected border handling is used.
- NumPy implementations of luminance histogram equalization and spatial convolution with edge-value padding; the experiment page compares results and runtime with OpenCV.
- FFT low-pass and high-pass filters with a centered magnitude spectrum. The cutoff is a radius in shifted FFT pixels. A sharp mask can ring near edges; reducing a low-pass cutoff also removes fine detail.
- Reproducible Gaussian and salt-and-pepper noise controls. A fixed seed produces the same degradation; the dataset script separately generates deterministic noise, illumination falloff, and blur.
- An ordered, configurable pipeline that saves intermediate images, the final image, and JSON metadata.
- A CLI that works without importing or launching Streamlit.

## Folder structure

```text
app.py                         Streamlit application
main.py                        command-line interface
src/                           image I/O, analysis, processing, metrics, pipeline
pages/                         spatial/frequency, scratch/OpenCV, frozen-test pages
scripts/                       report and figure builders
experiments/                   development intensity, filtering, order, scratch, and frozen-test scripts and CSVs
Low_Light_Dataset/Low_Light_Dataset/
  development/                 clean, controlled degradations, real low-light
  test/                         held-out versions of the same categories
  metadata/                     manifest, source notes, fixed split
  scripts/                      degradation generation and validation
report/                         editable technical report and actual figures
outputs/                        local, generated runs (ignored by Git)
```

## Dataset

The included dataset has 20 development and 10 test clean references; 14 development and 6 test unpaired real low-light images; and four controlled degradations per clean reference (80 development and 40 test images). `metadata/dataset_manifest.csv` links every degradation to its clean source. Use development images for selection and tuning. The final pipeline is frozen as gamma correction (0.6), median filtering (3×3), then histogram equalization before the test-set page is run.

The source notes flag the source-image licenses as **unverified**. The clean images are mirror copies and have been resized/processed; the real low-light images were re-encoded. The real images have no paired clean references. Check the dataset README and source CSV before redistributing the image files.

## Installation

From PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `\.venv\Scripts\python.exe` directly in the commands below. Python 3.10 or newer is recommended.

## Run Streamlit

```powershell
python -m streamlit run app.py
```

The main page supports image upload, analysis, single operations, ordered pipelines, output downloads, and experiments. The sidebar pages compare spatial/frequency filters, compare NumPy/OpenCV implementations, and evaluate the fixed pipeline on the held-out test set. The test page has no parameter-selection controls; it reports PSNR and SSIM only for paired controlled degradations and displays unpaired real low-light images without reference metrics.

The `1_Intensity_Transformations.py` page compares gamma correction, contrast stretching, and histogram equalization for low-contrast and uneven-illumination inputs. It can use clean development images with references or uploaded images. The spatial/frequency page lets you compare 3×3, 5×5, and 7×7 spatial kernels and multiple FFT cutoffs; run it once for Gaussian noise and again for salt-and-pepper noise.

## Run the CLI

`--steps` preserves the order entered. Supported names are `gamma`, `contrast`, `histogram`, `mean`, `median`, `gaussian`, `lowpass`, and `highpass`.

```powershell
python main.py --input "path\to\input.png" --steps median gamma histogram --gamma 0.6 --kernel-size 3
python main.py --input "path\to\input.png" --steps gaussian lowpass --kernel-size 5 --cutoff 35 --output "results\cli"
```

Each run creates a timestamped folder containing `00_original.png`, one PNG per step, `final_result.png`, and `metadata.json`. Use `python main.py --help` for all options. Invalid input paths, unreadable images, invalid parameters, and processing errors are reported with an argparse error.

## Dataset reproducibility

Run from the dataset root so relative manifest paths resolve correctly:

```powershell
Set-Location Low_Light_Dataset\Low_Light_Dataset
python scripts\validate_dataset.py
python scripts\generate_degradations.py --input-dir development\clean --output-dir ..\..\outputs\generated_degradations\development --manifest ..\..\outputs\generated_degradations\development_manifest.csv --split development --seed 42
```

The generation script accepts `--noise-sigma`, `--sp-amount`, `--illum-strength`, and `--blur-sigma`. The checked-in manifest records the included dataset files; regenerating images writes new files and a separate manifest, so back up or use a separate output directory if you want to retain the checked-in dataset unchanged.

## Experiments and metrics

- Main page: intensity methods, filters, three processing orders, noise-filter comparison, and FFT cutoff comparison.
- `1_Intensity_Transformations.py`: compare intensity methods under controlled low contrast and uneven illumination.
- `2_spatial_vs_Frequency.py`: compare multiple spatial kernel sizes and FFT cutoffs against Gaussian or salt-and-pepper noise.
- `3_from_scratch_vs_OpenCV.py`: NumPy histogram equalization and convolution compared with OpenCV, repeated runtime and output PSNR/SSIM.
- `4_Test_Set_Evaluation.py`: the frozen pipeline, controlled test metrics, runtime, and visual examples for unpaired real low-light images.
- Rebuild the report figures with `python scripts\generate_report_figures.py`, and rebuild the editable Word report with `python scripts\build_technical_report.py` (requires `python-docx`, included in `requirements.txt`).

Reproduce the development experiments and frozen test evaluation from the project root:

```powershell
python experiments\compare_intensity_methods.py
python experiments\compare_filtering.py
python experiments\compare_processing_orders.py
python experiments\compare_scratch_opencv.py
python experiments\evaluate_frozen_pipeline.py
```

The full per-image and summary tables are under `experiments/results/`. The scripts use development data for method comparisons; the test script evaluates only the fixed pipeline and must not be used to tune it. `report/experiment_log.md` records the settings and result files.

PSNR and SSIM compare a result to a clean reference. The scratch/OpenCV page also reports these metrics between implementations to measure their output agreement, not enhancement quality. Runtime depends on hardware, image size, and system load; report it with the measured context.

Development-only intensity results show contrast stretching leading on synthetic low contrast (mean PSNR 46.4080 dB, SSIM 0.992878) and gamma correction leading on synthetic uneven illumination (20.7123 dB, 0.922770). For Gaussian noise, Gaussian 5×5 reached 26.6989 dB and 0.671931; for salt-and-pepper noise, median 3×3 reached 30.1941 dB and 0.873736. FFT low-pass scores improved as cutoff rose from 10 to 50 in both noise conditions, while remaining slower than the best spatial filter in this run. Full per-image measurements are in the experiment CSVs.

The development-set selection experiment used all 80 controlled development degradations. In the recorded run, Pipeline 1 (gamma → median → equalization) averaged 14.5058 dB PSNR, 0.579491 SSIM, and 0.052879 s per image. Pipeline 2 (median → gamma → equalization) averaged the same PSNR and SSIM to the shown precision and took 0.051986 s per image. Pipeline 3 averaged 12.7597 dB, 0.586939 SSIM, and 0.054021 s per image. Pipeline 2 was frozen as the preliminary candidate; its measured runtime advantage over Pipeline 1 is small and varied between runs, so it should not be treated as conclusive. The selection is limited to the included synthetic degradations and is not evidence of natural-image restoration quality.

The frozen pipeline was then evaluated once on the 40 held-out controlled test degradations: mean PSNR 14.9503 dB, mean SSIM 0.590510, and mean runtime 0.045080 s/image. Runtime is hardware and system-load dependent; per-degradation runtime ranged from 0.042594 to 0.046517 s/image in this run. Per-image results are saved in `experiments/results/frozen_pipeline_test.csv`; test-page outputs and real-image visual results are saved at runtime under `outputs/test_set_evaluation/`. These test results are evaluation only and must not be used to change the frozen settings.

The official assessment requires an AI-use disclosure and individual contribution statement. AI assistance is disclosed in the technical report and `report/experiment_log.md`. Complete `report/individual_contribution_statement.md` with the actual team names and verified work split before submission; do not leave its prompts unfilled.

The 20% individual practical defense cannot be completed by the project files. Each student should practice the unseen-image, parameter-prediction, neighborhood-trace, and histogram-mapping exercises in `report/practical_defense_checklist.md` and be ready to explain the code independently.

## Output locations

The Streamlit app and test page save timestamped images and `experiment_details.json` or evaluation metadata beneath `outputs/`. The CLI defaults to `outputs/cli/`. These generated outputs are local and ignored by Git. The dataset manifest and source notes are tracked; generated result folders are not.

## Known limitations

- Gamma, global stretching, histogram equalization, and smoothing can amplify noise, change colors, flatten contrast, or remove detail. The fixed pipeline is a simple classical baseline, not a universal low-light restoration method.
- The four degradations are synthetic and do not capture every camera pipeline or real low-light noise pattern.
- Real low-light images are unpaired and can only be inspected visually here.
- Image licenses have not been independently verified; consult the dataset source notes.
- Streamlit screenshots are not included. Capture them from the running application before submission if the course requires screenshots.
- The contribution statement is an unfilled template because student names and actual work allocation were not provided. Complete it before submission.

## Git review and publishing

Review first, then stage only intended project files:

```powershell
git status --short --branch
git diff -- app.py main.py README.md requirements.txt .gitignore src pages test.py experiments scripts report Low_Light_Dataset/Low_Light_Dataset/scripts
git add app.py main.py README.md requirements.txt .gitignore src pages test.py experiments scripts report Low_Light_Dataset/Low_Light_Dataset/scripts
git diff --cached
git commit -m "Complete classical image enhancement project"
git push origin main
```

Do not stage generated `outputs/` or a local virtual environment. Verify the dataset redistribution terms before pushing image files to a public repository.
