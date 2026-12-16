# Low-Light Dataset (DIP project)

| Part | Development | Test |
|---|---|---|
| Clean RGB references | 20 | 10 |
| Real low-light images (no reference) | 14 | 6 |
| Controlled degradations (4 per clean image) | 80 | 40 |

Total: 170 PNG files. Split is fixed (random.Random(2026)) and listed in metadata/split_information.txt.
Do not use test/ to tune algorithms or parameters. Every degraded file stays in the same split as its clean source.

## Structure
development/ and test/ each contain clean/, real_low_light/, controlled_degradations/.
scripts/generate_degradations.py (Gaussian noise, salt-and-pepper, uneven illumination, blur), scripts/validate_dataset.py.
metadata/dataset_manifest.csv (every file, type, split, size, clean<->degraded link, parameters),
metadata/dataset_sources.csv (source URL, dataset, license status), metadata/split_information.txt.

## Regenerate degradations
Run from this dataset root and use a separate output directory so the validated included images remain untouched:

```powershell
python scripts/generate_degradations.py --input-dir development/clean --output-dir ../../outputs/generated_degradations/development --manifest ../../outputs/generated_degradations/development_manifest.csv --split development --seed 42
```

Repeat for the test clean folder only when regenerating the held-out data, preserving the fixed split and seed. Options: `--noise-sigma 25`, `--sp-amount 0.05`, `--illum-strength 0.8`, and `--blur-sigma 3`. Generated content is deterministic for the same seed, filenames, and parameters.
Validate: run `python scripts/validate_dataset.py` from this folder.

## Sources (all fetched from GitHub mirrors, commit hashes in dataset_sources.csv)
- Clean: Kodak24 (24 images) and 6 images of CBSD68, from github.com/cszn/FFDNet testsets.
- Real low-light: 12 DICM + 8 LIME images, from github.com/Li-Chongyi/Zero-DCE test_data.

## Limitations (read before submitting)
- LICENSES ARE NOT VERIFIED. Every row is flagged LICENSE_UNVERIFIED. The original dataset pages could not be opened from the build environment. Cite the original datasets (Kodak, BSDS/CBSD68, DICM by Lee et al., LIME by Guo et al.) in your report.
- The clean images are mirror copies: the Kodak images here are 500x500 (the original distribution is 768x512), so they were already processed by the mirror authors. Real images were re-encoded to PNG from JPG/BMP.
- Real low-light images have NO clean reference; they are not paired with anything.
- Scene-type coverage (night streets, indoor, buildings, landscapes, uneven light, noise) was judged by eye on a contact sheet, not measured.
- The clean images are normally lit and come from public benchmark sets; the real low-light images are small (about 480-1000 px).
