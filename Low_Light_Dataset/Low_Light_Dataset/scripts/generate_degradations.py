#!/usr/bin/env python3
"""Reproducible controlled degradations for clean RGB images (NumPy + OpenCV).

Degradations: gaussian noise, salt-and-pepper noise, uneven illumination, gaussian blur.
Each output is written as <stem>_<type>_<params>.png and logged to a CSV manifest
that links the degraded file back to its clean source.

Usage:
  python generate_degradations.py --input-dir clean/ --output-dir controlled_degradations/ \
      --seed 42 --manifest degradation_manifest.csv
Randomness is seeded per (seed, image name, degradation), so results do not depend on
file order and are identical on every run.
"""
import argparse, csv, zlib
from pathlib import Path
import cv2
import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def rng_for(seed, name, kind):
    return np.random.default_rng([seed, zlib.crc32(f"{name}|{kind}".encode())])


def gaussian_noise(img, sigma, rng):
    noise = rng.normal(0.0, sigma, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def salt_pepper(img, amount, rng):
    out = img.copy()
    h, w = img.shape[:2]
    r = rng.random((h, w))
    out[r < amount / 2] = 0
    out[(r >= amount / 2) & (r < amount)] = 255
    return out


def uneven_illumination(img, strength, rng):
    """Multiply by a smooth gaussian light falloff centred at a random point.
    strength in [0,1]: 0 = no change, 1 = darkest areas go to ~0."""
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    sigma = 0.45 * max(h, w)
    y, x = np.mgrid[0:h, 0:w]
    g = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2)))
    mask = (1.0 - strength) + strength * g
    return np.clip(img.astype(np.float64) * mask[..., None], 0, 255).astype(np.uint8)


def gaussian_blur(img, sigma, _rng=None):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--manifest", default="degradation_manifest.csv")
    p.add_argument("--split", default="", help="split label stored in the manifest")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-sigma", type=float, default=25.0)
    p.add_argument("--sp-amount", type=float, default=0.05)
    p.add_argument("--illum-strength", type=float, default=0.8)
    p.add_argument("--blur-sigma", type=float, default=3.0)
    a = p.parse_args()

    if a.noise_sigma < 0:
        p.error("--noise-sigma must be non-negative")
    if not 0 <= a.sp_amount <= 1:
        p.error("--sp-amount must be between 0 and 1")
    if not 0 <= a.illum_strength <= 1:
        p.error("--illum-strength must be between 0 and 1")
    if a.blur_sigma <= 0:
        p.error("--blur-sigma must be greater than 0")

    out_dir = Path(a.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(a.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("gaussian_noise", f"sigma{a.noise_sigma:g}", lambda i, r: gaussian_noise(i, a.noise_sigma, r)),
        ("salt_pepper", f"amount{a.sp_amount:g}", lambda i, r: salt_pepper(i, a.sp_amount, r)),
        ("uneven_illumination", f"strength{a.illum_strength:g}", lambda i, r: uneven_illumination(i, a.illum_strength, r)),
        ("blur", f"sigma{a.blur_sigma:g}", lambda i, r: gaussian_blur(i, a.blur_sigma)),
    ]
    rows = []
    for f in sorted(Path(a.input_dir).iterdir()):
        if f.suffix.lower() not in EXTS:
            continue
        bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"SKIP unreadable: {f}"); continue
        stem = f.stem[:-6] if f.stem.endswith("_clean") else f.stem
        for kind, params, fn in jobs:
            res = fn(bgr, rng_for(a.seed, stem, kind))
            name = f"{stem}_{kind}_{params}.png"
            if not cv2.imwrite(str(out_dir / name), res):
                p.error(f"Could not save generated image: {out_dir / name}")
            rows.append(dict(file=name, clean_source=f.name, degradation=kind, parameters=params,
                             seed=a.seed, width=res.shape[1], height=res.shape[0], split=a.split,
                             type="controlled_degradation"))
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} images -> {out_dir}; manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
