#!/usr/bin/env python3
"""Validate the dataset folder against its metadata. Run from the dataset root."""
import csv, hashlib, sys
from pathlib import Path
import cv2, numpy as np
root = Path(".")
man = list(csv.DictReader(open("metadata/dataset_manifest.csv")))
errs = []
files = {p.relative_to(root).as_posix() for s in ("development", "test") for p in (root / s).rglob("*.png")}
listed = {r["file"] for r in man}
if files != listed: errs.append(f"manifest/file mismatch: {sorted(files ^ listed)[:5]}")
sigs = {}
for r in man:
    im = cv2.imread(r["file"], cv2.IMREAD_COLOR)
    if im is None or im.ndim != 3 or im.shape[2] != 3: errs.append("unreadable/not RGB " + r["file"]); continue
    if (im.shape[1], im.shape[0]) != (int(r["width"]), int(r["height"])): errs.append("size mismatch " + r["file"])
    if not r["file"].startswith(r["split"] + "/"): errs.append("split/folder mismatch " + r["file"])
    if r["type"] in ("clean_reference", "real_low_light"):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(float).ravel()
        sigs[r["file"]] = (g - g.mean()) / (g.std() + 1e-6)
names = list(sigs)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if float(np.dot(sigs[names[i]], sigs[names[j]])) / 1024 > 0.98: errs.append(f"near-duplicate: {names[i]} ~ {names[j]}")
split_of = {r["file"].split("/")[-1]: r["split"] for r in man if r["type"] == "clean_reference"}
for r in man:
    if r["type"] == "controlled_degradation" and split_of.get(r["clean_source"]) != r["split"]: errs.append("split leak " + r["file"])
cnt = lambda t, s: sum(1 for r in man if r["type"] == t and r["split"] == s)
print("clean dev/test:", cnt("clean_reference", "development"), cnt("clean_reference", "test"))
print("real dev/test:", cnt("real_low_light", "development"), cnt("real_low_light", "test"))
print("degraded dev/test:", cnt("controlled_degradation", "development"), cnt("controlled_degradation", "test"))
expected = {
    ("clean_reference", "development"): 20,
    ("clean_reference", "test"): 10,
    ("real_low_light", "development"): 14,
    ("real_low_light", "test"): 6,
    ("controlled_degradation", "development"): 80,
    ("controlled_degradation", "test"): 40,
}
for (kind, split), count in expected.items():
    if cnt(kind, split) != count:
        errs.append(f"expected {count} {split} {kind} rows, found {cnt(kind, split)}")
clean_by_path = {r["file"]: r for r in man if r["type"] == "clean_reference"}
degradation_counts = {}
for r in man:
    if r["type"] != "controlled_degradation":
        continue
    clean = clean_by_path.get(r["paired_with_clean"])
    if clean is None:
        errs.append("missing clean pairing " + r["file"])
        continue
    if clean["split"] != r["split"]:
        errs.append("pair split mismatch " + r["file"])
    if (clean["width"], clean["height"]) != (r["width"], r["height"]):
        errs.append("paired dimensions differ " + r["file"])
    key = (clean["file"], r["degradation"])
    degradation_counts[key] = degradation_counts.get(key, 0) + 1
if any(count != 1 for count in degradation_counts.values()):
    errs.append("duplicate degradation for a clean image")
if len(degradation_counts) != 30 * 4:
    errs.append("expected four controlled degradation types for each of 30 clean images")
print("ERRORS:" if errs else "ALL CHECKS PASSED", *errs, sep="\n")
sys.exit(1 if errs else 0)
