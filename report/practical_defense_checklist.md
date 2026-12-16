# Individual Practical Defense Checklist

The instructor may request each student to process an unseen image, predict the effect of a parameter change, run it, and explain the output. Practice each item independently; do not rely on the report during the defense.

## Live image processing

1. Start Streamlit with `python -m streamlit run app.py` or run the CLI with `python main.py --help`.
2. Load an image that was not used for tuning. State whether it has a clean reference and which metrics are therefore valid.
3. Apply gamma correction at 0.6, then change gamma toward 1.0. Predict how dark intensities and noise will change before running it.
4. Apply a 3×3 spatial filter, then repeat with 7×7. Predict the smoothing and edge/detail trade-off.
5. Compare a low-pass cutoff of 10 with 50. Predict which version retains more high-frequency detail and where sharp-mask ringing may appear.
6. Explain why an unpaired real low-light image must not receive PSNR or SSIM without a clean reference.

## Manual neighborhood-filter trace

For a constant 3×3 neighborhood with values

```text
10  20  30
40  50  60
70  80  90
```

the 3×3 mean-filter output at the center is `(10+20+30+40+50+60+70+80+90)/9 = 50`. Explain how edge-value padding supplies missing neighbors at a border pixel.

## Manual histogram-mapping trace

For a 2×2 luminance image with values `[0, 0, 128, 255]`, the histogram counts are 2, 1, and 1 at those intensity levels. The cumulative counts are 2, 3, and 4. With `cdf_min = 2`, mapping is `round((CDF - 2)/(4 - 2) × 255)`, so the three levels map to 0, approximately 128, and 255. Explain that this project applies the mapping to luminance, then keeps the chroma channels.

## Student preparation

Each team member should independently reproduce the CLI or interface run, explain the relevant implementation in `src/`, and be able to change the parameter during the defense. These exercises are preparation guidance and do not replace the individual assessment.
