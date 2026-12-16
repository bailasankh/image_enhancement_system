"""Compare spatial kernels and FFT cutoffs on reproducible noisy images."""

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.degradation import add_gaussian_noise, add_salt_pepper_noise
from src.frequency_filters import low_pass_filter
from src.metrics import calculate_psnr, calculate_ssim, measure_execution_time
from src.spatial_filters import gaussian_filter, mean_filter, median_filter


st.set_page_config(page_title="Spatial vs Frequency Filtering", page_icon="🔬", layout="wide")
st.title("Spatial and Frequency Smoothing")
st.write(
    "Compare mean, median, and Gaussian filters at several kernel sizes with FFT low-pass "
    "filters at several cutoffs. Run both noise types for the controlled experiment."
)
with st.expander("Interpreting the parameters and artifacts"):
    st.write(
        "Larger spatial kernels average over more pixels: noise may decrease, but edges and texture can blur. "
        "The FFT cutoff is a radius in centered FFT pixels. Lower cutoffs remove more high-frequency detail. "
        "A sharp frequency mask may produce ringing near strong edges. Compare PSNR, SSIM, runtime, and the images."
    )

uploaded_file = st.file_uploader("Upload a clean RGB reference image", type=["png", "jpg", "jpeg"])
if uploaded_file is None:
    st.info("Upload a clean development image to begin. Run the experiment once per noise type.")
    st.stop()

bytes_array = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
image_bgr = cv2.imdecode(bytes_array, cv2.IMREAD_COLOR)
if image_bgr is None:
    st.error("Could not decode the uploaded image.")
    st.stop()
image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
st.image(image, caption="Clean reference", width="stretch")

noise_type = st.selectbox("Noise type", ["Gaussian noise", "Salt-and-pepper noise"])
if noise_type == "Gaussian noise":
    noise_parameter = st.slider("Gaussian sigma", 5, 50, 25)
else:
    noise_parameter = st.slider("Salt-and-pepper amount", 0.01, 0.20, 0.05, 0.01)
seed = int(st.number_input("Random seed", 0, 2147483647, 42, 1))
kernel_sizes = st.multiselect("Spatial kernel sizes", [3, 5, 7], default=[3, 5, 7])
cutoffs = st.multiselect("FFT low-pass cutoffs", [10, 20, 30, 50, 70], default=[10, 30, 50])

if st.button("Run comparison", type="primary"):
    if not kernel_sizes and not cutoffs:
        st.warning("Select at least one kernel size or cutoff.")
        st.stop()
    if noise_type == "Gaussian noise":
        noisy = add_gaussian_noise(image, sigma=noise_parameter, seed=seed)
    else:
        noisy = add_salt_pepper_noise(image, amount=noise_parameter, seed=seed)

    methods = []
    for label, function in (("Mean", mean_filter), ("Median", median_filter), ("Gaussian", gaussian_filter)):
        for kernel_size in kernel_sizes:
            methods.append((f"{label} {kernel_size}×{kernel_size}", function, {"kernel_size": kernel_size}, "Spatial"))
    for cutoff in cutoffs:
        methods.append((f"FFT low-pass, cutoff {cutoff}", low_pass_filter, {"cutoff": cutoff}, "Frequency"))

    rows = [{
        "Noise type": noise_type,
        "Noise parameter": noise_parameter,
        "Seed": seed,
        "Method": "Noisy input",
        "Domain": "None",
        "PSNR (dB)": calculate_psnr(image, noisy),
        "SSIM": calculate_ssim(image, noisy),
        "Runtime (seconds)": 0.0,
    }]
    results = []
    with st.spinner("Applying all selected filters..."):
        for label, function, parameters, domain in methods:
            output, elapsed = measure_execution_time(function, noisy, **parameters)
            row = {
                "Noise type": noise_type,
                "Noise parameter": noise_parameter,
                "Seed": seed,
                "Method": label,
                "Domain": domain,
                "PSNR (dB)": calculate_psnr(image, output),
                "SSIM": calculate_ssim(image, output),
                "Runtime (seconds)": elapsed,
            }
            rows.append(row)
            results.append((label, output, row))

    st.subheader("Noise input")
    st.image(noisy, caption=f"{noise_type}, parameter={noise_parameter}, seed={seed}", width="stretch")
    st.subheader("Filtered outputs")
    for start in range(0, len(results), 3):
        columns = st.columns(3)
        for column, (label, output, row) in zip(columns, results[start:start + 3]):
            column.image(output, caption=label, width="stretch")
            column.metric("PSNR", f"{row['PSNR (dB)']:.2f} dB")
            column.metric("SSIM", f"{row['SSIM']:.4f}")
            column.metric("Runtime", f"{row['Runtime (seconds)']:.5f} s")

    table = pd.DataFrame(rows)
    st.subheader("Quantitative comparison")
    st.dataframe(table.round(5), width="stretch", hide_index=True)
    st.download_button(
        "Download comparison CSV",
        table.to_csv(index=False).encode("utf-8"),
        file_name=f"{noise_type.lower().replace(' ', '_')}_filter_comparison.csv",
        mime="text/csv",
    )
