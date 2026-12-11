
import streamlit as st
import cv2
import numpy as np
import pandas as pd

from src.spatial_filters import (
    mean_filter,
    median_filter,
    gaussian_filter
)

from src.frequency_filters import low_pass_filter

from src.degradation import (
    add_gaussian_noise,
    add_salt_pepper_noise
)

from src.metrics import (
    calculate_psnr,
    calculate_ssim,
    measure_execution_time
)


# Configure the page
st.set_page_config(
    page_title="Spatial vs Frequency Filtering",
    page_icon="🔬",
    layout="wide"
)

st.title("Spatial vs. Frequency Filtering")

st.write(
    "Compare spatial and frequency domain filters "
    "on images affected by different types of noise."
)


# Upload a clean image
uploaded_file = st.file_uploader(
    "Upload a Clean Image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    # Read the uploaded image
    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        np.uint8
    )

    image_bgr = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image_bgr is None:
        st.error("Could not read the uploaded image.")
        st.stop()

    image = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    st.subheader("Original Clean Image")

    st.image(
        image,
        use_container_width=True
    )

    # Select noise type
    st.subheader("Noise Configuration")

    noise_type = st.selectbox(
        "Choose Noise Type",
        [
            "Gaussian Noise",
            "Salt-and-Pepper Noise"
        ]
    )

    # Configure noise parameters
    if noise_type == "Gaussian Noise":

        noise_sigma = st.slider(
            "Gaussian Noise Sigma",
            min_value=5,
            max_value=50,
            value=20
        )

    else:

        noise_amount = st.slider(
            "Salt-and-Pepper Noise Amount",
            min_value=0.01,
            max_value=0.20,
            value=0.05,
            step=0.01
        )

    # Configure the frequency filter
    cutoff = st.slider(
        "Low-Pass Cutoff Frequency",
        min_value=5,
        max_value=100,
        value=30
    )

    # Run the experiment
    if st.button("Run Comparison", type="primary"):

        # Generate a noisy image
        if noise_type == "Gaussian Noise":

            noisy_image = add_gaussian_noise(
                image,
                sigma=noise_sigma
            )

        else:

            noisy_image = add_salt_pepper_noise(
                image,
                amount=noise_amount
            )

        # Define the filtering methods
        filters = {

            "Mean Filter": (
                mean_filter,
                {"kernel_size": 3},
                "Spatial"
            ),

            "Median Filter": (
                median_filter,
                {"kernel_size": 3},
                "Spatial"
            ),

            "Gaussian Filter": (
                gaussian_filter,
                {"kernel_size": 3},
                "Spatial"
            ),

            "Low-Pass Filter": (
                low_pass_filter,
                {"cutoff": cutoff},
                "Frequency"
            )
        }

        # Store the results
        results = {}

        metrics_data = []

        # Calculate metrics for the noisy image
        noisy_psnr = calculate_psnr(
            image,
            noisy_image
        )

        noisy_ssim = calculate_ssim(
            image,
            noisy_image
        )

        metrics_data.append({
            "Method": "Noisy Image",
            "Domain": "None",
            "PSNR (dB)": round(noisy_psnr, 2),
            "SSIM": round(noisy_ssim, 4),
            "Execution Time (sec)": 0.0
        })

        # Apply each filter
        with st.spinner("Applying filters..."):

            for filter_name, (
                function,
                parameters,
                domain
            ) in filters.items():

                filtered_image, elapsed_time = measure_execution_time(
                    function,
                    noisy_image,
                    **parameters
                )

                psnr_value = calculate_psnr(
                    image,
                    filtered_image
                )

                ssim_value = calculate_ssim(
                    image,
                    filtered_image
                )

                results[filter_name] = {
                    "image": filtered_image,
                    "time": elapsed_time,
                    "psnr": psnr_value,
                    "ssim": ssim_value,
                    "domain": domain
                }

                metrics_data.append({
                    "Method": filter_name,
                    "Domain": domain,
                    "PSNR (dB)": round(psnr_value, 2),
                    "SSIM": round(ssim_value, 4),
                    "Execution Time (sec)": round(
                        elapsed_time,
                        5
                    )
                })

        # Display the noisy image
        st.divider()
        st.subheader("Noisy Image")

        st.image(
            noisy_image,
            caption=noise_type,
            use_container_width=True
        )

        # Display the filtering results
        st.divider()
        st.subheader("Filtering Results")

        columns = st.columns(4)

        for col, (filter_name, data) in zip(
            columns,
            results.items()
        ):

            with col:

                st.markdown(f"**{filter_name}**")

                st.caption(
                    f"Domain: {data['domain']}"
                )

                st.image(
                    data["image"],
                    use_container_width=True
                )

                st.metric(
                    "PSNR",
                    f"{data['psnr']:.2f} dB"
                )

                st.metric(
                    "SSIM",
                    f"{data['ssim']:.4f}"
                )

                st.metric(
                    "Execution Time",
                    f"{data['time']:.5f} sec"
                )

        # Display the numerical comparison
        st.divider()
        st.subheader("Quantitative Comparison")

        metrics_df = pd.DataFrame(metrics_data)

        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True
        )

        # Identify the best results
        best_psnr = max(
            results,
            key=lambda name: results[name]["psnr"]
        )

        best_ssim = max(
            results,
            key=lambda name: results[name]["ssim"]
        )

        fastest_filter = min(
            results,
            key=lambda name: results[name]["time"]
        )

        # Display comparison summary
        st.divider()
        st.subheader("Experiment Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Highest PSNR",
            best_psnr
        )

        col2.metric(
            "Highest SSIM",
            best_ssim
        )

        col3.metric(
            "Fastest Filter",
            fastest_filter
        )

        # Download the results table
        csv_data = metrics_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Comparison Results",
            data=csv_data,
            file_name="filter_comparison_results.csv",
            mime="text/csv"
        )


else:

    st.info(
        "Please upload a clean image to start the experiment."
    )
