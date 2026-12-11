
import streamlit as st
import cv2
import numpy as np
import pandas as pd

from src.from_scratch import (
    histogram_equalization_from_scratch,
    gaussian_convolution_from_scratch
)

from src.enhancement import histogram_equalization

from src.metrics import (
    calculate_psnr,
    calculate_ssim,
    measure_execution_time
)


st.set_page_config(
    page_title="From Scratch vs OpenCV",
    page_icon="🧪",
    layout="wide"
)

st.title("From Scratch vs. OpenCV")

st.write(
    "Compare our NumPy implementations with OpenCV "
    "in terms of output similarity and execution time."
)


# Create the equivalent OpenCV Gaussian filter
def gaussian_filter_opencv(image):

    kernel = np.array(
        [
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ],
        dtype=np.float32
    ) / 16

    output = np.zeros_like(image)

    for channel in range(3):

        output[:, :, channel] = cv2.filter2D(
            image[:, :, channel],
            ddepth=-1,
            kernel=kernel,
            borderType=cv2.BORDER_REPLICATE
        )

    return output


# Measure average execution time
def measure_average_time(function, image, repetitions=3):

    times = []

    result = None

    for _ in range(repetitions):

        result, elapsed = measure_execution_time(
            function,
            image
        )

        times.append(elapsed)

    return result, float(np.mean(times))


# Upload image
uploaded_file = st.file_uploader(
    "Upload a clean RGB image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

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

    st.subheader("Original Image")

    st.image(
        image,
        use_container_width=True
    )

    repetitions = st.selectbox(
        "Number of timing repetitions",
        [3, 5, 10],
        index=0
    )

    if st.button("Run From Scratch vs OpenCV", type="primary"):

        results = {}

        comparison_rows = []

        experiments = {

            "Histogram Equalization": {
                "scratch": histogram_equalization_from_scratch,
                "opencv": histogram_equalization
            },

            "Gaussian Convolution": {
                "scratch": gaussian_convolution_from_scratch,
                "opencv": gaussian_filter_opencv
            }
        }

        with st.spinner("Running experiments..."):

            for experiment_name, functions in experiments.items():

                scratch_result, scratch_time = measure_average_time(
                    functions["scratch"],
                    image,
                    repetitions
                )

                opencv_result, opencv_time = measure_average_time(
                    functions["opencv"],
                    image,
                    repetitions
                )

                psnr_value = calculate_psnr(
                    opencv_result,
                    scratch_result
                )

                ssim_value = calculate_ssim(
                    opencv_result,
                    scratch_result
                )

                results[experiment_name] = {
                    "scratch": scratch_result,
                    "opencv": opencv_result,
                    "scratch_time": scratch_time,
                    "opencv_time": opencv_time,
                    "psnr": psnr_value,
                    "ssim": ssim_value
                }

                comparison_rows.append({
                    "Algorithm": experiment_name,
                    "Scratch Time (sec)": round(
                        scratch_time, 6
                    ),
                    "OpenCV Time (sec)": round(
                        opencv_time, 6
                    ),
                    "Output PSNR (dB)": round(
                        psnr_value, 2
                    ),
                    "Output SSIM": round(
                        ssim_value, 6
                    )
                })

        # Display output images
        st.divider()
        st.subheader("Visual Comparison")

        for experiment_name, data in results.items():

            st.markdown(f"### {experiment_name}")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**From Scratch (NumPy)**")

                st.image(
                    data["scratch"],
                    use_container_width=True
                )

                st.metric(
                    "Average Execution Time",
                    f"{data['scratch_time']:.6f} sec"
                )

            with col2:

                st.markdown("**OpenCV**")

                st.image(
                    data["opencv"],
                    use_container_width=True
                )

                st.metric(
                    "Average Execution Time",
                    f"{data['opencv_time']:.6f} sec"
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Output PSNR",
                f"{data['psnr']:.2f} dB"
            )

            col2.metric(
                "Output SSIM",
                f"{data['ssim']:.6f}"
            )

        # Display numerical comparison
        st.divider()
        st.subheader("Quantitative Comparison")

        comparison_df = pd.DataFrame(
            comparison_rows
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        # Download results
        csv_data = comparison_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Comparison Results",
            data=csv_data,
            file_name="from_scratch_vs_opencv.csv",
            mime="text/csv"
        )

        st.success("Comparison completed successfully!")


else:

    st.info("Upload an image to start the experiment.")
