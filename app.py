
import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.enhancement import (
    gamma_correction,
    contrast_stretching,
    histogram_equalization
)

from src.spatial_filters import (
    mean_filter,
    median_filter,
    gaussian_filter
)

from src.frequency_filters import (
    low_pass_filter,
    high_pass_filter
)

from src.degradation import (
    add_gaussian_noise,
    add_salt_pepper_noise
)

from src.pipeline import apply_pipeline

from src.analysis import (
    plot_histogram,
    intensity_range
)

from src.metrics import (
    calculate_psnr,
    calculate_ssim,
    measure_execution_time
)


# Configure the application
st.set_page_config(
    page_title="Low-Light Image Enhancement",
    page_icon="🌙",
    layout="wide"
)

st.title("Low-Light Image Enhancement System")
st.write("Upload an image and explore different enhancement methods.")


# Display the frequency spectrum
def plot_frequency_spectrum(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    fft_image = np.fft.fft2(gray)
    shifted = np.fft.fftshift(fft_image)

    magnitude_spectrum = 20 * np.log(
        np.abs(shifted) + 1
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.imshow(
        magnitude_spectrum,
        cmap="gray"
    )

    ax.set_title("Frequency Magnitude Spectrum")
    ax.axis("off")

    fig.tight_layout()

    return fig


# Upload the input image
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["png", "jpg", "jpeg"],
    key="input_image"
)

# Upload an optional clean reference image
reference_file = st.file_uploader(
    "Upload Clean Reference Image (Optional)",
    type=["png", "jpg", "jpeg"],
    key="reference_image"
)


if uploaded_file is not None:

    # Read and convert the input image to RGB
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

    # Read the optional reference image
    reference = None

    if reference_file is not None:

        reference_bytes = np.frombuffer(
            reference_file.getvalue(),
            np.uint8
        )

        reference_bgr = cv2.imdecode(
            reference_bytes,
            cv2.IMREAD_COLOR
        )

        if reference_bgr is not None:

            reference = cv2.cvtColor(
                reference_bgr,
                cv2.COLOR_BGR2RGB
            )

        else:
            st.warning("Could not read the reference image.")

    # Display the original image
    st.subheader("Original Image")

    st.image(
        image,
        caption="Original Image",
        use_container_width=True
    )

    # Analyze the original image
    st.subheader("Original Image Analysis")

    original_range = intensity_range(image)

    col1, col2, col3 = st.columns(3)

    for col, channel in zip(
        [col1, col2, col3],
        ["Red", "Green", "Blue"]
    ):

        col.metric(
            channel + " Minimum",
            original_range[channel]["min"]
        )

        col.metric(
            channel + " Maximum",
            original_range[channel]["max"]
        )

    # Display the original histogram
    st.subheader("Original Image Histogram")

    original_histogram = plot_histogram(image)

    st.pyplot(original_histogram)

    plt.close(original_histogram)

    # Define available processing methods
    available_methods = [
        "Gamma Correction",
        "Contrast Stretching",
        "Histogram Equalization",
        "Mean Filter",
        "Median Filter",
        "Gaussian Filter",
        "Low-Pass Filter",
        "High-Pass Filter"
    ]

    # Choose processing mode
    st.subheader("Enhancement Settings")

    processing_mode = st.radio(
        "Choose Processing Mode",
        ["Single Method", "Multi-Step Pipeline"],
        horizontal=True
    )

    steps = []

    # Configure a single processing method
    if processing_mode == "Single Method":

        method = st.selectbox(
            "Choose Enhancement Method",
            available_methods
        )

        if method == "Gamma Correction":

            gamma = st.slider(
                "Gamma",
                0.1, 2.0, 0.6, 0.1
            )

            steps = [
                (gamma_correction, {"gamma": gamma})
            ]

        elif method == "Contrast Stretching":

            steps = [
                (contrast_stretching, {})
            ]

        elif method == "Histogram Equalization":

            steps = [
                (histogram_equalization, {})
            ]

        elif method in [
            "Mean Filter",
            "Median Filter",
            "Gaussian Filter"
        ]:

            kernel_size = st.selectbox(
                "Kernel Size",
                [3, 5, 7]
            )

            if method == "Mean Filter":
                function = mean_filter

            elif method == "Median Filter":
                function = median_filter

            else:
                function = gaussian_filter

            steps = [
                (function, {"kernel_size": kernel_size})
            ]

        elif method in ["Low-Pass Filter", "High-Pass Filter"]:

            cutoff = st.slider(
                "Cutoff Frequency",
                5, 100, 30
            )

            if method == "Low-Pass Filter":
                function = low_pass_filter

            else:
                function = high_pass_filter

            steps = [
                (function, {"cutoff": cutoff})
            ]

    # Configure multiple processing operations
    else:

        selected_methods = st.multiselect(
            "Select Processing Operations in Order",
            available_methods,
            default=[
                "Gamma Correction",
                "Median Filter",
                "Histogram Equalization"
            ]
        )

        # Display the selected processing order
        st.write("Selected Processing Order:")

        if selected_methods:
            st.write(" → ".join(selected_methods))

        # Configure the parameters of each operation
        for method in selected_methods:

            st.markdown(f"**{method} Settings**")

            if method == "Gamma Correction":

                gamma = st.slider(
                    "Gamma Value",
                    0.1, 2.0, 0.6, 0.1,
                    key="pipeline_gamma"
                )

                steps.append(
                    (gamma_correction, {"gamma": gamma})
                )

            elif method == "Contrast Stretching":

                steps.append(
                    (contrast_stretching, {})
                )

            elif method == "Histogram Equalization":

                steps.append(
                    (histogram_equalization, {})
                )

            elif method in [
                "Mean Filter",
                "Median Filter",
                "Gaussian Filter"
            ]:

                kernel_size = st.selectbox(
                    f"{method} Kernel Size",
                    [3, 5, 7],
                    key=f"kernel_{method}"
                )

                if method == "Mean Filter":
                    function = mean_filter

                elif method == "Median Filter":
                    function = median_filter

                else:
                    function = gaussian_filter

                steps.append(
                    (function, {"kernel_size": kernel_size})
                )

            elif method in ["Low-Pass Filter", "High-Pass Filter"]:

                cutoff = st.slider(
                    f"{method} Cutoff Frequency",
                    5, 100, 30,
                    key=f"cutoff_{method}"
                )

                if method == "Low-Pass Filter":
                    function = low_pass_filter

                else:
                    function = high_pass_filter

                steps.append(
                    (function, {"cutoff": cutoff})
                )

    # Run the selected processing operations
    if st.button("Enhance Image", type="primary"):

        if not steps:

            st.warning(
                "Please select at least one processing operation."
            )

        else:

            with st.spinner("Processing image..."):

                result, execution_time = measure_execution_time(
                    apply_pipeline,
                    image,
                    steps
                )

            # Display the original and enhanced images
            st.subheader("Enhancement Results")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    image,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:
                st.image(
                    result,
                    caption="Enhanced Image",
                    use_container_width=True
                )

            # Analyze the enhanced image
            st.subheader("Enhanced Image Analysis")

            enhanced_range = intensity_range(result)

            col1, col2, col3 = st.columns(3)

            for col, channel in zip(
                [col1, col2, col3],
                ["Red", "Green", "Blue"]
            ):

                col.metric(
                    channel + " Minimum",
                    enhanced_range[channel]["min"]
                )

                col.metric(
                    channel + " Maximum",
                    enhanced_range[channel]["max"]
                )

            # Display the enhanced histogram
            st.subheader("Enhanced Image Histogram")

            enhanced_histogram = plot_histogram(result)

            st.pyplot(enhanced_histogram)

            plt.close(enhanced_histogram)

            # Display execution time
            st.subheader("Performance Metrics")

            st.metric(
                "Execution Time",
                f"{execution_time:.5f} seconds"
            )

            # Calculate PSNR and SSIM when a reference is available
            if reference is not None:

                if reference.shape == result.shape:

                    psnr_value = calculate_psnr(
                        reference,
                        result
                    )

                    ssim_value = calculate_ssim(
                        reference,
                        result
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "PSNR",
                        f"{psnr_value:.2f} dB"
                    )

                    col2.metric(
                        "SSIM",
                        f"{ssim_value:.4f}"
                    )

                else:

                    st.warning(
                        "The reference and processed images "
                        "must have the same dimensions."
                    )

            else:

                st.info(
                    "Upload a corresponding clean reference image "
                    "to calculate PSNR and SSIM."
                )

            # Prepare the enhanced image for download
            result_bgr = cv2.cvtColor(
                result,
                cv2.COLOR_RGB2BGR
            )

            success, encoded_image = cv2.imencode(
                ".png",
                result_bgr
            )

            if success:

                st.download_button(
                    label="Download Enhanced Image",
                    data=encoded_image.tobytes(),
                    file_name="enhanced_image.png",
                    mime="image/png"
                )

    # Compare different processing orders
    st.divider()
    st.subheader("Processing Order Comparison")

    st.write(
        "Compare three different processing orders "
        "using the same input image."
    )

    if st.button("Compare Processing Orders"):

        # Define three processing pipelines
        pipelines = {

            "Pipeline 1": [
                (gamma_correction, {"gamma": 0.6}),
                (median_filter, {"kernel_size": 3}),
                (histogram_equalization, {})
            ],

            "Pipeline 2": [
                (median_filter, {"kernel_size": 3}),
                (gamma_correction, {"gamma": 0.6}),
                (histogram_equalization, {})
            ],

            "Pipeline 3": [
                (histogram_equalization, {}),
                (gamma_correction, {"gamma": 0.6}),
                (median_filter, {"kernel_size": 3})
            ]
        }

        comparison_results = {}

        # Run each pipeline and measure execution time
        with st.spinner("Comparing processing pipelines..."):

            for pipeline_name, pipeline_steps in pipelines.items():

                result, elapsed_time = measure_execution_time(
                    apply_pipeline,
                    image,
                    pipeline_steps
                )

                comparison_results[pipeline_name] = {
                    "image": result,
                    "time": elapsed_time
                }

        # Display comparison results
        st.subheader("Comparison Results")

        columns = st.columns(3)

        for col, (name, data) in zip(
            columns,
            comparison_results.items()
        ):

            with col:

                st.markdown(f"**{name}**")

                st.image(
                    data["image"],
                    use_container_width=True
                )

                st.metric(
                    "Execution Time",
                    f"{data['time']:.5f} seconds"
                )

                if reference is not None:

                    if reference.shape == data["image"].shape:

                        psnr = calculate_psnr(
                            reference,
                            data["image"]
                        )

                        ssim = calculate_ssim(
                            reference,
                            data["image"]
                        )

                        st.metric("PSNR", f"{psnr:.2f} dB")
                        st.metric("SSIM", f"{ssim:.4f}")

    # Compare filters on noisy images
    st.divider()
    st.subheader("Noise Filtering Comparison")

    st.write(
        "Generate noisy images and compare different filtering methods."
    )

    noise_type = st.selectbox(
        "Choose Noise Type",
        ["Gaussian Noise", "Salt-and-Pepper Noise"]
    )

    # Configure noise parameters
    if noise_type == "Gaussian Noise":

        noise_strength = st.slider(
            "Gaussian Noise Sigma",
            5, 50, 20
        )

    else:

        noise_strength = st.slider(
            "Salt-and-Pepper Noise Amount",
            0.01, 0.20, 0.05, 0.01
        )

    if st.button("Run Noise Filtering Experiment"):

        # Generate the noisy image
        if noise_type == "Gaussian Noise":

            noisy_image = add_gaussian_noise(
                image,
                sigma=noise_strength
            )

        else:

            noisy_image = add_salt_pepper_noise(
                image,
                amount=noise_strength
            )

        # Display the noisy image
        st.subheader("Noisy Image")

        st.image(
            noisy_image,
            caption=noise_type,
            use_container_width=True
        )

        # Define filtering methods
        filters = {

            "Mean Filter": (
                mean_filter,
                {"kernel_size": 3}
            ),

            "Median Filter": (
                median_filter,
                {"kernel_size": 3}
            ),

            "Gaussian Filter": (
                gaussian_filter,
                {"kernel_size": 3}
            ),

            "Low-Pass Filter": (
                low_pass_filter,
                {"cutoff": 30}
            )
        }

        filter_results = {}

        # Apply each filter to the noisy image
        with st.spinner("Applying filters..."):

            for filter_name, (function, parameters) in filters.items():

                result, elapsed_time = measure_execution_time(
                    function,
                    noisy_image,
                    **parameters
                )

                filter_results[filter_name] = {
                    "image": result,
                    "time": elapsed_time
                }

        # Display filtering results
        st.subheader("Filtering Results")

        columns = st.columns(4)

        for col, (filter_name, data) in zip(
            columns,
            filter_results.items()
        ):

            with col:

                st.markdown(f"**{filter_name}**")

                st.image(
                    data["image"],
                    use_container_width=True
                )

                st.metric(
                    "Execution Time",
                    f"{data['time']:.5f} sec"
                )

                # Compare results with the clean input image
                psnr = calculate_psnr(
                    image,
                    data["image"]
                )

                ssim = calculate_ssim(
                    image,
                    data["image"]
                )

                st.metric("PSNR", f"{psnr:.2f} dB")
                st.metric("SSIM", f"{ssim:.4f}")

    # Frequency domain experiments
    st.divider()
    st.subheader("Frequency Domain Experiments")

    st.write(
        "Explore frequency filtering and compare different cutoff frequencies."
    )

    # Display the original frequency spectrum
    st.markdown("### Original Frequency Spectrum")

    spectrum_fig = plot_frequency_spectrum(image)

    st.pyplot(spectrum_fig)

    plt.close(spectrum_fig)

    # Select the frequency filter type
    frequency_type = st.selectbox(
        "Choose Frequency Filter",
        ["Low-Pass Filter", "High-Pass Filter"]
    )

    # Select cutoff frequencies for comparison
    cutoff_values = st.multiselect(
        "Select Cutoff Frequencies",
        [10, 20, 30, 50, 70, 100],
        default=[10, 30, 50]
    )

    if st.button("Run Frequency Experiment"):

        if not cutoff_values:

            st.warning(
                "Please select at least one cutoff frequency."
            )

        else:

            frequency_results = {}

            # Apply frequency filters with different cutoff values
            with st.spinner("Applying frequency filters..."):

                for cutoff in cutoff_values:

                    if frequency_type == "Low-Pass Filter":

                        function = low_pass_filter

                    else:

                        function = high_pass_filter

                    result, elapsed_time = measure_execution_time(
                        function,
                        image,
                        cutoff=cutoff
                    )

                    frequency_results[cutoff] = {
                        "image": result,
                        "time": elapsed_time
                    }

            # Display frequency filtering results
            st.subheader("Frequency Filtering Results")

            columns = st.columns(len(frequency_results))

            for col, (cutoff, data) in zip(
                columns,
                frequency_results.items()
            ):

                with col:

                    st.markdown(f"**Cutoff = {cutoff}**")

                    st.image(
                        data["image"],
                        use_container_width=True
                    )

                    st.metric(
                        "Execution Time",
                        f"{data['time']:.5f} sec"
                    )

                    # Calculate quality metrics when a reference is available
                    if reference is not None:

                        if reference.shape == data["image"].shape:

                            psnr = calculate_psnr(
                                reference,
                                data["image"]
                            )

                            ssim = calculate_ssim(
                                reference,
                                data["image"]
                            )

                            st.metric(
                                "PSNR",
                                f"{psnr:.2f} dB"
                            )

                            st.metric(
                                "SSIM",
                                f"{ssim:.4f}"
                            )

            st.success("Frequency experiment completed!")


else:

    st.info("Please upload an image to start.")
