import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import re
import time
from datetime import datetime
from pathlib import Path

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
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    fft_image = np.fft.fft2(gray)
    shifted = np.fft.fftshift(fft_image)

    magnitude_spectrum = 20 * np.log(
        np.abs(shifted) + 1
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(magnitude_spectrum, cmap="gray")
    ax.set_title("Frequency Magnitude Spectrum")
    ax.axis("off")
    fig.tight_layout()

    return fig


# Create a unique folder for each experiment run
OUTPUT_ROOT = Path("outputs")


def create_run_folder(category):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_folder = OUTPUT_ROOT / category / timestamp
    run_folder.mkdir(parents=True, exist_ok=True)
    return run_folder


def safe_filename(value):
    value = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(value)
    ).strip("_")

    return value or "result"


def save_rgb_image(image, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    if not cv2.imwrite(str(output_path), image_bgr):
        raise IOError(f"Could not save image: {output_path}")


def save_run_metadata(folder, metadata):
    metadata_path = Path(folder) / "experiment_details.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )


def apply_pipeline_with_saved_steps(image, steps, output_folder):
    result = image.copy()
    step_records = []

    for index, (function, parameters) in enumerate(steps, start=1):
        result, elapsed = measure_execution_time(
            function,
            result,
            **parameters
        )

        function_name = safe_filename(function.__name__)
        step_path = output_folder / f"step_{index}_{function_name}.png"

        save_rgb_image(result, step_path)

        step_records.append({
            "step": index,
            "function": function.__name__,
            "parameters": parameters,
            "saved_image": str(step_path),
            "execution_time_seconds": elapsed
        })

    return result, step_records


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
        width="stretch"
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

    st.subheader("Pixel Neighborhood")
    st.write("Select a pixel to inspect its valid 4-adjacent or 8-adjacent neighbors.")
    neighborhood_col1, neighborhood_col2, neighborhood_col3 = st.columns(3)
    with neighborhood_col1:
        selected_row = st.number_input(
            "Row", min_value=0, max_value=image.shape[0] - 1,
            value=image.shape[0] // 2, step=1
        )
    with neighborhood_col2:
        selected_col = st.number_input(
            "Column", min_value=0, max_value=image.shape[1] - 1,
            value=image.shape[1] // 2, step=1
        )
    with neighborhood_col3:
        connectivity = st.selectbox("Connectivity", [4, 8])
    from src.analysis import get_neighbors
    neighbor_rows = []
    for neighbor_row, neighbor_col in get_neighbors(
        image, int(selected_row), int(selected_col), int(connectivity)
    ):
        pixel = image[neighbor_row, neighbor_col]
        neighbor_rows.append({
            "Row": neighbor_row,
            "Column": neighbor_col,
            "RGB": f"({int(pixel[0])}, {int(pixel[1])}, {int(pixel[2])})",
        })
    st.write(
        f"Selected pixel RGB: {tuple(int(v) for v in image[int(selected_row), int(selected_col)])}"
    )
    st.dataframe(neighbor_rows, hide_index=True, width="stretch")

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

                if processing_mode == "Multi-Step Pipeline":

                    run_folder = create_run_folder("pipeline_steps")

                    save_rgb_image(
                        image,
                        run_folder / "00_original.png"
                    )

                    start_time = time.perf_counter()

                    result, step_records = apply_pipeline_with_saved_steps(
                        image,
                        steps,
                        run_folder
                    )
                    save_rgb_image(result, run_folder / "final_result.png")

                    execution_time = (
                        time.perf_counter() - start_time
                    )

                    save_run_metadata(run_folder, {
                        "experiment": "Multi-Step Pipeline",
                        "processing_order": [
                            {
                                "function": function.__name__,
                                "parameters": parameters
                            }
                            for function, parameters in steps
                        ],
                        "steps": step_records,
                        "total_execution_time_seconds": execution_time
                    })

                else:

                    run_folder = create_run_folder("enhanced_images")

                    save_rgb_image(
                        image,
                        run_folder / "original.png"
                    )

                    result, execution_time = measure_execution_time(
                        apply_pipeline,
                        image,
                        steps
                    )

                    save_rgb_image(
                        result,
                        run_folder / "enhanced_image.png"
                    )

                    save_run_metadata(run_folder, {
                        "experiment": "Single Method",
                        "method": steps[0][0].__name__,
                        "parameters": steps[0][1],
                        "execution_time_seconds": execution_time
                    })

                st.success(f"Results saved in: {run_folder}")

            # Display the original and enhanced images
            st.subheader("Enhancement Results")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    image,
                    caption="Original Image",
                    width="stretch"
                )

            with col2:
                st.image(
                    result,
                    caption="Enhanced Image",
                    width="stretch"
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

        # Save processing-order comparison outputs and metadata
        run_folder = create_run_folder(
            "processing_order_comparison"
        )

        save_rgb_image(
            image,
            run_folder / "original.png"
        )

        comparison_metadata = {
            "experiment": "Processing Order Comparison",
            "pipelines": {}
        }

        for pipeline_name, data in comparison_results.items():

            output_name = safe_filename(pipeline_name)
            output_path = run_folder / f"{output_name}.png"

            save_rgb_image(
                data["image"],
                output_path
            )

            comparison_metadata["pipelines"][pipeline_name] = {
                "saved_image": str(output_path),
                "execution_time_seconds": data["time"]
            }
            if reference is not None and reference.shape == data["image"].shape:
                comparison_metadata["pipelines"][pipeline_name]["psnr"] = (
                    calculate_psnr(reference, data["image"])
                )
                comparison_metadata["pipelines"][pipeline_name]["ssim"] = (
                    calculate_ssim(reference, data["image"])
                )

        save_run_metadata(
            run_folder,
            comparison_metadata
        )

        st.success(
            f"Comparison results saved in: {run_folder}"
        )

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
                    width="stretch"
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

    noise_seed = st.number_input(
        "Noise seed (same seed reproduces the same degradation)",
        min_value=0, max_value=2147483647, value=42, step=1,
        key="noise_seed"
    )

    if st.button("Run Noise Filtering Experiment"):

        # Generate the noisy image
        if noise_type == "Gaussian Noise":

            noisy_image = add_gaussian_noise(
                image,
                sigma=noise_strength,
                seed=int(noise_seed)
            )

        else:

            noisy_image = add_salt_pepper_noise(
                image,
                amount=noise_strength,
                seed=int(noise_seed)
            )

        # Save the noisy image and filtering results
        run_folder = create_run_folder("noise_filtering")

        save_rgb_image(
            image,
            run_folder / "clean_input.png"
        )

        save_rgb_image(
            noisy_image,
            run_folder / "noisy_image.png"
        )

        noise_metadata = {
            "experiment": "Noise Filtering Comparison",
            "noise_type": noise_type,
            "noise_parameter": noise_strength,
            "seed": int(noise_seed),
            "filters": {}
        }

        # Display the noisy image
        st.subheader("Noisy Image")

        st.image(
            noisy_image,
            caption=noise_type,
            width="stretch"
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

                output_path = (
                    run_folder /
                    f"{safe_filename(filter_name)}.png"
                )

                save_rgb_image(
                    result,
                    output_path
                )

                noise_metadata["filters"][filter_name] = {
                    "saved_image": str(output_path),
                    "execution_time_seconds": elapsed_time,
                    "psnr": calculate_psnr(image, result),
                    "ssim": calculate_ssim(image, result)
                }

        save_run_metadata(
            run_folder,
            noise_metadata
        )

        st.success(
            f"Noise filtering results saved in: {run_folder}"
        )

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
                    width="stretch"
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
    with st.expander("How to interpret frequency filtering"):
        st.write(
            "The cutoff is a radius, in FFT pixels, around the centered zero-frequency component. "
            "A low-pass mask retains frequencies inside that radius and smooths rapid changes; "
            "a high-pass mask retains frequencies outside it and emphasizes edges and fine detail. "
            "A sharp circular cutoff can create ringing near strong edges, while a small low-pass "
            "cutoff removes more texture and detail. High-pass outputs are centered at mid-gray "
            "to display signed detail in an 8-bit image."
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

            # Save frequency experiment results
            run_folder = create_run_folder(
                "frequency_experiments"
            )

            save_rgb_image(
                image,
                run_folder / "original.png"
            )

            spectrum_path = (
                run_folder / "original_frequency_spectrum.png"
            )

            spectrum_to_save = plot_frequency_spectrum(image)

            spectrum_to_save.savefig(
                spectrum_path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(spectrum_to_save)

            frequency_metadata = {
                "experiment": "Frequency Domain Experiment",
                "filter_type": frequency_type,
                "cutoff_values": cutoff_values,
                "results": {}
            }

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

                    output_path = (
                        run_folder /
                        f"{safe_filename(frequency_type)}_cutoff_{cutoff}.png"
                    )

                    save_rgb_image(
                        result,
                        output_path
                    )

                    frequency_metadata["results"][str(cutoff)] = {
                        "saved_image": str(output_path),
                        "execution_time_seconds": elapsed_time
                    }

                    if (
                        reference is not None
                        and reference.shape == result.shape
                    ):
                        frequency_metadata["results"][str(cutoff)]["psnr"] = (
                            calculate_psnr(reference, result)
                        )

                        frequency_metadata["results"][str(cutoff)]["ssim"] = (
                            calculate_ssim(reference, result)
                        )

            save_run_metadata(
                run_folder,
                frequency_metadata
            )

            st.success(
                f"Frequency experiment results saved in: {run_folder}"
            )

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
                        width="stretch"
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
