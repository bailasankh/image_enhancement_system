"""Build the editable Word technical report from checked project outputs."""

from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = REPORT / "figures"
OUTPUT = REPORT / "Robust_Image_Enhancement_and_Restoration_System.docx"


def set_cell_shading(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    props.append(shading)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_table(doc, headers, rows, widths=None, font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = False
    if widths:
        for col, width in zip(table.columns, widths):
            col.width = Inches(width)
    header = table.rows[0]
    set_repeat_table_header(header)
    for cell, label in zip(header.cells, headers):
        cell.text = label
        set_cell_shading(cell, "D9E2F3")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(font_size)
    for row_data in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row_data):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(2)
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_caption(doc, text):
    paragraph = doc.add_paragraph(style="Caption")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run(text)
    paragraph.paragraph_format.keep_with_next = True


def add_figure(doc, name, caption, width=6.3):
    path = FIGURES / name
    if path.is_file():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        add_caption(doc, caption)
    else:
        doc.add_paragraph(f"[Figure unavailable: {caption}]")


def add_body(doc, text):
    p = doc.add_paragraph()
    chunks = re.split(r"(\[\[FN[1-5]\]\])", text)
    for chunk in chunks:
        match = re.fullmatch(r"\[\[FN([1-5])\]\]", chunk)
        if match:
            run = p.add_run()
            reference = OxmlElement("w:footnoteReference")
            reference.set(qn("w:id"), match.group(1))
            run._r.append(reference)
            run.font.superscript = True
        elif chunk:
            p.add_run(chunk)
    p.paragraph_format.keep_together = True
    return p


def add_native_footnotes(docx_path):
    """Add native OOXML footnotes for citation markers in the report body."""
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    office_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes"
    ET.register_namespace("w", w)
    ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")
    notes = {
        "1": "Rafael C. Gonzalez and Richard E. Woods, Digital Image Processing, 4th ed. (Pearson, 2018).",
        "2": "cszn, FFDNet repository, Kodak24 and CBSD68 image mirror, commit e787f46.",
        "3": "Li-Chongyi, Zero-DCE repository, DICM and LIME test-data mirror, commit e0f4adc.",
        "4": "Xiaojie Guo, Yu Li, and Haibin Ling, LIME: Low-Light Image Enhancement via Illumination Map Estimation, IEEE Transactions on Image Processing 26, no. 2 (2017): 982-993.",
        "5": "Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli, Image Quality Assessment: From Error Visibility to Structural Similarity, IEEE Transactions on Image Processing 13, no. 4 (2004): 600-612.",
    }
    root = ET.Element(f"{{{w}}}footnotes")
    for note_id, tag in (("-1", "separator"), ("0", "continuationSeparator")):
        note = ET.SubElement(root, f"{{{w}}}footnote", {f"{{{w}}}id": note_id})
        if note_id == "0":
            note.set(f"{{{w}}}type", "continuationSeparator")
        else:
            note.set(f"{{{w}}}type", "separator")
        p = ET.SubElement(note, f"{{{w}}}p")
        r = ET.SubElement(p, f"{{{w}}}r")
        ET.SubElement(r, f"{{{w}}}{tag}")
    for note_id, text in notes.items():
        note = ET.SubElement(root, f"{{{w}}}footnote", {f"{{{w}}}id": note_id})
        p = ET.SubElement(note, f"{{{w}}}p")
        ppr = ET.SubElement(p, f"{{{w}}}pPr")
        ET.SubElement(ppr, f"{{{w}}}pStyle", {f"{{{w}}}val": "FootnoteText"})
        r = ET.SubElement(p, f"{{{w}}}r")
        rpr = ET.SubElement(r, f"{{{w}}}rPr")
        ET.SubElement(rpr, f"{{{w}}}vertAlign", {f"{{{w}}}val": "superscript"})
        ET.SubElement(r, f"{{{w}}}footnoteRef")
        text_run = ET.SubElement(p, f"{{{w}}}r")
        t = ET.SubElement(text_run, f"{{{w}}}t", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
        t.text = " " + text

    tmp = docx_path.with_suffix(".footnotes.tmp")
    with zipfile.ZipFile(docx_path, "r") as source, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "[Content_Types].xml":
                tree = ET.fromstring(data)
                if not any(e.attrib.get("PartName") == "/word/footnotes.xml" for e in tree):
                    ET.SubElement(tree, f"{{{ct}}}Override", {
                        "PartName": "/word/footnotes.xml",
                        "ContentType": "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml",
                    })
                data = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            elif info.filename == "word/_rels/document.xml.rels":
                tree = ET.fromstring(data)
                if not any(e.attrib.get("Type") == office_rel for e in tree):
                    ids = [int(e.attrib["Id"][3:]) for e in tree if e.attrib.get("Id", "").startswith("rId") and e.attrib["Id"][3:].isdigit()]
                    ET.SubElement(tree, f"{{{rel}}}Relationship", {
                        "Id": f"rId{max(ids, default=0) + 1}",
                        "Type": office_rel,
                        "Target": "footnotes.xml",
                    })
                data = ET.tostring(tree, encoding="utf-8", xml_declaration=True)
            target.writestr(info, data)
        target.writestr("word/footnotes.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
    tmp.replace(docx_path)


def add_bullet(doc, text):
    p = doc.add_paragraph(text, style="List Bullet")
    p.paragraph_format.keep_together = True
    return p


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run._r.addnext(field)


def build():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    for style_name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Caption", "List Bullet"):
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal = doc.styles["Normal"]
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(5)
    doc.styles["Title"].font.size = Pt(18)
    doc.styles["Title"].font.bold = True
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 1"].font.color.rgb = RGBColor(0, 0, 0)
    doc.styles["Heading 2"].font.size = Pt(12)
    doc.styles["Heading 2"].font.color.rgb = RGBColor(0, 0, 0)
    doc.styles["Caption"].font.size = Pt(9)
    add_page_number(section.footer.paragraphs[0])

    # Title page
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(95)
    r = p.add_run("AN-NAJAH NATIONAL UNIVERSITY")
    r.bold = True
    r.font.size = Pt(15)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Department of Computer Engineering\nDigital Image Processing").font.size = Pt(13)
    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(65)
    p.add_run("Robust Image Enhancement and Restoration System")
    p = doc.add_paragraph(style="Subtitle")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    p.add_run("Classical methods for low-light image enhancement")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(75)
    p.add_run("Technical Project Report\n\nDecember 2026")
    add_body(doc, "This report describes the implemented project, its reproducible development experiments, the frozen processing pipeline, and held-out evaluation. It documents the included code and data; no pretrained enhancement model is used.")
    doc.add_page_break()

    # Page 2
    doc.add_heading("Abstract", level=1)
    add_body(doc, "This project implements an explainable image-enhancement system using classical digital image processing. The Streamlit interface and command-line program apply intensity transforms, spatial filters, and FFT-domain filters to uploaded RGB images. NumPy versions of histogram equalization and spatial convolution are compared with OpenCV. The included data contain 30 clean references, 20 unpaired real low-light images, and 120 controlled degradations, divided into development and held-out test sets. Three operation orders were compared on all 80 development degradations. Median filtering, gamma correction at 0.6, then luminance histogram equalization was frozen as the final order. On the 40 held-out controlled degradations, the frozen pipeline produced mean PSNR 14.9503 dB and mean SSIM 0.590510. Six unpaired real low-light test images were assessed visually and were not assigned PSNR or SSIM. A visual example shows over-brightening and amplified noise, illustrating that this simple pipeline is not a universal restoration method.")
    doc.add_heading("1. Introduction", level=1)
    add_body(doc, "Low illumination compresses useful scene intensities into a narrow dark range. Brightening can reveal details, but also makes noise more visible and can clip highlights. The system therefore exposes multiple classical operations so users can inspect their effects, choose processing order, and compare output against references when available. The methods follow standard intensity, neighborhood-filtering, and Fourier-domain concepts used in digital image processing.[[FN1]]")
    doc.add_heading("2. Problem Statement and Objectives", level=1)
    add_body(doc, "The project addresses enhancement of degraded images under varying illumination and noise, with low-light imagery as the application domain. Its objectives are to analyze RGB image statistics; implement gamma correction, contrast stretching, and histogram equalization; compare smoothing filters and frequency-domain filtering; implement two operations using NumPy; provide reproducible degradation generation; and evaluate a fixed pipeline without using test data for parameter selection.")
    doc.add_page_break()

    # Page 3
    doc.add_heading("3. Dataset and Degradation Methodology", level=1)
    add_body(doc, "The dataset contains 20 development and 10 test clean images, 14 development and 6 test real low-light images, and four controlled degradations for every clean reference. Thus, the manifest lists 80 development and 40 test controlled degradation pairs. The clean collection combines Kodak24 mirror images and six CBSD68 images from an FFDNet repository mirror; the real low-light collection is drawn from DICM and LIME samples distributed in a Zero-DCE repository mirror.[[FN2]][[FN3]][[FN4]] The fixed split is recorded in the metadata. Test data were not used to select the pipeline.")
    add_table(doc, ["Degradation", "Configured parameter", "Purpose"], [
        ("Gaussian noise", "σ = 25 intensity levels", "Additive zero-mean random perturbation"),
        ("Salt-and-pepper", "Amount = 0.05", "Replace sparse pixels with black or white"),
        ("Uneven illumination", "Strength = 0.8", "Multiply by smooth spatial light falloff"),
        ("Gaussian blur", "σ = 3", "Reduce high-frequency detail"),
    ], widths=[1.4, 1.7, 3.2])
    add_body(doc, "The generation script uses a seed and derives stable per-image/per-degradation random generators, so file ordering does not change the generated noise. The manifest links each degraded file to its clean source and records dimensions, parameters, split, and type. The included validator checks file/manifest agreement, image readability and dimensions, split consistency, near-duplicates, and paired-source split leakage.")
    doc.add_heading("4. Image Analysis", level=1)
    add_body(doc, "The analysis module plots separate red, green, and blue histograms over 256 intensity bins and reports each channel's minimum and maximum. The Streamlit page lets the user select a pixel and inspect 4-adjacent neighbors (up, down, left, right) or 8-adjacent neighbors (including diagonals). Coordinates outside the image are omitted at boundaries. These summaries help identify narrow intensity ranges and uneven channel behavior before processing.")
    doc.add_page_break()

    # Page 4
    doc.add_heading("5. Intensity Transformations and Spatial Filtering", level=1)
    add_body(doc, "Gamma correction maps normalized channel values x to x^γ. Values below one brighten darker intensities more strongly; values above one darken the image. Contrast stretching maps the observed global minimum and maximum to 0 and 255. Histogram equalization operates on the luminance channel in YCrCb, preserving the two chroma channels during remapping. These operations can change colors or amplify noise, so they are exposed as independent choices and as ordered pipeline steps.")
    add_body(doc, "Mean filtering averages a neighborhood and reduces random variation, but can blur edges. Median filtering selects the neighborhood median and is often more robust to isolated impulse noise. Gaussian filtering uses a weighted neighborhood that gives more weight to nearby pixels. The interface and CLI expose odd kernel sizes 3, 5, and 7. OpenCV's reflected border behavior is used for built-in filters; the custom convolution uses edge-value padding.")
    doc.add_heading("6. From-Scratch NumPy Implementations", level=1)
    add_body(doc, "The histogram equalizer counts 8-bit luminance samples into 256 bins, computes a cumulative distribution, subtracts the first non-zero CDF value, scales the remaining range to 0–255, and applies the lookup table. Color is reconstructed with the original chroma channels. The spatial convolution implementation accepts an odd two-dimensional kernel, pads each channel explicitly, flips the kernel in both axes, and sums each neighborhood. The current comparison uses a symmetric 3×3 Gaussian kernel, so the flipped and unflipped forms coincide. Both operations are compared against OpenCV on a development image; output PSNR and SSIM measure implementation agreement rather than restoration quality.")
    add_table(doc, ["Development image_001, 3 timing repetitions", "NumPy mean (s)", "OpenCV mean (s)", "Agreement PSNR", "Agreement SSIM"], [
        ("Histogram equalization", "0.150135", "0.005610", "∞", "1.000000"),
        ("Gaussian convolution", "7.417391", "0.004515", "51.4265 dB", "0.998752"),
    ], widths=[2.0, 1.05, 1.05, 1.15, 1.05], font_size=8)
    add_body(doc, "The NumPy convolution is intentionally transparent and slow because it loops through pixels in Python. Histogram equalization matched the OpenCV output exactly in this run; exact equality yields infinite PSNR. Timings are one run on this machine and should not be generalized to other hardware.")
    doc.add_page_break()

    # Page 5
    doc.add_heading("7. Frequency-Domain Filtering", level=1)
    add_body(doc, "The frequency module applies a two-dimensional FFT to each color channel, shifts the zero-frequency component to the center, multiplies by a circular mask, shifts back, and applies the inverse FFT. A low-pass mask keeps frequencies at radial distances less than or equal to the cutoff. A high-pass mask keeps those outside it. The cutoff is measured in pixels in the shifted frequency array, not in physical cycles per degree. The displayed spectrum uses a logarithmic magnitude scale.")
    add_body(doc, "A sharp circular boundary in the frequency mask can produce ringing near strong edges because the abrupt frequency truncation has a broad spatial response. A smaller low-pass cutoff suppresses more rapid variation and therefore removes more fine detail. The high-pass output is centered around mid-gray so signed detail can be represented in an 8-bit display image. No manual DFT is implemented; NumPy's FFT routines perform the transform.")
    add_figure(doc, "development_frequency_spectrum.png", "Figure 1. Centered log-magnitude FFT spectrum of a development input.", 5.7)
    doc.add_heading("8. System Architecture and Processing Pipeline", level=1)
    add_body(doc, "The code separates image I/O, analysis, enhancement, spatial filtering, frequency filtering, degradation generation, metrics, and pipeline orchestration under src/. The Streamlit app converts uploaded BGR bytes to RGB, lets the user select operations and parameters in order, saves each intermediate image and final output, and records JSON metadata. The independent CLI accepts an input path and ordered method names, writes the original, each step, final image, and metadata, and does not import Streamlit.")
    add_body(doc, "All intermediate images use descriptive sequence numbers; metadata records method names, parameters, timestamps, dimensions, and locations. Output folders are timestamped under outputs/, which is ignored by Git. The dataset and its metadata remain separate from generated experiment outputs.")
    doc.add_page_break()

    # Page 6
    doc.add_heading("9. Controlled Intensity and Filtering Experiments", level=1)
    add_body(doc, "Intensity comparisons used 20 clean development images in two controlled conditions: low contrast (factor 0.45) and uneven illumination (strength 0.8, seed 42). Each method was compared with the clean development reference. Results are means across images; runtime is one measured run per image and is hardware-dependent.")
    add_table(doc, ["Condition", "Method", "PSNR (dB)", "SSIM", "Runtime (s)"], [
        ("Low contrast", "Gamma, 0.6", "12.4495", "0.688076", "0.016315"),
        ("Low contrast", "Contrast stretching", "46.4080", "0.992878", "0.009385"),
        ("Low contrast", "Histogram equalization", "15.1844", "0.718685", "0.003662"),
        ("Uneven illumination", "Gamma, 0.6", "20.7123", "0.922770", "0.019176"),
        ("Uneven illumination", "Contrast stretching", "17.5105", "0.907281", "0.007778"),
        ("Uneven illumination", "Histogram equalization", "14.2802", "0.774277", "0.002633"),
    ], widths=[1.45, 1.7, 1.1, 1.0, 1.25], font_size=8)
    add_body(doc, "Contrast stretching best matched the clean references in the synthetic low-contrast condition because it reverses the global range compression used to create that input. Gamma correction scored highest for uneven illumination in this run. These scores depend on the chosen synthetic degradations; they do not imply the same ordering on natural scenes.")

    add_heading = doc.add_heading
    add_heading("Spatial filter comparison on two noise types", level=2)
    add_body(doc, "All three spatial filters were tested at 3×3, 5×5, and 7×7 on 20 development images per noise type. Values below list PSNR and SSIM in kernel order 3×3 / 5×5 / 7×7.")
    add_table(doc, ["Noise", "Filter", "PSNR by kernel (dB)", "SSIM by kernel"], [
        ("Gaussian", "Mean", "26.1965 / 25.3659 / 24.6458", "0.6180 / 0.6335 / 0.6202"),
        ("Gaussian", "Median", "25.4699 / 25.4174 / 24.9652", "0.5518 / 0.5991 / 0.6091"),
        ("Gaussian", "Gaussian", "26.5572 / 26.6989 / 26.2121", "0.6220 / 0.6719 / 0.6872"),
        ("Salt-and-pepper", "Mean", "24.8827 / 24.7918 / 24.3036", "0.5590 / 0.5881 / 0.5933"),
        ("Salt-and-pepper", "Median", "30.1941 / 27.0191 / 25.7573", "0.8737 / 0.7533 / 0.6953"),
        ("Salt-and-pepper", "Gaussian", "24.9058 / 25.5800 / 25.5133", "0.5673 / 0.6138 / 0.6408"),
    ], widths=[1.15, 1.0, 2.35, 2.0], font_size=8)
    add_body(doc, "The 3×3 median filter performed best on salt-and-pepper noise. Larger median kernels reduced that score, consistent with losing genuine detail as more pixels are replaced. On Gaussian noise the 5×5 Gaussian filter had the highest PSNR, while SSIM increased through 7×7. The full per-image table and timings are in experiments/results/filtering_development_detailed.csv.")

    doc.add_heading("Spatial versus frequency smoothing", level=2)
    add_table(doc, ["Noise", "Method", "PSNR (dB)", "SSIM", "Runtime (s)"], [
        ("Gaussian", "FFT low-pass 10", "20.6647", "0.499390", "0.138011"),
        ("Gaussian", "FFT low-pass 30", "23.4960", "0.566104", "0.134310"),
        ("Gaussian", "FFT low-pass 50", "24.6121", "0.602227", "0.140936"),
        ("Gaussian", "Best spatial: Gaussian 5×5", "26.6989", "0.671931", "0.000643"),
        ("Salt-and-pepper", "FFT low-pass 10", "20.6319", "0.500087", "0.129661"),
        ("Salt-and-pepper", "FFT low-pass 30", "23.3474", "0.558701", "0.133799"),
        ("Salt-and-pepper", "FFT low-pass 50", "24.2392", "0.572036", "0.126501"),
        ("Salt-and-pepper", "Best spatial: median 3×3", "30.1941", "0.873736", "0.000522"),
    ], widths=[1.15, 2.3, 1.0, 0.9, 1.2], font_size=7)
    add_body(doc, "Increasing the low-pass cutoff retained more detail and improved these reference scores, but FFT filtering was slower than the best spatial option in this run. The detailed CSV records every tested method, cutoff, and runtime. These single-pass timings are illustrative rather than hardware-independent.")
    doc.add_page_break()

    # Page 7
    doc.add_heading("10. Experimental Methodology", level=1)
    add_body(doc, "Pipeline selection used development pairs only. Three orders used the same operations and parameters: (1) gamma 0.6, median 3×3, equalization; (2) median 3×3, gamma 0.6, equalization; and (3) equalization, gamma 0.6, median 3×3. Each result was compared with its paired clean image using PSNR and RGB SSIM, two full-reference image quality measures.[[FN5]] Runtime was measured with a monotonic high-resolution timer. The final choice was frozen before test evaluation. The comparison script and per-image CSV are included in experiments/.")
    add_table(doc, ["Development order, n = 80", "Mean PSNR (dB)", "Mean SSIM", "Mean runtime (s/image)"], [
        ("1. Gamma → median → equalization", "14.5058", "0.579491", "0.052879"),
        ("2. Median → gamma → equalization (frozen)", "14.5058", "0.579491", "0.051986"),
        ("3. Equalization → gamma → median", "12.7597", "0.586939", "0.054021"),
    ], widths=[3.1, 1.1, 1.0, 1.35], font_size=8)
    add_body(doc, "Orders 1 and 2 had the same mean PSNR and SSIM at the shown precision. Pipeline 2 was retained as the preliminary candidate and had a slightly lower measured mean runtime in this development run. The difference is small and changed direction in a repeated run, so runtime does not establish a robust advantage. Pipeline 3 had higher mean SSIM but substantially lower mean PSNR, showing that one metric alone does not determine the preferred result.")
    add_figure(doc, "development_before_after.png", "Figure 2. Clean reference, controlled uneven-illumination input, and frozen pipeline output for development image_001.", 6.2)
    doc.add_page_break()

    # Page 7
    doc.add_heading("11. Frozen Pipeline Test Results", level=1)
    add_body(doc, "After selection on development data, the fixed median → gamma → equalization pipeline was evaluated on the 40 paired held-out controlled degradations (10 per type). The per-image results are provided in experiments/results/frozen_pipeline_test.csv. Mean runtime is based on one processing pass per image and varies with the machine and system load.")
    add_table(doc, ["Held-out degradation", "Images", "Mean PSNR (dB)", "Mean SSIM", "Mean runtime (s)"], [
        ("Blur", "10", "14.8795", "0.523331", "0.046517"),
        ("Gaussian noise", "10", "15.4282", "0.440015", "0.042594"),
        ("Salt-and-pepper", "10", "15.7050", "0.698010", "0.045532"),
        ("Uneven illumination", "10", "13.7884", "0.700684", "0.045678"),
        ("Overall", "40", "14.9503", "0.590510", "0.045080"),
    ], widths=[1.65, 0.6, 1.3, 1.05, 1.35], font_size=8)
    add_body(doc, "The controlled results show different behavior by degradation. Salt-and-pepper and uneven illumination have higher mean SSIM than Gaussian noise, while the Gaussian-noise group has the lowest SSIM. The pipeline is not a deblurring algorithm; its score on the blur subset is not evidence that lost detail was recovered. These averages summarize this small dataset and should be interpreted alongside visual examples.")
    add_figure(doc, "development_rgb_histograms.png", "Figure 3. RGB histograms before and after processing the development uneven-illumination example.", 6.0)
    doc.add_page_break()

    # Page 8
    doc.add_heading("12. Discussion, Limitations, and Failure Cases", level=1)
    add_body(doc, "On the displayed development example, the frozen pipeline brightens the image and restores visibility in the darker region. It also changes the tonal distribution strongly. In the unpaired real low-light test example, the same fixed operations produce visibly excessive brightening, amplified noise, and clipped highlights. This is a documented failure case, not a parameter adjustment: the test image was only viewed after the pipeline was frozen. No clean reference exists for this real image, so no PSNR or SSIM is reported.")
    add_figure(doc, "real_low_light_test_visual_only.png", "Figure 4. Visual-only held-out real low-light example. No clean reference is available; no full-reference score is reported.", 6.2)
    add_bullet(doc, "The synthetic degradation set is small and cannot represent every sensor, exposure, color pipeline, or real noise distribution.")
    add_bullet(doc, "Gamma correction and global equalization can over-brighten images and amplify noise; fixed smoothing can remove texture and edges.")
    add_bullet(doc, "The high-pass visualization encodes signed detail around mid-gray; it should be interpreted as a frequency experiment, not a natural-color enhancement.")
    add_bullet(doc, "Dataset source metadata explicitly marks image licenses unverified. The mirror files are processed or re-encoded copies; redistribution requires checking original terms.")
    add_bullet(doc, "The dataset manifest attributes DICM to Lee et al. (2012), but does not provide a complete bibliographic record. The source CSV and repository mirror are cited; the original attribution needs confirmation before formal publication.")
    doc.add_heading("Streamlit Interface Screenshot", level=2)
    placeholder = doc.add_table(rows=1, cols=1)
    placeholder.style = "Table Grid"
    cell = placeholder.cell(0, 0)
    cell.text = "SCREENSHOT PLACEHOLDER\nNo Streamlit screenshot was captured for this report. Replace this box with a genuine screenshot of the running application before submission if required."
    set_cell_shading(cell, "F2F2F2")
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in paragraph.runs:
            run.bold = True
            run.font.size = Pt(10)
    doc.add_page_break()

    # Page 9
    doc.add_heading("13. Conclusion", level=1)
    add_body(doc, "The project now provides a complete classical processing workflow: analysis, intensity transformations, spatial and FFT filtering, NumPy implementations, reproducible degradations, an ordered Streamlit pipeline, an independent CLI, and a frozen test-evaluation page. Development results selected median filtering, gamma correction at 0.6, and luminance histogram equalization in that order. The held-out controlled test results and a real-image visual failure case are documented without using test data to tune the pipeline.")
    add_body(doc, "The results support the system as an educational comparison tool and a baseline for low-light processing. They do not establish general-purpose restoration performance. Future work should validate source-image licenses, collect actual interface screenshots, and develop and select a more robust method using additional development data before conducting any new held-out evaluation.")
    doc.add_heading("AI-Assisted Work Disclosure", level=2)
    add_body(doc, "AI assistance was used to inspect and modify the classical image-processing code, create reproducible experiment scripts, analyze outputs, and draft this report. No pretrained enhancement model was used. The students must review every result, understand and reproduce the work, and complete the individual contribution statement with their actual names and contributions before submission.")
    doc.add_heading("References", level=1)
    refs = [
        "Gonzalez, Rafael C., and Richard E. Woods. Digital Image Processing. 4th ed. Pearson, 2018.",
        "Guo, Xiaojie, Yu Li, and Haibin Ling. “LIME: Low-Light Image Enhancement via Illumination Map Estimation.” IEEE Transactions on Image Processing 26, no. 2 (2017): 982–993. https://doi.org/10.1109/TIP.2016.2639450.",
        "Wang, Zhou, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. “Image Quality Assessment: From Error Visibility to Structural Similarity.” IEEE Transactions on Image Processing 13, no. 4 (2004): 600–612. https://doi.org/10.1109/TIP.2003.819861.",
        "OpenCV. “Image Filtering Using Convolution in OpenCV.” https://opencv.org/image-filtering-using-convolution-in-opencv/.",
        "cszn. FFDNet repository, Kodak24 and CBSD68 test image mirror, commit e787f46. https://github.com/cszn/FFDNet/tree/e787f46df2f374ff3591186706229cb9a0591fea/testsets.",
        "Li, Chongyi, et al. Zero-DCE repository, DICM and LIME test-data mirror, commit e0f4adc. https://github.com/Li-Chongyi/Zero-DCE/tree/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/data/test_data.",
        "An-Najah National University, Computer Engineering Department. Low_Light_Dataset metadata: dataset_manifest.csv, dataset_sources.csv, split_information.txt, and accompanying dataset README. Project files, accessed December 2026.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.keep_together = True
    doc.core_properties.title = "Robust Image Enhancement and Restoration System"
    doc.core_properties.subject = "Digital Image Processing technical report"
    doc.core_properties.author = "Computer Engineering Department, An-Najah National University"
    REPORT.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    add_native_footnotes(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
