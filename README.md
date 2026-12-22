# Task-Aware Saliency-Guided Adaptive Image Compression Using Object Detection

An experimental framework for **task-aware image compression** that uses object detection to preserve important image regions while applying stronger compression to less relevant areas.

## Overview

Traditional image compression methods generally apply a uniform compression strategy across an image, regardless of the importance of its contents to downstream machine vision tasks.

This project explores an adaptive compression approach that uses object detection to identify important regions and allocate different quantization strengths to different image blocks.

Using **YOLOv8n**, the system generates a saliency map that guides block-level quantization. Important regions receive smaller quantization steps to preserve more details, while less important regions are compressed more aggressively.

The project implements and evaluates two adaptive quantization strategies alongside a uniform baseline codec.

## Key Features

- Object detection using **YOLOv8n**.
- Detection-based saliency map generation.
- Block-level importance estimation using 8×8 image blocks.
- Three-level and four-level discrete saliency maps.
- Adaptive quantization based on regional importance.
- Custom Encoder and Decoder with side-information support.
- Uniform quantization baseline for comparison.
- Batch image compression and reconstruction.
- Evaluation against JPEG and WebP.

## System Pipeline

The proposed framework consists of the following stages:

1. **Object Detection:** YOLOv8n detects objects and produces bounding boxes, class labels, and confidence scores.
2. **Saliency Map Generation:** Detection results are converted into a continuous importance map. Importance gradually decreases with distance from detected objects.
3. **Block-Level Analysis:** The image is divided into 8×8 blocks, and an importance value is calculated for each block.
4. **Adaptive Quantization:** Each block is assigned a quantization level according to its importance.
5. **Encoding:** A custom encoder compresses the image and stores the information required for reconstruction, including side information.
6. **Decoding:** A dedicated decoder reconstructs the image without rerunning the object detection model.
7. **Evaluation:** Reconstructed images are evaluated in terms of visual quality, compression rate, and object detection performance.

## Compression Methods

Three codec configurations are implemented:

| Method | Description |
|---|---|
| Baseline Codec | Uniform quantization across all image blocks. |
| 3-Level Adaptive Codec | Three discrete importance levels determine quantization strength. |
| 4-Level Adaptive Codec | Four discrete importance levels provide finer control over quantization. |

Two types of saliency maps are also investigated:

- **Detector Map:** Generated using predictions from YOLOv8n.
- **Oracle Map:** Generated using ground-truth annotations and used as a reference for analysis and comparison.

The Oracle Map is intended for experimental analysis rather than normal inference.

## Dataset

The project uses the **COCO 2017 validation dataset (val2017)**.

- A fixed subset of 500 images is selected for evaluation.
- Ground-truth annotations are used for object detection evaluation and Oracle saliency map generation.
- The dataset is used for evaluation, not model training.

Due to its size, the original dataset images and unnecessary annotation files are excluded from the Git repository.

## Repository Structure

```text
Task-Aware-Image-Compression/
│
├── configs/                  # Experiment configurations
├── data/
│   ├── coco/                 # COCO dataset and annotations
│   └── splits/               # Fixed evaluation image IDs
│
├── docs/                     # Project documentation
├── mmc_codecs/
│   ├── base_codec.py         # Uniform baseline codec
│   └── adaptive_codec.py     # Adaptive compression codec
│
├── notebooks/                # Experimental notebooks
├── report/                   # Project report
├── results/
│   ├── saliency_maps/        # Generated importance maps
│   ├── csvs/                 # Evaluation tables
│   ├── plots/                # Result visualizations
│   ├── figures/              # Experimental figures
│   └── metrics/              # Evaluation metrics
│
├── scripts/                  # Encoding and decoding scripts
├── src/                      # Supporting source code
│
├── .gitignore
├── requirements.txt
├── adaptive_jpeg_webp_summary.csv
└── README.md
```

*Note: Generated images, model weights, large dataset files, and temporary outputs are not included in the repository.*

## Technologies

- **Python 3.12.4**
- **PyTorch** – Deep learning framework.
- **Ultralytics YOLOv8** – Object detection.
- **NumPy** – Numerical computation and image processing.
- **OpenCV & Pillow** – Image processing.
- **Pandas** – Experimental data analysis.
- **Matplotlib** – Visualization.
- **pycocotools** – COCO evaluation.
- **scikit-image** – Image quality metrics (PSNR and SSIM).

## Installation

Clone the repository:

```bash
git clone https://github.com/MelShiaa/Task-Aware-Image-Compression.git

cd Task-Aware-Image-Compression
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install numpy pandas matplotlib pillow opencv-python scikit-image ultralytics pycocotools
```

Install PyTorch and torchvision according to your hardware and CUDA configuration using the official instructions:

https://pytorch.org/get-started/locally/

**Note:** The dependency list above describes the libraries used by the project. The `requirements.txt` file should be populated with the verified project dependencies before using `pip install -r requirements.txt`.

## Dataset Setup

Download the COCO 2017 validation images and annotations from:

https://cocodataset.org/#download

Place the downloaded files in the following structure:

```text
data/
└── coco/
    ├── annotations/
    │   └── instances_val2017.json
    └── val2017/
        ├── 000000000139.jpg
        └── ...
```

The fixed evaluation subset is maintained separately under `data/splits/`.

## Running the Project

The project provides separate components for the baseline and adaptive codecs, along with encoding and decoding scripts.

The main implementation is organized as follows:

- `mmc_codecs/base_codec.py` – Baseline codec.
- `mmc_codecs/adaptive_codec.py` – Adaptive codec.
- `scripts/` – Batch encoding and decoding workflows.
- `notebooks/` – Experimental analysis, validation, and result visualization.

Run the relevant scripts from the repository root after configuring the dataset paths and experiment settings.

## Evaluation Metrics

The proposed methods are evaluated using three main aspects:

| Category | Metrics |
|---|---|
| Compression Efficiency | BPP, Compression Ratio, File Size |
| Visual Quality | PSNR, SSIM, MSE |
| Machine Vision Performance | Precision, Recall, mAP |

Comparisons are performed against the baseline codec, JPEG, and WebP.

In addition to comparisons at identical quality settings, rate-matched comparisons are conducted to provide a fairer evaluation of object detection performance at similar bitrates.

## Experimental Findings

Experiments on the selected 500-image COCO validation subset indicate that:

- Adaptive quantization can improve object detection performance over uniform quantization at certain bitrate points.
- The three-level and four-level approaches show different trade-offs depending on the selected quality setting.
- In one reported comparison, the four-level adaptive method achieved a slightly higher mAP with approximately 4.1% lower bitrate than the baseline codec.
- Visual quality metrics (PSNR and SSIM) are generally lower for adaptive compression, reflecting the non-uniform allocation of image quality.
- The adaptive approach does not consistently outperform JPEG or WebP across all tested conditions.

These findings suggest that task-aware compression can provide benefits for machine vision applications, although its effectiveness depends on bitrate, saliency representation, and quantization configuration.

## Limitations

- Evaluation is limited to a fixed subset of 500 COCO validation images.
- Saliency generation depends on YOLOv8n detection accuracy.
- Missed or incorrectly detected objects can affect regional importance estimation.
- The experiments cover a limited number of quantization levels and quality settings.
- Adaptive compression does not guarantee better performance at every bitrate.

## Future Work

Potential directions for further research include:

- Improving saliency map generation.
- Evaluating additional object detection models.
- Testing larger and more diverse datasets.
- Optimizing quantization level assignment.
- Reducing side-information overhead.
- Extending the framework to other machine vision tasks.

## Authors

**Melika Asgharnazhad**  
**Arshia Amoozad**

Computer Engineering – University of Mazandaran

Course: Multimedia Systems

---

**Project Type:** Academic Research Project  
**Topic:** Task-Aware Image Compression and Computer Vision
