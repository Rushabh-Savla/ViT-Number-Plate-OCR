# ViT_NPR --- Vision Transformer Based Number Plate OCR

> **A high-performance Automatic Number Plate Recognition (ANPR) OCR
> framework built on Compact Convolutional Transformers (CCT),
> supporting end-to-end training, validation, inference
> and reproducible experimentation with DVC.**

------------------------------------------------------------------------

## Overview

ViT_NPR is a deep-learning OCR project for recognizing text from cropped
vehicle license plate images. It extends the Fast Plate OCR framework
with a configurable Vision Transformer / Compact Convolutional
Transformer architecture, custom training pipeline, configuration-driven
experiments, Docker integration, and
reproducible experiment management.

The repository is designed for both research and production workflows.

------------------------------------------------------------------------

## Features

-   Vision Transformer / Compact Convolutional Transformer OCR
-   End-to-end training pipeline
-   Configuration-driven experiments
-   Custom losses and metrics
-   Batch inference
-   Keras inference
-   Docker support
-   DVC-compatible experiment workflow
-   Modular project structure
-   GPU acceleration with TensorFlow

------------------------------------------------------------------------

## Repository Structure

``` text
fast_plate_ocr/
├── config/
├── fast_plate_ocr/
│   ├── cli/
│   ├── core/
│   ├── inference/
│   ├── train/
│   └── utilities/
├── models/
├── docs/
└── tests/
```

------------------------------------------------------------------------

## Installation

### Clone

``` bash
git clone <repository-url>
cd fast-plate-ocr
```

### Install

``` bash
pip install -e .
```
------------------------------------------------------------------------
# Docker

The project includes Docker support to provide a reproducible training and inference environment.

## Build Docker Image

```bash
docker build -t vit_npr .
```

## Run Container

```bash
docker run --gpus all \
    -it \
    -v $(pwd):/workspace \
    vit_npr
```

## Run Existing Container

```bash
docker start -ai <container_name>
```

## Docker Compose

```bash
docker compose up
```

or

```bash
docker-compose up
```

## Verify Installation

```bash
python -m fast_plate_ocr.cli.train --help
```

Inside the container all project dependencies including TensorFlow,
OpenCV, ONNX Runtime and CUDA libraries are preconfigured.

------------------------------------------------------------------------

## Dataset

Training annotations are CSV-based.

Typical columns include:

  Column   Description
  -------- -------------------------
  image    Relative image path
  label    Ground-truth plate text

Compatibility logic maps these to the internal names used by the
training pipeline.

------------------------------------------------------------------------

## Training

Example:

``` bash
python -m fast_plate_ocr.cli.train \
    --annotations ../data_config/train.csv \
    --val-annotations ../data_config/val.csv \
    --model-config-file models/cct_s_v2.yaml \
    --plate-config-file config/latin_plate_config_v2.yaml \
    --epochs 150 \
    --batch-size 16
```

------------------------------------------------------------------------

## Validation

``` bash
python -m fast_plate_ocr.cli.valid
```

------------------------------------------------------------------------

## Inference

### TensorFlow/Keras

``` bash
python -m fast_plate_ocr.inference.plate_recognizer \
    --image image.jpg \
    --model-path checkpoints/best.keras \
    --plate-config config/latin_plate_config_v2.yaml
```

------------------------------------------------------------------------

## Configuration

Important configuration files:

-   `models/*.yaml`
-   `config/latin_plate_config_v2.yaml`

These define:

-   vocabulary
-   image size
-   transformer settings
-   sequence length
-   optimizer behaviour

------------------------------------------------------------------------

## Project Workflow

``` text
Dataset
   │
   ▼
CSV Annotations
   │
   ▼
Preprocessing
   │
   ▼
Training
   │
   ▼
Best Checkpoint
   │
   └── TensorFlow Inference
```

------------------------------------------------------------------------

## Troubleshooting

-   Ensure `pip install -e .` has been run.
-   Run inference using `python -m fast_plate_ocr...` to preserve
    package imports.
-   Verify model and plate configuration paths.
-   Use `compile=False` when loading models for inference.

------------------------------------------------------------------------

## Future Work

-   Quantization
-   TensorRT optimization
-   Beam-search decoding
-   Multilingual OCR
-   Region prediction
-   Mobile deployment

------------------------------------------------------------------------

## License

Refer to the repository license.

------------------------------------------------------------------------

## Acknowledgements

Built upon the Fast Plate OCR ecosystem and customized for Vision
Transformer--based OCR experimentation.
