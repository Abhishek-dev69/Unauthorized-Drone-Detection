# Unauthorized Drone Detection

This repository contains a lightweight GitHub-ready version of an unauthorized drone detection project built with YOLOv8 assets and labeled drone images.

## What is included

- `data.yaml` with the original dataset metadata
- `test/` sample images and labels
- `runs/detect/train3/weights/best.pt` trained model weights
- `runs/detect/train3/results.csv` training metrics

## What is not included

The original `train/` and `valid/` image folders are very large (about 20+ GB together), so they are intentionally excluded from this GitHub version to keep the repository pushable and easy to browse.

## Project structure

```text
Unauthorized-Drone-Detection/
|- data.yaml
|- test/
|  |- images/
|  |- labels/
|- runs/detect/train3/
|  |- results.csv
|  |- weights/best.pt
```

## Quick inference example

After installing Ultralytics YOLO locally:

```bash
yolo predict model=runs/detect/train3/weights/best.pt source=test/images
```

## Dataset source

The dataset metadata in `data.yaml` points to the original Roboflow project:

- Workspace: `tracker-qjlj1`
- Project: `drones_new`
- Version: `4`
- License: `CC BY 4.0`

Original dataset reference:
[https://universe.roboflow.com/tracker-qjlj1/drones_new/dataset/4](https://universe.roboflow.com/tracker-qjlj1/drones_new/dataset/4)
