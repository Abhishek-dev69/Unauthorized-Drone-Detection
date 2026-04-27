# Unauthorized Drone Detection Review Report

## 1. Project Idea

The goal of this project is to detect **unauthorized drones** in sky images and videos using YOLO-based object detection.

The original project was a **single-class detector** trained only on drone data. That setup works, but it has an important weakness:

- birds and airplanes can look like drones from a distance
- a model trained only on drone images can produce false positives on other flying objects

To improve the review version, I extended the project with:

- a labeled **bird** dataset
- an **airplane** image dataset used as hard negatives
- a new training pipeline
- a review demo frontend

## 2. Dataset Audit From Current Folder

### Original drone dataset

- `train`: 21,168 drone boxes
- `valid`: 1,795 drone boxes
- `test`: 1,124 drone boxes
- Current class setup in [data.yaml](/Users/admin36/Desktop/Unauthorized-Drone-Detection/data.yaml): only `drone`

### Added bird dataset

- Folder: `bird/`
- Images: `950`
- Label format: YOLO
- Original label id in source files: `24`
- These labels are remapped to class `1` (`bird`) in the review dataset

### Added airplane dataset

- Folder: `Airplane/`
- Images: `6538`
- Labels: not available

Because the airplane dataset does **not** contain bounding-box annotations, it cannot be used as a true airplane detection class in one day. Instead, it is used as **hard negative data** so the model learns that many airplane images should produce **no drone detection**.

## 3. Review Model Strategy

The review build uses a practical strategy that matches the available data:

- `drone` is the main alert class
- `bird` is added as a second detection class
- `airplane` images are added with **empty label files** as no-drone examples

This gives a strong ML explanation:

1. **Transfer learning**
   Start from an existing YOLO checkpoint instead of training from scratch.
2. **Data curation**
   Clean and combine data from three sources.
3. **Label remapping**
   Convert bird labels from source class `24` to project class `1`.
4. **Hard negative mining**
   Use airplane images without drone labels to reduce false positives.
5. **Train / validation / test separation**
   Preserve evaluation discipline instead of mixing all images together.

## 4. Why This Is Better Than The Original Version

The older version only learned:

- drone
- background

The review version learns:

- drone
- bird
- airplane-like scenes with **no drone**

This is important because in real surveillance scenes the system must answer:

- Is this really a drone?
- Is this a bird?
- Is this another flying object that should **not** trigger an alert?

## 5. Files Added For Review

- [prepare_review_dataset.py](/Users/admin36/Desktop/Unauthorized-Drone-Detection/prepare_review_dataset.py)
  Builds a smaller review dataset from drone + bird + airplane sources.
- [data_review.yaml](/Users/admin36/Desktop/Unauthorized-Drone-Detection/data_review.yaml)
  YOLO dataset config for the review model.
- [train_review_model.py](/Users/admin36/Desktop/Unauthorized-Drone-Detection/train_review_model.py)
  Fine-tunes the detector on the review dataset.
- [app.py](/Users/admin36/Desktop/Unauthorized-Drone-Detection/app.py)
  Streamlit demo frontend for image/video prediction.

## 6. Training Workflow

### Step 1: Prepare the review dataset

```bash
python3 prepare_review_dataset.py
```

This creates:

- `review_dataset/images/train|val|test`
- `review_dataset/labels/train|val|test`
- `review_dataset/SUMMARY.md`
- `review_dataset/dataset_summary.json`

### Actual review dataset produced on April 27, 2026

- `train`: 4250 images
  - 2400 drone images
  - 650 bird images
  - 1200 airplane hard-negative images
- `val`: 750 images
  - 400 drone images
  - 150 bird images
  - 200 airplane hard-negative images
- `test`: 750 images
  - 400 drone images
  - 150 bird images
  - 200 airplane hard-negative images

### Step 2: Train the review model

```bash
python3 train_review_model.py --epochs 3 --imgsz 512 --batch 8
```

Default training behavior:

- base model: existing `runs/detect/train3/weights/best.pt` if present
- fallback model: `yolov8n.pt`
- project output: `runs/review/drone_bird_hard_negatives`

### Actual quick training run completed on April 27, 2026

Command used:

```bash
python3 train_review_model.py --epochs 1 --imgsz 416 --batch 8 --workers 2 --device cpu --name review_ready_v1
```

Validation result from the generated review model:

- overall precision: `0.602`
- overall recall: `0.482`
- overall mAP@50: `0.506`
- overall mAP@50-95: `0.291`
- drone mAP@50: `0.803`
- drone recall: `0.834`
- bird mAP@50: `0.209`

Interpretation:

- the model is already strong on the **drone** class after one quick review epoch
- the **bird** class is still weak and needs more fine-tuning epochs
- even this first run is enough to show a meaningful ML improvement path for the review

### Follow-up fine-tuning run

Command used:

```bash
python3 train_review_model.py --model runs/detect/runs/review/review_ready_v1/weights/best.pt --epochs 2 --imgsz 416 --batch 8 --workers 2 --device cpu --name review_ready_v2
```

Validation result from the improved review model:

- overall precision: `0.689`
- overall recall: `0.570`
- overall mAP@50: `0.615`
- overall mAP@50-95: `0.362`
- drone mAP@50-95: `0.514`
- bird mAP@50-95: `0.210`

This is the stronger checkpoint to use for the demo:

- model path: `runs/detect/runs/review/review_ready_v2/weights/best.pt`

### Step 3: Run the frontend demo

```bash
streamlit run app.py
```

## 7. Machine Learning Concepts Covered

This project now clearly demonstrates the following ML concepts:

- supervised learning
- object detection
- transfer learning
- label preprocessing
- negative sampling / hard negatives
- class confusion reduction
- train/validation/test splitting
- inference thresholding
- model evaluation with precision, recall, mAP, and false positive analysis

## 8. Expected Evaluation Discussion

During review, I should evaluate:

- Precision: how many predicted drones are actually drones
- Recall: how many real drones are detected
- mAP: overall object detection quality
- False positives on bird images
- False positives on airplane images

The most important practical metric for this project is:

- **Does the system reduce false drone alerts on birds and airplanes?**

## 9. Honest Limitation

The airplane dataset is currently **unlabeled** for object detection, so airplane is not yet a full positive detection class.

That means the current review version is:

- stronger than the original project
- realistic and defensible
- not yet a full multi-class flying-object detector

Future work:

- annotate airplane boxes
- add helicopter and balloon datasets
- train a full multi-class detector
- add temporal tracking across video frames

## 10. What To Say In The Review

You can explain it like this:

1. The original model detected only drones, so it could confuse birds or airplanes with drones.
2. I improved the project by adding a bird detection dataset and an airplane hard-negative dataset.
3. Bird labels were remapped into the project’s class system.
4. Airplane images were used as no-drone examples because bounding-box labels were not available.
5. The final alert logic still triggers **only** for the `drone` class.
6. This makes the system more realistic for unauthorized drone monitoring.

## 11. Demo Flow For Tomorrow

1. Show the project structure.
2. Open `data.yaml` and explain the original single-class model.
3. Open `PROJECT_REVIEW_REPORT.md` and explain the improvement strategy.
4. Run `prepare_review_dataset.py`.
5. Show `review_dataset/SUMMARY.md`.
6. Run or show `train_review_model.py`.
7. Launch `streamlit run app.py`.
8. Upload a drone image and show the alert.
9. Upload a bird or airplane image and explain reduced false positives.

## 12. Final Conclusion

This project is no longer just a basic drone detector. It is now a more thoughtful ML system that:

- uses transfer learning
- improves the dataset design
- addresses false positives
- includes a demo frontend
- follows a review-friendly machine learning workflow
