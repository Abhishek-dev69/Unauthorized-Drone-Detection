from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the review-ready drone detector.")
    parser.add_argument("--data", default="data_review.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/review")
    parser.add_argument("--name", default="drone_bird_hard_negatives")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=1)
    return parser.parse_args()


def choose_model(user_choice: str | None) -> str:
    if user_choice:
        return user_choice

    candidates = [
        Path("runs/detect/train3/weights/best.pt"),
        Path("yolov8n.pt"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "yolov8n.pt"


def main() -> None:
    args = parse_args()
    model_path = choose_model(args.model)
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} does not exist. Run prepare_review_dataset.py first and keep data_review.yaml in the repo root."
        )

    model = YOLO(model_path)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        pretrained=True,
        optimizer="auto",
        patience=args.patience,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        close_mosaic=args.close_mosaic,
        cache=False,
        plots=True,
        exist_ok=True,
    )

    print("Training complete.")
    print(f"Model source: {model_path}")
    print(f"Run directory: {Path(args.project, args.name).resolve()}")
    print(results)


if __name__ == "__main__":
    main()
