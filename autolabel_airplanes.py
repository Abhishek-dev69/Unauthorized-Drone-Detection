from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-label airplane images with a pretrained YOLO model."
    )
    parser.add_argument("--input", type=Path, default=Path("Airplane"))
    parser.add_argument("--output", type=Path, default=Path("Airplane/labels_auto"))
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--predict-conf", type=float, default=0.25)
    parser.add_argument("--min-airplane-conf", type=float, default=0.60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-labels", type=int, default=1200)
    return parser.parse_args()


def image_sources(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def batched(items: list[Path], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    images = image_sources(args.input)
    model = YOLO(args.model)

    stats = Counter(
        {
            "images_seen": 0,
            "labels_written": 0,
            "boxes_written": 0,
            "skipped_no_airplane": 0,
            "skipped_other_class": 0,
        }
    )

    for image_batch in batched(images, args.batch):
        results = model.predict(
            source=[str(path) for path in image_batch],
            conf=args.predict_conf,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            verbose=False,
        )

        for image_path, result in zip(image_batch, results):
            stats["images_seen"] += 1
            label_lines: list[str] = []
            skip_other_class = False

            if result.boxes is None or len(result.boxes) == 0:
                stats["skipped_no_airplane"] += 1
                continue

            xywhn = result.boxes.xywhn.tolist()
            classes = result.boxes.cls.tolist()
            confidences = result.boxes.conf.tolist()

            for box, cls_id, confidence in zip(xywhn, classes, confidences):
                class_name = result.names[int(cls_id)]
                confidence = float(confidence)
                if class_name != "airplane" and confidence >= args.min_airplane_conf:
                    skip_other_class = True
                    break
                if class_name == "airplane" and confidence >= args.min_airplane_conf:
                    x, y, w, h = (float(value) for value in box)
                    label_lines.append(f"2 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

            if skip_other_class:
                stats["skipped_other_class"] += 1
                continue

            if not label_lines:
                stats["skipped_no_airplane"] += 1
                continue

            label_path = args.output / f"{image_path.stem}.txt"
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            stats["labels_written"] += 1
            stats["boxes_written"] += len(label_lines)

            if stats["images_seen"] % 500 == 0:
                print(
                    f"progress: {stats['images_seen']} images, "
                    f"{stats['labels_written']} labels, {stats['boxes_written']} boxes",
                    flush=True,
                )

            if stats["labels_written"] >= args.max_labels:
                break

        if stats["labels_written"] >= args.max_labels:
            break

    print("Auto-label complete.")
    for key in (
        "images_seen",
        "labels_written",
        "boxes_written",
        "skipped_no_airplane",
        "skipped_other_class",
    ):
        print(f"{key}: {stats[key]}")


if __name__ == "__main__":
    main()
