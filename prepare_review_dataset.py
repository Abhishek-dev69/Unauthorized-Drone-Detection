from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a review-friendly YOLO dataset with drone, bird, and airplane classes."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("review_dataset"))
    parser.add_argument("--drone-train", type=int, default=2200)
    parser.add_argument("--drone-val", type=int, default=350)
    parser.add_argument("--drone-test", type=int, default=350)
    parser.add_argument("--bird-train", type=int, default=760)
    parser.add_argument("--bird-val", type=int, default=95)
    parser.add_argument("--bird-test", type=int, default=95)
    parser.add_argument("--bird-repeat", type=int, default=2)
    parser.add_argument("--airplane-train", type=int, default=800)
    parser.add_argument("--airplane-val", type=int, default=100)
    parser.add_argument("--airplane-test", type=int, default=100)
    return parser.parse_args()


def hard_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def reset_output_root(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def sample_items(items: list[Path], limit: int, rng: random.Random) -> list[Path]:
    if limit >= len(items):
        chosen = list(items)
    else:
        chosen = rng.sample(items, limit)
    chosen.sort()
    return chosen


def drone_sources(split: str) -> list[tuple[Path, Path]]:
    image_dir = Path(split) / "images"
    label_dir = Path(split) / "labels"
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
    return pairs


def bird_sources() -> list[tuple[Path, Path]]:
    image_dir = Path("bird")
    label_dir = Path("bird/labels")
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
    return pairs


def airplane_sources() -> list[tuple[Path, Path]]:
    image_dir = Path("Airplane")
    pairs: list[tuple[Path, Path]] = []
    label_dirs = [Path("Airplane/labels_auto_chunked"), Path("Airplane/labels_auto")]
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        for label_dir in label_dirs:
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                pairs.append((image_path, label_path))
                break
    return pairs


def write_text(dst: Path, content: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")


def remap_bird_labels(label_path: Path) -> str:
    lines = []
    for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        parts[0] = "1"
        lines.append(" ".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")


def remap_airplane_labels(label_path: Path) -> str:
    lines = []
    for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        parts[0] = "2"
        lines.append(" ".join(parts))
    return "\n".join(lines) + ("\n" if lines else "")


def add_drone_subset(
    split: str,
    output_root: Path,
    limit: int,
    rng: random.Random,
    stats: dict[str, dict[str, int]],
) -> None:
    pairs = drone_sources(split)
    selected = sample_items([image for image, _ in pairs], limit, rng)
    pair_lookup = {image: label for image, label in pairs}
    summary_key = "val" if split == "valid" else split
    for image_path in selected:
        label_path = pair_lookup[image_path]
        out_name = f"drone_{split}_{image_path.name}"
        hard_link_or_copy(image_path, output_root / "images" / summary_key / out_name)
        write_text(
            output_root / "labels" / summary_key / f"drone_{split}_{image_path.stem}.txt",
            label_path.read_text(encoding="utf-8", errors="ignore"),
        )
        stats[summary_key]["images"] += 1
        stats[summary_key]["drone_images"] += 1
        stats[summary_key]["drone_boxes"] += sum(
            1 for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()
        )


def split_random_pairs(
    pairs: list[tuple[Path, Path]],
    train_count: int,
    val_count: int,
    test_count: int,
    rng: random.Random,
) -> dict[str, list[tuple[Path, Path]]]:
    selected = sample_items([image for image, _ in pairs], train_count + val_count + test_count, rng)
    pair_lookup = {image: label for image, label in pairs}
    selected_pairs = [(image, pair_lookup[image]) for image in selected]
    return {
        "train": selected_pairs[:train_count],
        "val": selected_pairs[train_count : train_count + val_count],
        "test": selected_pairs[train_count + val_count : train_count + val_count + test_count],
    }


def add_bird_subset(
    output_root: Path,
    train_count: int,
    val_count: int,
    test_count: int,
    train_repeat: int,
    rng: random.Random,
    stats: dict[str, dict[str, int]],
) -> None:
    splits = split_random_pairs(bird_sources(), train_count, val_count, test_count, rng)
    for split, pairs in splits.items():
        repeats = train_repeat if split == "train" else 1
        for image_path, label_path in pairs:
            bird_label_text = remap_bird_labels(label_path)
            bird_box_count = sum(1 for line in bird_label_text.splitlines() if line.strip())
            for repeat_idx in range(repeats):
                suffix = f"_r{repeat_idx + 1}" if repeats > 1 else ""
                out_name = f"bird{suffix}_{image_path.name}"
                hard_link_or_copy(image_path, output_root / "images" / split / out_name)
                write_text(
                    output_root / "labels" / split / f"bird{suffix}_{image_path.stem}.txt",
                    bird_label_text,
                )
                stats[split]["images"] += 1
                stats[split]["bird_images"] += 1
                stats[split]["bird_boxes"] += bird_box_count


def add_airplane_subset(
    output_root: Path,
    train_count: int,
    val_count: int,
    test_count: int,
    rng: random.Random,
    stats: dict[str, dict[str, int]],
) -> None:
    splits = split_random_pairs(airplane_sources(), train_count, val_count, test_count, rng)
    for split, pairs in splits.items():
        for image_path, label_path in pairs:
            airplane_label_text = remap_airplane_labels(label_path)
            airplane_box_count = sum(1 for line in airplane_label_text.splitlines() if line.strip())
            out_name = f"airplane_{image_path.name}"
            hard_link_or_copy(image_path, output_root / "images" / split / out_name)
            write_text(
                output_root / "labels" / split / f"airplane_{image_path.stem}.txt",
                airplane_label_text,
            )
            stats[split]["images"] += 1
            stats[split]["airplane_images"] += 1
            stats[split]["airplane_boxes"] += airplane_box_count


def write_summary(output_root: Path, stats: dict[str, dict[str, int]]) -> None:
    payload = {
        "classes": {"0": "drone", "1": "bird", "2": "airplane"},
        "note": "Bird labels are remapped from the source dataset. Airplane labels are auto-generated from a pretrained YOLO detector and filtered for high-confidence airplane-only images.",
        "splits": stats,
    }
    write_text(output_root / "dataset_summary.json", json.dumps(payload, indent=2))

    lines = [
        "# Review Dataset Summary",
        "",
        "This dataset is built for the project review as a three-class detector (`drone`, `bird`, `airplane`).",
        "",
        "| Split | Total Images | Drone Images | Drone Boxes | Bird Images | Bird Boxes | Airplane Images | Airplane Boxes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "val", "test"):
        row = stats[split]
        lines.append(
            f"| {split} | {row['images']} | {row['drone_images']} | {row['drone_boxes']} | "
            f"{row['bird_images']} | {row['bird_boxes']} | {row['airplane_images']} | {row['airplane_boxes']} |"
        )
    lines.extend(
        [
            "",
            "Airplane labels are generated automatically from `yolov8n.pt` and only kept when the detector sees airplane objects with strong confidence and without conflicting non-airplane classes.",
            "Bird training examples may be repeated intentionally so the detector spends more training time separating birds from drones.",
        ]
    )
    write_text(output_root / "SUMMARY.md", "\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_root = args.output
    reset_output_root(output_root)

    stats: dict[str, dict[str, int]] = defaultdict(
        lambda: Counter(
            {
                "images": 0,
                "drone_images": 0,
                "drone_boxes": 0,
                "bird_images": 0,
                "bird_boxes": 0,
                "airplane_images": 0,
                "airplane_boxes": 0,
            }
        )
    )

    add_drone_subset("train", output_root, args.drone_train, rng, stats)
    add_drone_subset("valid", output_root, args.drone_val, rng, stats)
    add_drone_subset("test", output_root, args.drone_test, rng, stats)
    add_bird_subset(
        output_root, args.bird_train, args.bird_val, args.bird_test, args.bird_repeat, rng, stats
    )
    add_airplane_subset(
        output_root, args.airplane_train, args.airplane_val, args.airplane_test, rng, stats
    )
    write_summary(output_root, stats)

    print(f"Prepared review dataset at {output_root.resolve()}")
    for split in ("train", "val", "test"):
        row = stats[split]
        print(
            split,
            dict(row),
        )


if __name__ == "__main__":
    main()
