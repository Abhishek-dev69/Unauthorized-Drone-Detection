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
        description="Prepare a review-friendly YOLO dataset with drone, bird, and airplane hard negatives."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("review_dataset"))
    parser.add_argument("--drone-train", type=int, default=2400)
    parser.add_argument("--drone-val", type=int, default=400)
    parser.add_argument("--drone-test", type=int, default=400)
    parser.add_argument("--bird-train", type=int, default=650)
    parser.add_argument("--bird-val", type=int, default=150)
    parser.add_argument("--bird-test", type=int, default=150)
    parser.add_argument("--airplane-train", type=int, default=1200)
    parser.add_argument("--airplane-val", type=int, default=200)
    parser.add_argument("--airplane-test", type=int, default=200)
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


def airplane_sources() -> list[Path]:
    return sorted(
        p for p in Path("Airplane").iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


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


def split_random_images(
    images: list[Path],
    train_count: int,
    val_count: int,
    test_count: int,
    rng: random.Random,
) -> dict[str, list[Path]]:
    selected = sample_items(images, train_count + val_count + test_count, rng)
    return {
        "train": selected[:train_count],
        "val": selected[train_count : train_count + val_count],
        "test": selected[train_count + val_count : train_count + val_count + test_count],
    }


def add_bird_subset(
    output_root: Path,
    train_count: int,
    val_count: int,
    test_count: int,
    rng: random.Random,
    stats: dict[str, dict[str, int]],
) -> None:
    splits = split_random_pairs(bird_sources(), train_count, val_count, test_count, rng)
    for split, pairs in splits.items():
        for image_path, label_path in pairs:
            out_name = f"bird_{image_path.name}"
            hard_link_or_copy(image_path, output_root / "images" / split / out_name)
            bird_label_text = remap_bird_labels(label_path)
            write_text(output_root / "labels" / split / f"bird_{image_path.stem}.txt", bird_label_text)
            stats[split]["images"] += 1
            stats[split]["bird_images"] += 1
            stats[split]["bird_boxes"] += sum(1 for line in bird_label_text.splitlines() if line.strip())


def add_airplane_negatives(
    output_root: Path,
    train_count: int,
    val_count: int,
    test_count: int,
    rng: random.Random,
    stats: dict[str, dict[str, int]],
) -> None:
    splits = split_random_images(airplane_sources(), train_count, val_count, test_count, rng)
    for split, images in splits.items():
        for image_path in images:
            out_name = f"airplane_{image_path.name}"
            hard_link_or_copy(image_path, output_root / "images" / split / out_name)
            write_text(output_root / "labels" / split / f"airplane_{image_path.stem}.txt", "")
            stats[split]["images"] += 1
            stats[split]["airplane_negative_images"] += 1


def write_summary(output_root: Path, stats: dict[str, dict[str, int]]) -> None:
    payload = {
        "classes": {"0": "drone", "1": "bird"},
        "note": "Airplane images are added as hard negatives with empty labels because the source folder has no bounding boxes.",
        "splits": stats,
    }
    write_text(output_root / "dataset_summary.json", json.dumps(payload, indent=2))

    lines = [
        "# Review Dataset Summary",
        "",
        "This dataset is built for the project review as a two-class detector (`drone`, `bird`) plus airplane hard negatives.",
        "",
        "| Split | Total Images | Drone Images | Drone Boxes | Bird Images | Bird Boxes | Airplane Negative Images |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "val", "test"):
        row = stats[split]
        lines.append(
            f"| {split} | {row['images']} | {row['drone_images']} | {row['drone_boxes']} | "
            f"{row['bird_images']} | {row['bird_boxes']} | {row['airplane_negative_images']} |"
        )
    lines.extend(
        [
            "",
            "Airplane images do not have detection labels in the source folder, so they are used as no-drone training examples to reduce false positives.",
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
                "airplane_negative_images": 0,
            }
        )
    )

    add_drone_subset("train", output_root, args.drone_train, rng, stats)
    add_drone_subset("valid", output_root, args.drone_val, rng, stats)
    add_drone_subset("test", output_root, args.drone_test, rng, stats)
    add_bird_subset(output_root, args.bird_train, args.bird_val, args.bird_test, rng, stats)
    add_airplane_negatives(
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
