"""Convert the COMAC Blender dent_dataset into an Ultralytics YOLO dataset.

Place this script in D:\\COMAC, alongside dent_dataset/.
Run in the comac-yolo Conda environment (normal Python, NOT Blender):
    python build_yolo_dataset.py

This script does NOT modify dent_dataset/ or real_test/.
The output is yolo_dataset/{images,labels}/{train,val,test} plus dent.yaml.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

DENT_CATEGORIES = (
    "round_shallow",
    "round_deep",
    "elliptical_shallow",
    "elliptical_deep",
    "clustered_small",
    "crease_like",
)
ALL_CATEGORIES = DENT_CATEGORIES + ("normal",)
SPLITS = ("train", "val", "test")
SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class Sample:
    category: str
    source_image: Path
    source_bbox: Path | None
    image_size: Tuple[int, int]
    boxes: Tuple[Tuple[float, float, float, float], ...]
    group_id: str
    image_sha256: str

    @property
    def output_stem(self):
        return f"{self.category}__{self.source_image.stem}"


def get_args():
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Blender dent JSON -> YOLO TXT + split")
    p.add_argument("--source", type=Path, default=script_dir / "dent_dataset")
    p.add_argument("--output", type=Path, default=script_dir / "yolo_dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--preview-per-category", type=int, default=2)
    p.add_argument("--overwrite", action="store_true",
                   help="Replace ONLY a previous output containing our marker file")
    args = p.parse_args()
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1 and
            args.train_ratio + args.val_ratio < 1):
        p.error("Require positive train/val/test ratios that sum to one")
    if args.preview_per_category < 0:
        p.error("--preview-per-category must be >= 0")
    if args.source == args.output or args.source in args.output.parents or args.output in args.source.parents:
        p.error("The source and output folders must not contain one another")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_one_image(category: str, img_path: Path) -> Sample:
    with Image.open(img_path) as im:
        im.verify()
    with Image.open(img_path) as im:
        width, height = im.size
    if width < 16 or height < 16:
        raise ValueError(f"Image too small: {img_path}")

    bbox_path = img_path.parent.parent / "bboxes" / (img_path.stem + ".json")
    if not bbox_path.exists():
        if category == "normal":
            bbox_path_opt = None
            instances = []
        else:
            raise FileNotFoundError(f"Missing JSON annotation: {bbox_path}")
    else:
        bbox_path_opt = bbox_path
        data = json.loads(bbox_path.read_text(encoding="utf-8-sig"))
        if data.get("bbox_format") != "xywh_pixels_top_left":
            raise ValueError(f"Unrecognized bbox format: {bbox_path}: {data.get('bbox_format')}")
        if (int(data.get("width", -1)), int(data.get("height", -1))) != (width, height):
            raise ValueError(f"JSON/image size mismatch: {bbox_path}")
        instances = data.get("instances")
        if not isinstance(instances, list):
            raise ValueError(f"instances is not an array: {bbox_path}")

    if category == "normal" and instances:
        raise ValueError(f"A normal image unexpectedly contains dent boxes: {bbox_path}")
    if category != "normal" and not instances:
        raise ValueError(f"A dent image has no annotated boxes: {bbox_path}")

    boxes = []
    for obj in instances:
        if obj.get("category") != "dent":
            raise ValueError(f"Unexpected object category in {bbox_path}: {obj.get('category')}")
        coords = obj.get("bbox_xywh")
        if not isinstance(coords, list) or len(coords) != 4:
            raise ValueError(f"Invalid bbox_xywh in {bbox_path}")
        x, y, w, h = map(float, coords)
        if not (0 <= x < width and 0 <= y < height and w > 0 and h > 0 and
                x + w <= width + 1e-6 and y + h <= height + 1e-6):
            raise ValueError(f"Out-of-frame bbox {coords} in {bbox_path}")
        # YOLO normalized center-x, center-y, width, height; all dents are class 0.
        boxes.append(((x + w / 2) / width, (y + h / 2) / height, w / width, h / height))

    geometry_path = img_path.parent.parent / "geometry" / (img_path.stem + ".json")
    if geometry_path.exists():
        geo = json.loads(geometry_path.read_text(encoding="utf-8-sig"))
        # The generator uses an independent geometry seed for every index.
        # Reused seeds remain in the same split, even if additional views are added later.
        group_id = str(geo.get("seed", img_path.stem))
        if category == "normal" and int(geo.get("dent_count", 0)) != 0:
            raise ValueError(f"Normal image geometry contains dents: {geometry_path}")
    else:
        group_id = img_path.stem

    return Sample(category, img_path, bbox_path_opt, (width, height),
                  tuple(boxes), group_id, sha256_file(img_path))


def load_samples(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(f"Source dataset not found: {root}")
    loaded = {}
    for category in ALL_CATEGORIES:
        folder = root / category / "images"
        if not folder.is_dir():
            raise FileNotFoundError(f"Image folder not found: {folder}")
        img_paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGES)
        if not img_paths:
            raise ValueError(f"No images found: {folder}")
        stems = [p.stem for p in img_paths]
        if len(set(stems)) != len(stems):
            raise ValueError(f"Duplicate image stems with different extensions in: {folder}")
        loaded[category] = [parse_one_image(category, p) for p in img_paths]
        print(f"  {category:<21} {len(img_paths):>4} images, "
              f"{sum(len(s.boxes) for s in loaded[category]):>4} dent boxes")
    return loaded


def split_grouped(samples: List[Sample], seed: int, train_ratio: float, val_ratio: float):
    by_group = defaultdict(list)
    for item in samples:
        by_group[item.group_id].append(item)
    groups = list(by_group.values())
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(samples)
    targets = [round(n * train_ratio), round(n * val_ratio)]
    targets.append(n - sum(targets))
    # For current generator each geometry group has one image, which produces exact 70/15/15.
    buckets = {k: [] for k in SPLITS}
    for group in groups:
        shortfall = [targets[i] - len(buckets[split]) for i, split in enumerate(SPLITS)]
        available = [i for i, remaining in enumerate(shortfall) if remaining > 0]
        if not available:
            available = [2]
        chosen = max(available, key=lambda i: (shortfall[i], -i))
        buckets[SPLITS[chosen]].extend(group)
    if any(not buckets[k] for k in SPLITS):
        raise ValueError("A split is empty; need more independent geometry groups")
    return buckets


def check_duplicates(assignments):
    image_to_splits = defaultdict(set)
    image_to_locations = defaultdict(list)
    for split, samples in assignments.items():
        for item in samples:
            image_to_splits[item.image_sha256].add(split)
            image_to_locations[item.image_sha256].append(f"{split}: {item.source_image}")
    crossing = [locs for image_hash, locs in image_to_locations.items()
                if len(image_to_splits[image_hash]) > 1]
    if crossing:
        explanation = "\n".join("\n  " + "\n  ".join(x[:6]) for x in crossing[:3])
        raise ValueError(f"Identical images leaked across splits ({len(crossing)} groups):{explanation}\n"
                         "Remove duplicates at source or regenerate distinct normal scenes first.")
    duplicates_inside = sum(len(paths) - 1 for paths in image_to_locations.values() if len(paths) > 1)
    if duplicates_inside:
        print(f"WARNING: {duplicates_inside} exact duplicate images within splits; effective diversity is lower.")
    return duplicates_inside


def make_label_text(sample: Sample):
    return "".join("0 {:.8f} {:.8f} {:.8f} {:.8f}\n".format(*box) for box in sample.boxes)


def preview_images(staging: Path, assignments, count: int):
    if count == 0:
        return
    preview_dir = staging / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 340, 275
    for split in SPLITS:
        chosen = []
        for category in ALL_CATEGORIES:
            selected = [s for s in assignments[split] if s.category == category]
            chosen.extend(sorted(selected, key=lambda s: s.source_image.name)[:count])
        if not chosen:
            continue
        cols = min(4, len(chosen))
        rows = (len(chosen) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (235, 235, 235))
        draw = ImageDraw.Draw(canvas)
        for i, sample in enumerate(chosen):
            with Image.open(sample.source_image) as im:
                original = im.convert("RGB")
            w, h = original.size
            thumb = original.resize((cell_w - 12, cell_h - 37), Image.Resampling.LANCZOS)
            tdraw = ImageDraw.Draw(thumb)
            for box in sample.boxes:
                cx, cy, bw, bh = box
                x1 = int((cx - bw / 2) * thumb.width)
                y1 = int((cy - bh / 2) * thumb.height)
                x2 = int((cx + bw / 2) * thumb.width)
                y2 = int((cy + bh / 2) * thumb.height)
                tdraw.rectangle((x1, y1, x2, y2), outline=(240, 40, 20), width=3)
            x0 = (i % cols) * cell_w
            y0 = (i // cols) * cell_h
            canvas.paste(thumb, (x0 + 6, y0 + 26))
            draw.text((x0 + 6, y0 + 7), sample.output_stem[:39], fill=(10, 10, 10))
        canvas.save(preview_dir / f"{split}_bbox_check.jpg", quality=85)


def write_output(staging: Path, final_output: Path, assignments, src: Path, args, duplicates_inside):
    for split in SPLITS:
        for folder in ("images", "labels"):
            (staging / folder / split).mkdir(parents=True, exist_ok=True)
    rows = []
    stats = {}
    for split in SPLITS:
        stats[split] = {}
        for sample in sorted(assignments[split], key=lambda s: (s.category, s.source_image.name)):
            dest_image = staging / "images" / split / (sample.output_stem + sample.source_image.suffix.lower())
            dest_label = staging / "labels" / split / (sample.output_stem + ".txt")
            if dest_image.exists() or dest_label.exists():
                raise ValueError(f"Output collision: {sample.output_stem}")
            shutil.copy2(sample.source_image, dest_image)
            dest_label.write_text(make_label_text(sample), encoding="utf-8")
            rows.append({
                "split": split,
                "generator_category": sample.category,
                "original_image": str(sample.source_image),
                "yolo_image": f"images/{split}/{dest_image.name}",
                "yolo_label": f"labels/{split}/{dest_label.name}",
                "geometry_group_id": sample.group_id,
                "bbox_count": len(sample.boxes),
                "image_sha256": sample.image_sha256,
            })
            stats[split][sample.category] = stats[split].get(sample.category, 0) + 1

    with (staging / "split_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    yaml_path = str(final_output).replace("\\", "/")
    (staging / "dent.yaml").write_text(
        f"path: '{yaml_path}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: dent\n",
        encoding="utf-8"
    )
    report = {
        "source": str(src), "output": str(final_output), "seed": args.seed,
        "train_ratio": args.train_ratio, "val_ratio": args.val_ratio,
        "test_ratio": 1 - args.train_ratio - args.val_ratio,
        "split_counts": stats,
        "total_images": len(rows),
        "total_dent_boxes": sum(len(s.boxes) for items in assignments.values() for s in items),
        "exact_duplicates_within_splits": duplicates_inside,
        "label_class_id": 0,
        "warnings": [
            "Synthetic-only val/test; neither demonstrates real-world transfer.",
            "Normal images are plain panels; hard negatives (rivets/seams) not yet included.",
            "Geometry group IDs are derived from source geometry JSON seeds when present.",
            "Real photos must be independently labeled; real_test/ is untouched.",
        ]
    }
    (staging / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (staging / ".comac_yolo_builder_marker").write_text("COMAC dataset builder output\n", encoding="utf-8")
    preview_images(staging, assignments, args.preview_per_category)
    return report


def main():
    args = get_args()
    print(f"Source: {args.source}")
    print(f"Output: {args.output}")
    print("Scanning source images and validating labels...")
    loaded = load_samples(args.source)
    assignments = {split: [] for split in SPLITS}
    for index, category in enumerate(ALL_CATEGORIES):
        by_split = split_grouped(loaded[category], args.seed + index * 1009,
                                 args.train_ratio, args.val_ratio)
        for split in SPLITS:
            assignments[split].extend(by_split[split])

    duplicate_count = check_duplicates(assignments)
    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {args.output}\nUse --overwrite to replace a prior generated output.")
        if not (args.output / ".comac_yolo_builder_marker").is_file():
            raise PermissionError("Refusing --overwrite: output has no dataset-builder marker")
        shutil.rmtree(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_name(args.output.name + ".building")
    if staging.exists():
        raise FileExistsError(f"Staging folder already exists: {staging}. Remove it manually if leftover.")
    try:
        staging.mkdir()
        report = write_output(staging, args.output, assignments, args.source, args, duplicate_count)
        staging.rename(args.output)
    except Exception:
        print(f"Build failed; any partial files are in: {staging}", file=sys.stderr)
        raise

    print("\nFinished! Class 0 = dent; empty labels = normal.")
    for split in SPLITS:
        counts = report["split_counts"][split]
        print(f"{split:5}  {sum(counts.values()):4} images, "
              f"dent={sum(v for k, v in counts.items() if k != 'normal')}, "
              f"normal={counts.get('normal', 0)}")
    print(f"Config: {args.output / 'dent.yaml'}")
    print(f"Review: {args.output / 'previews'}")
    print("Your original dent_dataset and real_test folders were NOT modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
