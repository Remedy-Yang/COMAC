import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\COMAC\dent_v4_irregular_pilot210")
OUT = ROOT / "qc"
OUT.mkdir(parents=True, exist_ok=True)

TYPES = [f"Type{i}" for i in range(1, 11)]

KINDS = [
    "round_shallow",
    "round_deep",
    "elliptical_shallow",
    "elliptical_deep",
    "clustered_small",
    "crease_like",
    "normal"
]

PER_COMBO = 3
NORMAL_PER_TYPE = 3
IMAGE_SIZE = 640

records = []
previews = {}
hashes = defaultdict(list)

for typ in TYPES:
    for kind in KINDS:

        count = (
            NORMAL_PER_TYPE
            if kind == "normal"
            else PER_COMBO
        )

        for idx in range(count):
            stem = f"{typ}__{kind}__{idx:05d}"

            img = ROOT / "images/pilot" / f"{stem}.png"
            txt = ROOT / "labels/pilot" / f"{stem}.txt"
            meta = ROOT / "metadata/pilot" / f"{stem}.json"

            errors = []
            boxes = []
            picture = None
            data = {}

            # Check image
            if not img.exists():
                errors.append("Missing PNG")
            else:
                try:
                    with Image.open(img) as opened:
                        opened.verify()

                    with Image.open(img) as opened:
                        picture = opened.convert("RGB")

                    if picture.size != (IMAGE_SIZE, IMAGE_SIZE):
                        errors.append("Wrong image size")

                    h = hashlib.sha256(img.read_bytes()).hexdigest()
                    hashes[h].append(stem)

                except Exception:
                    errors.append("Invalid PNG")
                    picture = None

            # Check YOLO label
            if not txt.exists():
                errors.append("Missing TXT")
            else:
                try:
                    content = txt.read_text(
                        encoding="utf-8"
                    ).strip()

                    for line in content.splitlines():
                        values = line.split()

                        if len(values) != 5 or values[0] != "0":
                            raise ValueError("Invalid class or fields")

                        x, y, w, h = map(float, values[1:])

                        if not (
                            0 < w <= 1 and
                            0 < h <= 1 and
                            w/2 <= x <= 1-w/2 and
                            h/2 <= y <= 1-h/2
                        ):
                            raise ValueError("Invalid bounding box")

                        boxes.append((x, y, w, h))

                except (ValueError, UnicodeError):
                    errors.append("Invalid YOLO label")

            # Check metadata
            if not meta.exists():
                errors.append("Missing JSON")
            else:
                try:
                    data = json.loads(
                        meta.read_text(encoding="utf-8")
                    )

                    if data.get("template") != typ:
                        errors.append("Template mismatch")

                    if data.get("dent_kind") != kind:
                        errors.append("Kind mismatch")

                    if data.get("dent_count") != len(boxes):
                        errors.append("BBox count mismatch")

                    if bool(data.get("has_dent")) != (kind != "normal"):
                        errors.append("Damage flag mismatch")

                except (ValueError, UnicodeError):
                    errors.append("Invalid JSON")

            if kind == "normal" and boxes:
                errors.append("Normal contains boxes")

            if kind != "normal" and not boxes:
                errors.append("Dent has no boxes")

            if kind == "clustered_small" and boxes:
                if not 2 <= len(boxes) <= 4:
                    errors.append("Cluster count invalid")

            if kind not in ("clustered_small", "normal"):
                if len(boxes) > 1:
                    errors.append("Unexpected multiple boxes")

            records.append({
                "filename": stem,
                "type": typ,
                "kind": kind,
                "box_count": len(boxes),
                "status": "OK" if not errors else "; ".join(errors)
            })

            # Preview first image from each combination
            if idx == 0 and picture is not None:
                draw = ImageDraw.Draw(picture)

                for x, y, w, h in boxes:
                    draw.rectangle(
                        (
                            (x-w/2)*IMAGE_SIZE,
                            (y-h/2)*IMAGE_SIZE,
                            (x+w/2)*IMAGE_SIZE,
                            (y+h/2)*IMAGE_SIZE
                        ),
                        outline=(0, 70, 255),
                        width=5
                    )

                previews[(typ, kind)] = picture

# Flag exact duplicates
for group in hashes.values():
    if len(group) > 1:
        for row in records:
            if row["filename"] in group:
                row["status"] += "; Duplicate PNG"

# Export CSV
with open(
    OUT / "qc_report.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )
    writer.writeheader()
    writer.writerows(records)

# Create overview sheet
tile_w, tile_h = 160, 180
left, top = 110, 50

sheet = Image.new(
    "RGB",
    (left + 7*tile_w, top + 10*tile_h),
    (240, 240, 240)
)

draw = ImageDraw.Draw(sheet)

font_path = Path("C:/Windows/Fonts/arial.ttf")
font = (
    ImageFont.truetype(str(font_path), 14)
    if font_path.exists()
    else ImageFont.load_default()
)

for j, kind in enumerate(KINDS):
    draw.text(
        (left+j*tile_w+4, 15),
        kind, fill=(20, 20, 20),
        font=font
    )

for i, typ in enumerate(TYPES):
    draw.text(
        (8, top+i*tile_h+75),
        typ, fill=(20, 20, 20),
        font=font
    )

    for j, kind in enumerate(KINDS):
        x0 = left + j*tile_w
        y0 = top + i*tile_h

        picture = previews.get((typ, kind))

        if picture is not None:
            picture = picture.copy()
            picture.thumbnail((154, 154))

            sheet.paste(
                picture, (x0+3, y0+4)
            )
        else:
            draw.text(
                (x0+35, y0+75),
                "MISSING",
                fill=(160, 30, 30),
                font=font
            )

        draw.rectangle(
            (x0, y0, x0+tile_w-1, y0+tile_h-1),
            outline=(210, 210, 210)
        )

overview = OUT / "overview_10x7_boxes_only.jpg"
sheet.save(overview, quality=92)

ok = sum(r["status"] == "OK" for r in records)

summary = {
    "expected": len(records),
    "passed": ok,
    "failed": len(records)-ok,
    "issues": [
        r for r in records
        if r["status"] != "OK"
    ][:30]
}

(OUT / "qc_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2, ensure_ascii=False))
print("Overview:", overview)
