#!/usr/bin/env python3
"""Inventory aircraft reference images inside archives and/or extracted folders.

Read-only: does not move/delete/relabel images. Requires Pillow.
Reports SHA-256 exact duplicate groups and equal-dHash visual candidate groups.
Equal dHash is NOT proof of duplication; it is a manual-review candidate.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

def dhash64(im):
    im = ImageOps.exif_transpose(im).convert('L').resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(im.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (pixels[9*y+x] > pixels[9*y+x+1])
    return f'{bits:016x}'

def raw_source_id(name):
    stem = Path(name).stem
    # Roboflow appends ".rf.<generated identifier>" to a source filename.
    stem = re.split(r'\.rf\.', stem, maxsplit=1)[0]
    stem = re.sub(r'_(jpg|jpeg|png|webp)$', '', stem, flags=re.IGNORECASE)
    return stem

def summarize_image(data, *, source, member, location):
    digest = hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        w, h = im.size
        ahash = dhash64(im)
    parts = Path(member.replace('\\', '/')).parts
    split = next((p for p in parts if p.lower() in ('train','valid','val','test')), 'unknown')
    return {
        'source': source, 'split': split, 'member': member, 'location': location,
        'source_image_id_hint': raw_source_id(Path(member).name),
        'width': w, 'height': h, 'sha256': digest, 'dhash64': ahash,
        'sha_duplicate_group_size': 1, 'dhash_candidate_group_size': 1,
        'review_status': 'unchecked', 'real_photo_confirmed': '',
        'aircraft_skin_visible': '', 'dent_present_verified': '',
        'template_tags': '', 'notes': '',
    }

def csv_save(path, rows, fieldnames):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def main():
    p = argparse.ArgumentParser(description='Read-only image inventory and duplicate candidate audit')
    p.add_argument('--root', required=True, type=Path, help='Directory of original archives/folders OR a single ZIP')
    p.add_argument('--out', required=True, type=Path, help='Separate output directory for manifest/reports')
    a = p.parse_args()
    root = a.root.expanduser().resolve()
    out = a.out.expanduser().resolve()
    if not root.exists():
        p.error(f'Input path does not exist: {root}')
    if root.is_file() and root.suffix.lower() != '.zip':
        p.error('Single-file input must be a .zip; otherwise provide the raw dataset directory.')
    if root.is_dir() and (out == root or root in out.parents):
        p.error('--out must be outside --root (avoid re-scanning generated files).')
    out.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    count = 0
    if root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.rglob('*') if p.is_file() and (p.suffix.lower() == '.zip' or p.suffix.lower() in IMAGE_EXTS))
    if not files:
        p.error('No image files or .zip archives found.')
    for file in files:
        source = file.stem if file.suffix.lower() == '.zip' else file.relative_to(root).parts[0]
        if file.suffix.lower() == '.zip':
            try:
                with zipfile.ZipFile(file) as z:
                    for member in z.infolist():
                        if member.is_dir() or Path(member.filename).suffix.lower() not in IMAGE_EXTS:
                            continue
                        try:
                            rows.append(summarize_image(z.read(member), source=source,
                                                       member=member.filename,
                                                       location=f'{file}::{member.filename}'))
                        except (OSError, UnidentifiedImageError, ValueError, zipfile.BadZipFile) as e:
                            bad.append({'location': f'{file}::{member.filename}', 'error': str(e)})
                        count += 1
                        if count % 1000 == 0:
                            print(f'Scanned {count:,} candidates...', flush=True)
            except (OSError, zipfile.BadZipFile) as e:
                bad.append({'location': str(file), 'error': str(e)})
        else:
            try:
                rows.append(summarize_image(file.read_bytes(), source=source,
                                            member=str(file.relative_to(root)), location=str(file)))
            except (OSError, UnidentifiedImageError, ValueError) as e:
                bad.append({'location': str(file), 'error': str(e)})
            count += 1
            if count % 1000 == 0:
                print(f'Scanned {count:,} candidates...', flush=True)

    sha_groups, dhash_groups = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        sha_groups[row['sha256']].append(i)
        dhash_groups[row['dhash64']].append(i)
    for g in sha_groups.values():
        for i in g:
            rows[i]['sha_duplicate_group_size'] = len(g)
    for g in dhash_groups.values():
        for i in g:
            rows[i]['dhash_candidate_group_size'] = len(g)

    fields = list(rows[0].keys()) if rows else ['source','split','member','location']
    csv_save(out / 'image_manifest.csv', rows, fields)
    csv_save(out / 'exact_duplicates.csv', [r for r in rows if r['sha_duplicate_group_size'] > 1], fields)
    csv_save(out / 'visual_duplicate_candidates.csv',
             [r for r in rows if r['dhash_candidate_group_size'] > 1], fields)
    csv_save(out / 'read_errors.csv', bad, ['location', 'error'])
    groups_per_source = defaultdict(set)
    count_per_source = Counter()
    split_counts = Counter()
    for r in rows:
        count_per_source[r['source']] += 1
        split_counts[f"{r['source']}:{r['split']}"] += 1
        groups_per_source[r['source']].add(r['source_image_id_hint'])
    report = {
        'candidates_scanned': count, 'readable_images': len(rows), 'read_errors': len(bad),
        'total_sources': len(count_per_source),
        'exact_unique_bytes': len(sha_groups),
        'equal_dhash_groups': len(dhash_groups),
        'images_in_exact_duplicate_groups': sum(len(g) for g in sha_groups.values() if len(g)>1),
        'images_in_visual_candidate_groups': sum(len(g) for g in dhash_groups.values() if len(g)>1),
        'images_by_source': dict(sorted(count_per_source.items())),
        'by_source_and_split': dict(sorted(split_counts.items())),
        'source_filename_id_hints_by_source': {s:len(v) for s,v in sorted(groups_per_source.items())},
        'important': [
            'No image was automatically deleted, de-duplicated, or asserted to be a real aircraft photo.',
            'Equal 64-bit dHash is only a possible visual duplicate; manually verify candidates.',
            'Source filename stem (before .rf.) is a grouping hint, not confirmed instance independence.',
            'Counts cannot be treated as independent Dent images without annotation and provenance review.',
        ],
    }
    (out/'inventory_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'\nSaved inventory files to: {out}')

if __name__ == '__main__':
    main()
