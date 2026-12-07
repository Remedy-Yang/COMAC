#!/usr/bin/env python3
"""Stage 2: read-only review sampling for COMAC real aircraft reference corpus.

Inputs: image_manifest.csv from audit_real_reference_corpus.py.
Output: review_candidates.csv, visual sheets, duplicate/split-risk reports.
Does NOT modify source files, model datasets, annotations, or held-out test split.
No inference of aircraft authenticity or actual dent labels is performed.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ALLOWED = {'train', 'valid', 'val', 'unknown'}

REVIEW_FIELDS = [
    'review_id', 'group_id', 'source', 'original_split', 'image_location',
    'source_image_id_hint', 'width', 'height', 'source_group_size',
    'same_dhash_candidate_size', 'exact_duplicate_size',
    'is_real_aircraft_photo', 'aircraft_skin_detail_visible',
    'reference_use',  # template / dent_geometry / both / exclude
    'structure_tags', # smooth_skin|lap_joint|single_seam|multiple_seams|rivets|access_panel|curved_skin|corner_joint|other
    'surface_tone',   # white|light_gray|dark_gray|metallic|other
    'lighting',       # diffuse|grazing|harsh_specular|mixed|unknown
    'view_angle',     # frontal|oblique|steep|unknown
    'dent_visible',   # yes|no|unclear
    'quality',        # good|usable|reject
    'notes',
]

def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))

def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def digest_id(s):
    return hashlib.sha1(s.encode('utf-8')).hexdigest()[:12]

class ImageReader:
    def __init__(self):
        self.zips = {}

    def read(self, loc):
        if '::' in loc:
            z, member = loc.split('::', 1)
            zpath = Path(z)
            if zpath not in self.zips:
                self.zips[zpath] = zipfile.ZipFile(zpath, 'r')
            return self.zips[zpath].read(member)
        return Path(loc).read_bytes()

    def close(self):
        for z in self.zips.values():
            z.close()

def get_font(size):
    choices = [
        Path('C:/Windows/Fonts/arial.ttf'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    ]
    for path in choices:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except Exception:
                pass
    return ImageFont.load_default()

def make_sheets(selected, out, cols, rows_per_sheet):
    sheet_dir = out / 'sheets'
    sheet_dir.mkdir(parents=True, exist_ok=True)
    reader = ImageReader()
    font = get_font(17)
    small = get_font(13)
    tile_w, tile_h, label_h = 275, 220, 46
    capacity = cols * rows_per_sheet
    errors = []
    try:
        for j in range(0, len(selected), capacity):
            batch = selected[j:j+capacity]
            nr = (len(batch)+cols-1)//cols
            sheet = Image.new('RGB', (cols*tile_w, nr*(tile_h+label_h)), 'white')
            draw = ImageDraw.Draw(sheet)
            for k, r in enumerate(batch):
                x, y = k%cols * tile_w, k//cols * (tile_h+label_h)
                try:
                    with Image.open(io.BytesIO(reader.read(r['image_location']))) as im:
                        im = ImageOps.exif_transpose(im).convert('RGB')
                        im.thumbnail((tile_w-8,tile_h-8), Image.Resampling.LANCZOS)
                        bg = Image.new('RGB',(tile_w,tile_h),(224,226,229))
                        bg.paste(im, ((tile_w-im.width)//2,(tile_h-im.height)//2))
                        sheet.paste(bg,(x,y))
                except Exception as ex:
                    draw.rectangle((x,y,x+tile_w-1,y+tile_h-1),fill=(245,225,225))
                    errors.append({'review_id':r['review_id'],'location':r['image_location'],'error':str(ex)})
                draw.rectangle((x,y,x+tile_w-1,y+tile_h+label_h-1),outline=(150,150,150),width=1)
                draw.text((x+6,y+tile_h+4),r['review_id']+'  '+r['source'][:23],fill=(5,5,5),font=font)
                draw.text((x+6,y+tile_h+25),'split: '+r['original_split']+' / source group '+str(r['source_group_size']),fill=(35,35,35),font=small)
            p = sheet_dir / f'review_sheet_{j//capacity+1:02d}.jpg'
            sheet.save(p, quality=88)
    finally:
        reader.close()
    return errors

def main():
    ap=argparse.ArgumentParser(description='COMAC Stage 2: representative image review, read-only')
    ap.add_argument('--manifest',required=True,type=Path,help='inventory/image_manifest.csv')
    ap.add_argument('--out',required=True,type=Path,help='new separate stage2 output directory')
    ap.add_argument('--per-source',type=int,default=40,help='number of different source-filename groups sampled per source')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--cols',type=int,default=5)
    ap.add_argument('--rows',type=int,default=5)
    a=ap.parse_args()
    if a.per_source <= 0 or a.cols <= 0 or a.rows <= 0:
        ap.error('per-source, cols, rows must be positive')
    if not a.manifest.is_file():
        ap.error('Manifest CSV missing: '+str(a.manifest))
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    records=read_csv(a.manifest)
    required={'source','split','member','location','source_image_id_hint','sha256','dhash64','width','height'}
    if not records or not required.issubset(records[0]):
        ap.error('Manifest missing required columns: '+str(required-set(records[0]) if records else required))

    by_hint=defaultdict(list);by_sha=defaultdict(list);by_dhash=defaultdict(list)
    for r in records:
        r['split']=r['split'].lower().strip()
        by_hint[(r['source'],r['source_image_id_hint'])].append(r)
        by_sha[r['sha256']].append(r)
        by_dhash[r['dhash64']].append(r)

    conflicts=[]
    for (source,hint),members in by_hint.items():
        splits=sorted({r['split'] for r in members})
        if len(splits)>1:
            conflicts.append({'type':'source_filename_group','identifier':source+'::'+hint,'splits':';'.join(splits),'members':len(members),'examples':';'.join(r['member'] for r in members[:3])})
    for sha,members in by_sha.items():
        splits=sorted({r['source']+':'+r['split'] for r in members})
        if len(splits)>1:
            conflicts.append({'type':'exact_sha_across_source_or_split','identifier':sha,'splits':';'.join(splits),'members':len(members),'examples':';'.join(r['member'] for r in members[:3])})
    write_csv(out/'split_and_cross_source_candidates.csv',conflicts,['type','identifier','splits','members','examples'])

    # Keep any image that shares a source-filename group or exact SHA with Test images out of template reference reviews.
    heldout_hints=set();heldout_shas=set()
    for r in records:
        if r['split']=='test':
            heldout_hints.add((r['source'],r['source_image_id_hint']))
            heldout_shas.add(r['sha256'])

    eligible=defaultdict(list)
    for (source,hint),group in by_hint.items():
        if (source,hint) in heldout_hints:
            continue
        train_members=[r for r in group if r['split'] in ALLOWED and r['sha256'] not in heldout_shas]
        if not train_members:
            continue
        # The most conservative display rep: avoid exact duplicates across the catalog when possible.
        rep=min(train_members,key=lambda r:(len(by_sha[r['sha256']]),len(by_dhash[r['dhash64']]),r['location']))
        eligible[source].append((source,hint,rep,len(group)))

    rng=random.Random(a.seed)
    selected=[]
    for source in sorted(eligible):
        items=sorted(eligible[source],key=lambda v:(v[1],v[2]['location']))
        picks=rng.sample(items,min(a.per_source,len(items)))
        for source,hint,rep,group_size in picks:
            selected.append({'review_id': 'R'+digest_id(source+'::'+hint)[:9].upper(),
                             'group_id':digest_id(source+'::'+hint),
                             'source':source,'original_split':rep['split'],
                             'image_location':rep['location'],
                             'source_image_id_hint':hint,'width':rep['width'],'height':rep['height'],
                             'source_group_size':group_size,
                             'same_dhash_candidate_size':len(by_dhash[rep['dhash64']]),
                             'exact_duplicate_size':len(by_sha[rep['sha256']]),
                             'is_real_aircraft_photo':'', 'aircraft_skin_detail_visible':'',
                             'reference_use':'','structure_tags':'','surface_tone':'',
                             'lighting':'','view_angle':'','dent_visible':'','quality':'','notes':''})
    rng.shuffle(selected)
    write_csv(out/'review_candidates.csv',selected,REVIEW_FIELDS)
    errors=make_sheets(selected,out,a.cols,a.rows)
    write_csv(out/'image_read_errors.csv',errors,['review_id','location','error'])
    report={'input_images':len(records),'source_filename_hint_groups':len(by_hint),
            'sha_unique_values':len(by_sha),'dhash_unique_values':len(by_dhash),
            'cross_split_or_source_groups_flagged':len(conflicts),
            'eligible_hint_groups_by_source':{k:len(v) for k,v in sorted(eligible.items())},
            'sampled_review_images_by_source':dict(Counter(r['source'] for r in selected)),
            'sampled_review_total':len(selected),'sheets':(len(selected)+a.cols*a.rows-1)//(a.cols*a.rows),
            'preview_read_errors':len(errors),
            'caveats':['No image has been deleted. Review rows must be labeled by humans.',
                       'Image counts and filename hint groups are not proof of independent real photos.',
                       'No images from original test splits or exact SHA matches to them were intentionally sampled.',
                       'dHash equality is a review flag, not a deletion criterion.']}
    (out/'stage2_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'README_stage2.txt').write_text('COMAC Stage 2 review\n\n'
        '1. Open sheets/review_sheet_*.jpg.\n'
        '2. Use the printed review_id to find the same row in review_candidates.csv.\n'
        '3. Fill: is_real_aircraft_photo (yes/no/unknown), aircraft_skin_detail_visible (yes/no),\n'
        '   reference_use (template/dent_geometry/both/exclude), structure_tags (semicolon-separated),\n'
        '   surface_tone, lighting, view_angle, dent_visible, quality, notes.\n'
        '4. Do not alter source images, do not label unknown objects as confirmed aircraft.\n'
        '5. Group-level split flags in split_and_cross_source_candidates.csv require investigation.\n'
        '6. Keep the final/test split separate from the reference selection and model development.\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print('Saved to:',out)

if __name__=='__main__':
    main()
