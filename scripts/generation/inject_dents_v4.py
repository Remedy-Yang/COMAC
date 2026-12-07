"""COMAC V4 aircraft-skin dent injection — for Blender 5.2.x.

Use the ORIGINAL, confirmed-good generate_aircraft_templates_v4.py unchanged.
This script imports its scene_setup() and deforms ONLY AircraftSkin_Base.

Each sample exports RGB PNG, YOLO detection TXT (class 0), metadata JSON.
Optional per-instance binary masks using --save-masks. No textures from held-out
real test sets are used. Structural fixtures are not deformed, so dent placement
is restricted to predefined free-surface zones.

PowerShell (D:\\COMAC):
  & $blender --background --python .\\inject_dents_v4.py -- --template-script .\\generate_aircraft_templates_v4.py --outdir .\\dent_v4_pilot --per-combo 1 --normal-per-type 1 --size 640 --samples 16 --device gpu --save-blend --save-masks

Important: this is a procedural synthetic baseline, not a validated digital twin.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

DENT_KINDS = (
    'round_shallow', 'round_deep', 'elliptical_shallow',
    'elliptical_deep', 'clustered_small', 'crease_like',
)
TYPES = tuple('Type%d' % i for i in range(1, 11))
SPLIT_OFFSETS = {'pilot': 0, 'train': 10_000_000, 'val': 20_000_000, 'test': 30_000_000}


def get_args(args=None):
    parser = argparse.ArgumentParser(description='Inject six dent families into the original Type1--Type10 Blender V4 templates')
    parser.add_argument('--template-script', type=Path, default=Path('generate_aircraft_templates_v4.py'))
    parser.add_argument('--outdir', type=Path, default=Path('dent_v4_pilot'))
    parser.add_argument('--split', choices=tuple(SPLIT_OFFSETS), default='pilot')
    parser.add_argument('--per-combo', type=int, default=1, help='N images per (Type, dent kind) pair')
    parser.add_argument('--normal-per-type', type=int, default=1, help='N undamaged images per Type')
    parser.add_argument('--only-types', default='all', help='e.g. Type1,Type7 or all')
    parser.add_argument('--only-dents', default='all', help='e.g. round_shallow,clustered_small or all')
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--grid', type=int, default=361, help='dense deformable base mesh, >= 241 suggested')
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--device', choices=('gpu', 'cpu'), default='gpu')
    parser.add_argument('--exposure', type=float, default=-0.95, help='same default as V4')
    parser.add_argument('--light-scale', type=float, default=0.88, help='same default as V4')
    parser.add_argument('--tilt-min', type=float, default=8.0)
    parser.add_argument('--tilt-max', type=float, default=27.0)
    parser.add_argument('--seed', type=int, default=20261127)
    parser.add_argument('--save-blend', action='store_true', help='save edit-friendly scenes (large!)')
    parser.add_argument('--save-masks', action='store_true', help='binary polygon masks and per-instance masks')
    parser.add_argument('--resume', action='store_true', help='skip finished samples with PNG/TXT/JSON')
    parser.add_argument('--dry-run', action='store_true', help='show plan without Blender; validates CLI')
    a = parser.parse_args(args if args is not None else (sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]))
    if a.per_combo < 0 or a.normal_per_type < 0 or a.grid < 81 or a.size < 256 or a.samples < 1:
        parser.error('invalid counts or grid/size/samples; use >=0 counts, grid>=81, size>=256, samples>=1')
    if a.per_combo == a.normal_per_type == 0:
        parser.error('nothing to render')
    a.types = TYPES if a.only_types.strip().lower() == 'all' else tuple(s.strip() for s in a.only_types.split(',') if s.strip())
    a.kinds = DENT_KINDS if a.only_dents.strip().lower() == 'all' else tuple(s.strip() for s in a.only_dents.split(',') if s.strip())
    if not a.types or any(s not in TYPES for s in a.types) or len(set(a.types)) != len(a.types):
        parser.error('--only-types must be comma-separated unique Type1..Type10')
    if not a.kinds or any(s not in DENT_KINDS for s in a.kinds) or len(set(a.kinds)) != len(a.kinds):
        parser.error('--only-dents must be valid unique dent categories')
    a.template_script = a.template_script.resolve()
    a.outdir = a.outdir.resolve()
    return a


def load_v4(filename):
    if not filename.is_file():
        raise FileNotFoundError('Cannot find ORIGINAL V4 script: %s' % filename)
    spec = importlib.util.spec_from_file_location('comac_original_v4', str(filename))
    if not spec or not spec.loader:
        raise RuntimeError('Cannot import V4 source')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ('scene_setup', 'TEMPLATES', 'normal_surface', 'WIDTH', 'HEIGHT'):
        if not hasattr(module, attr):
            raise RuntimeError('Original V4 missing %s; use generate_aircraft_templates_v4.py' % attr)
    return module


def sample_specs(kind, rng, zones, width, height):
    """Draw independent physical geometry in metres; only predefined safe areas."""
    if kind == 'clustered_small':
        n = rng.randint(2, 4)
    else:
        n = 1
    zones = [z for z in zones if z[1] > z[0] and z[3] > z[2]]
    if not zones:
        raise ValueError('V4 template did not provide a safe free zone')
    dents = []

    def make_shape():
        if kind in ('round_shallow', 'round_deep'):
            radius = rng.uniform(.042, .090)
            axis_a, axis_b = radius, radius * rng.uniform(.86, 1.14)
        elif kind in ('elliptical_shallow', 'elliptical_deep'):
            radius = rng.uniform(.040, .080)
            ratio = rng.uniform(1.55, 2.8)
            axis_a, axis_b = radius * math.sqrt(ratio), radius / math.sqrt(ratio)
        elif kind == 'crease_like':
            radius = rng.uniform(.038, .068)
            ratio = rng.uniform(3.0, 4.5)
            axis_a, axis_b = radius * math.sqrt(ratio), radius / math.sqrt(ratio)
        else:
            axis_a, axis_b = rng.uniform(.027, .045), rng.uniform(.024, .043)
        depth = (rng.uniform(.0015, .0045) if 'shallow' in kind else
                 rng.uniform(.005, .014) if 'deep' in kind else
                 rng.uniform(.0018, .006) if kind == 'clustered_small' else
                 rng.uniform(.002, .010))
        irregularity = rng.uniform(.025, .12) if kind != 'crease_like' else rng.uniform(.07, .18)
        return dict(axis_a=axis_a, axis_b=axis_b, depth=depth,
                    rotation=rng.uniform(0, math.tau), power=rng.uniform(1.35, 2.25),
                    irregularity=irregularity, phase=rng.uniform(0, math.tau),
                    asymmetry=rng.uniform(-.15, .15), rim=rng.uniform(0, .07))

    for idx in range(n):
        proposal = make_shape()
        # Conservative circular keepout, including rotated long axis and deformation rim.
        pad = max(proposal['axis_a'], proposal['axis_b']) * 1.22 + .012
        valid = [zone for zone in zones if zone[1]-zone[0] > 2*pad and zone[3]-zone[2] > 2*pad]
        if not valid:
            # Tight templates: shrink shape, NEVER place on a seam/hardware by force.
            smallest_width = max(min(z[1]-z[0], z[3]-z[2]) for z in zones)
            shrink = min(1.0, .33 * smallest_width / max(proposal['axis_a'], proposal['axis_b']))
            if shrink < .42:
                raise RuntimeError('No sufficient free surface for a %s on this Type' % kind)
            proposal['axis_a'] *= shrink
            proposal['axis_b'] *= shrink
            pad = max(proposal['axis_a'], proposal['axis_b']) * 1.20 + .007
            valid = [zone for zone in zones if zone[1]-zone[0] > 2*pad and zone[3]-zone[2] > 2*pad]
            if not valid:
                raise RuntimeError('No safe free zone after shrinking a dent')
        placed = False
        for attempt in range(200):
            z = rng.choice(valid)
            cx = rng.uniform(z[0]+pad, z[1]-pad)
            cy = rng.uniform(z[2]+pad, z[3]-pad)
            # Distinct small dents; avoid duplicate heavy overlaps.
            if any(math.hypot(cx-d['center'][0], cy-d['center'][1]) <
                   .72 * (max(proposal['axis_a'], proposal['axis_b']) + max(d['axis_a'], d['axis_b']))
                   for d in dents):
                continue
            if abs(cx) + pad > width*.50 or abs(cy) + pad > height*.50:
                continue
            proposal['center'] = [cx, cy]
            proposal['instance_id'] = idx
            dents.append(proposal)
            placed = True
            break
        if not placed:
            raise RuntimeError('Could not place %s instance %s in clean zone' % (kind, idx))
    return dents


def dent_delta(x, y, d):
    """Smooth localized deformation of actual Blender surface in local metres."""
    dx, dy = x-d['center'][0], y-d['center'][1]
    c, s = math.cos(d['rotation']), math.sin(d['rotation'])
    u = (c*dx + s*dy)/d['axis_a']
    v = (-s*dx + c*dy)/d['axis_b']
    r = math.hypot(u, v)
    if r >= 1.0:
        return 0.0
    angle = math.atan2(v, u)
    # Irregular internal profile, with exactly zero displacement at the boundary.
    q = 1.0-r*r
    warp = 1.0 + d['irregularity']*(.55*math.sin(3*angle+d['phase']) + .35*math.cos(5*angle-d['phase']))
    asym = max(.72, min(1.30, 1.0+d['asymmetry']*u))
    depression = -d['depth']*pow(q, d['power'])*warp*asym
    rim = d['depth']*d['rim']*math.exp(-pow((r-.82)/.11, 2))*q
    return depression + rim


def mutate_skin(base, dents):
    """Edit only the surface mesh, without moving unchanged structure objects."""
    for v in base.data.vertices:
        x, y = v.co.x, v.co.y
        delta = sum(dent_delta(x, y, d) for d in dents)
        v.co.z += delta
    base.data.update()


def boundary_world(d, v4, family, geom, resolution=96):
    """Ground-truth footprint on the undeformed surface boundary; offset is zero there."""
    pts = []
    for k in range(resolution):
        a = math.tau*k/resolution
        u = d['axis_a']*math.cos(a)
        v = d['axis_b']*math.sin(a)
        c, s = math.cos(d['rotation']), math.sin(d['rotation'])
        x = d['center'][0]+c*u-s*v
        y = d['center'][1]+s*u+c*v
        z = v4.normal_surface(x,y,family,geom)
        pts.append((x,y,z))
    return pts


def projected_polygons(bpy, v4, kind, scene_meta, dents, size):
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view
    cam=bpy.context.scene.camera
    bpy.context.view_layer.update()
    output=[]
    for d in dents:
        points=[]
        for p in boundary_world(d,v4,kind,scene_meta['geometry']):
            coord=world_to_camera_view(bpy.context.scene,cam,Vector(p))
            if coord.z <= 0:
                raise RuntimeError('Dent projected behind the camera')
            points.append((coord.x,1.0-coord.y))
        x0=min(p[0] for p in points); x1=max(p[0] for p in points)
        y0=min(p[1] for p in points); y1=max(p[1] for p in points)
        if min(x0,y0) < .005 or max(x1,y1) > .995:
            raise RuntimeError('Dent footprint outside camera FOV: %.3f %.3f %.3f %.3f' % (x0,y0,x1,y1))
        if (x1-x0)*size < 8 or (y1-y0)*size < 8:
            raise RuntimeError('Dent bbox smaller than eight pixels')
        output.append(dict(bbox_xywh=[(x0+x1)/2,(y0+y1)/2,x1-x0,y1-y0], polygon=points))
    return output


def png_gray(path, width, height, pixels):
    """Write binary grayscale PNG from standard Python (works inside Blender)."""
    def chunk(name, data):
        return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data)&0xffffffff)
    raw=b''.join(b'\x00'+bytes(pixels[y*width:(y+1)*width]) for y in range(height))
    data=(b'\x89PNG\r\n\x1a\n'+
          chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,0,0,0,0))+
          chunk(b'IDAT',zlib.compress(raw,6))+chunk(b'IEND',b''))
    path.write_bytes(data)


def polygon_mask(poly, size):
    """Scanline fill of a polygon in image normalized (x,y)."""
    pts=[(x*size,y*size) for x,y in poly]
    mask=bytearray(size*size)
    for y in range(size):
        fy=y+.5
        xs=[]
        for a,b in zip(pts,pts[1:]+pts[:1]):
            if (a[1]<=fy<b[1]) or (b[1]<=fy<a[1]):
                t=(fy-a[1])/(b[1]-a[1])
                xs.append(a[0]+t*(b[0]-a[0]))
        xs.sort()
        for j in range(0,len(xs)-1,2):
            left=max(0,math.ceil(xs[j]-.5)); right=min(size-1,math.floor(xs[j+1]-.5))
            for x in range(left,right+1):
                mask[y*size+x]=255
    return mask


def paths_for(a, family, category, idx):
    stem='%s__%s__%05d' % (family,category,idx)
    stem_dir = a.outdir
    return dict(stem=stem, img=stem_dir/'images'/a.split/(stem+'.png'),
                label=stem_dir/'labels'/a.split/(stem+'.txt'),
                meta=stem_dir/'metadata'/a.split/(stem+'.json'),
                blend=stem_dir/'blends'/a.split/(stem+'.blend'),
                mask=stem_dir/'masks'/a.split/(stem+'.png'))


def ensure_parents(paths, a):
    for key in ('img','label','meta'):
        paths[key].parent.mkdir(parents=True,exist_ok=True)
    if a.save_blend:paths['blend'].parent.mkdir(parents=True,exist_ok=True)
    if a.save_masks:paths['mask'].parent.mkdir(parents=True,exist_ok=True)


def complete(paths, a):
    basic=all(paths[k].is_file() for k in ('img','label','meta'))
    optional=(not a.save_blend or paths['blend'].is_file()) and (not a.save_masks or paths['mask'].is_file())
    return basic and optional


def render_one(a, v4, bpy, family, category, idx):
    paths=paths_for(a,family,category,idx)
    ensure_parents(paths,a)
    if complete(paths,a):
        if a.resume:
            print('[SKIP]',paths['stem'],flush=True)
            return
        raise FileExistsError('Output already exists; use --resume or choose a new --outdir: %s' % paths['img'])
    cat_id = list(DENT_KINDS).index(category) if category!='normal' else 6
    seed=(a.seed + SPLIT_OFFSETS[a.split] + (int(family[4:])-1)*1_000_003 + cat_id*100_003 + idx*9_973)&0x7fffffff
    opts=SimpleNamespace(grid=a.grid,size=a.size,samples=a.samples,device=a.device,
                         exposure=a.exposure,light_scale=a.light_scale,
                         tilt_min=a.tilt_min,tilt_max=a.tilt_max)
    # Keep original V4 materials, lighting, geometry and layout.
    g_rng=random.Random(seed)
    view_rng=random.Random(seed+217)
    scene_meta=v4.scene_setup(bpy,family,g_rng,view_rng,opts,seed+217)
    base=bpy.data.objects.get('AircraftSkin_Base')
    if base is None or base.type!='MESH':
        raise RuntimeError('Original V4 AircraftSkin_Base mesh not found')
    dents=[]
    if category!='normal':
        # Resample dent if it would be cropped by the current perspective.
        test_rng=random.Random(seed+541)
        for attempt in range(60):
            specs=sample_specs(category,test_rng,scene_meta['reserved_free_zones_xy'],v4.WIDTH,v4.HEIGHT)
            try:
                projected=projected_polygons(bpy,v4,family,scene_meta,specs,a.size)
                dents=specs
                break
            except RuntimeError:
                pass
        else:
            raise RuntimeError('No valid in-frame dent placement for %s %s' % (family,category))
    else:
        projected=[]
    mutate_skin(base,dents)
    bpy.context.view_layer.update()
    sc=bpy.context.scene
    sc.render.filepath=str(paths['img'].resolve())
    sc.render.image_settings.file_format='PNG'
    sc.render.use_file_extension=True
    sc.render.resolution_percentage=100
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(paths['blend'].resolve()))
        # Saving .blend might rewrite filepath to //...; reset to absolute.
        sc.render.filepath=str(paths['img'].resolve())
    bpy.ops.render.render(write_still=True)
    if not paths['img'].is_file():
        result=bpy.data.images.get('Render Result')
        if result:result.save_render(filepath=str(paths['img'].resolve()),scene=sc)
    if not paths['img'].is_file():
        raise RuntimeError('Rendered image missing: %s' % paths['img'])
    lines=[]
    for p in projected:
        vals=p['bbox_xywh']
        lines.append('0 '+' '.join('%.7f'%x for x in vals))
    paths['label'].write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
    if a.save_masks:
        merged=bytearray(a.size*a.size)
        for k,p in enumerate(projected):
            one=polygon_mask(p['polygon'],a.size)
            indiv=paths['mask'].with_name(paths['stem']+'__inst%02d.png'%k)
            png_gray(indiv,a.size,a.size,one)
            for m,x in enumerate(one):
                if x:merged[m]=255
        png_gray(paths['mask'],a.size,a.size,merged)
    scene_meta.update({'class_name':'dent','class_id':0,'has_dent':bool(dents),'dent_kind':category,
                       'dent_count':len(dents),'dent_instances':dents,
                       'yolo_bboxes':[p['bbox_xywh'] for p in projected],
                       'segmentation_polygons':[p['polygon'] for p in projected],
                       'note':'Bboxes describe projected deformation support, not a human-verified visible defect. Structural components remain fixed; dents placed in V4 reserved free zones.',
                       'seed':seed,'split':a.split,'file_stem':paths['stem'],
                       'base_template_script':str(a.template_script),
                       'render_settings':{'size':a.size,'grid':a.grid,'samples':a.samples,'device':a.device,
                                          'exposure':a.exposure,'light_scale':a.light_scale}})
    paths['meta'].write_text(json.dumps(scene_meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[OK] %s %s %05d | instances=%s | %s' % (family,category,idx,len(dents),paths['img']),flush=True)


def main():
    a=get_args()
    total=len(a.types)*(len(a.kinds)*a.per_combo+a.normal_per_type)
    print('PLAN: %d images | types=%s kinds=%s split=%s' %(total,','.join(a.types),','.join(a.kinds),a.split),flush=True)
    print('OUTPUT:',a.outdir,flush=True)
    if a.dry_run:
        for family in a.types:
            for kind in a.kinds:
                for idx in range(a.per_combo):
                    print('PLAN:',paths_for(a,family,kind,idx)['img'])
            for idx in range(a.normal_per_type):
                print('PLAN:',paths_for(a,family,'normal',idx)['img'])
        return
    try:
        import bpy
    except ImportError as exc:
        raise RuntimeError('Run in Blender: blender --background --python inject_dents_v4.py -- [flags]') from exc
    v4=load_v4(a.template_script)
    if not set(a.types).issubset(set(v4.TEMPLATES)):
        raise RuntimeError('Original V4 does not expose all selected Type templates')
    for family in a.types:
        for kind in a.kinds:
            for idx in range(a.per_combo):
                render_one(a,v4,bpy,family,kind,idx)
        for idx in range(a.normal_per_type):
            render_one(a,v4,bpy,family,'normal',idx)
    print('DONE: %d planned samples.' %total,flush=True)


if __name__=='__main__':
    main()
