"""COMAC aircraft-skin NORMAL template preview generator (Blender 4.x / 5.x).

Generates ten Type1--Type10 dent-free aircraft-skin template families.
No dents are injected. No pixels from external photographs are used.

Examples (PowerShell, D:\\COMAC):
  & $blender --background --python .\\generate_aircraft_templates_v3.py -- --outdir .\\aircraft_templates_v3 --samples 24 --device gpu
  & $blender --background --python .\\generate_aircraft_templates_v3.py -- --only lap_joint --views 3 --samples 24 --device gpu

Design:
- BASE surface geometry stays in a separate object named AircraftSkin_Base.
- Seams, lap strips, rivets, screws, and scuffs are separate non-dent structures.
- geometry_seed is invariant across views of the same template family.
- Captures image, editable Blender scene, and metadata for follow-on dent injection.
- Realistic *inspired* procedural geometries, NOT aerospace CAD replicas.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

TEMPLATES = {
    'Type1': '平整喷漆蒙皮 (Plain Painted Skin)',
    'Type2': '连续弧形蒙皮 (Curved Fuselage Skin)',
    'Type3': '单接缝与板边 (Single Seam)',
    'Type4': '多接缝与拼板 (Multi-Panel Junction)',
    'Type5': '铆钉与埋头紧固件 (Rivet / Flush Fastener)',
    'Type6': '搭接板与铆接接头 (Riveted Lap Joint)',
    'Type7': '检修盖板与螺钉 (Access Panel)',
    'Type8': '翼面边缘与大曲率过渡 (Wing Leading Edge)',
    'Type9': '铰链与控制面连接 (Control Surface Hinge)',
    'Type10': '转角与异形连接 (Oblique Corner Joint)',
}

PALETTES = {
    'Type1': (.54,.56,.55),
    'Type2': (.55,.57,.58),
    'Type3': (.52,.545,.54),
    'Type4': (.53,.55,.55),
    'Type5': (.54,.57,.56),
    'Type6': (.52,.545,.54),
    'Type7': (.59,.60,.59),
    'Type8': (.53,.56,.57),
    'Type9': (.47,.50,.51),
    'Type10': (.56,.57,.54),
}


WIDTH, HEIGHT = 1.78, 1.34  # metres, local patch (not an actual aircraft part spec)


def cli():
    ap = argparse.ArgumentParser(description='Preview 5 dent-free realistic aircraft skin template families in Blender')
    ap.add_argument('--outdir', type=Path, default=Path('aircraft_templates_v4'))
    ap.add_argument('--only', choices=['all', *TEMPLATES], default='all', help='one template or all five')
    ap.add_argument('--variants', type=int, default=1, help='distinct randomized STRUCTURES per template family')
    ap.add_argument('--views', type=int, default=1, help='different cameras/lights for each structure')
    ap.add_argument('--seed', type=int, default=20261124)
    ap.add_argument('--grid', type=int, default=181, help='base panel mesh vertices per axis')
    ap.add_argument('--size', type=int, default=900, help='RGB output width and height')
    ap.add_argument('--samples', type=int, default=24, help='Cycles samples')
    ap.add_argument('--device', choices=('gpu', 'cpu'), default='gpu')
    ap.add_argument('--exposure', type=float, default=-0.95, help='EV relative exposure; lower = darker')
    ap.add_argument('--light-scale', type=float, default=0.88, help='scale area light energy; lower = dimmer')
    ap.add_argument('--tilt-min', type=float, default=8.0, help='min camera angle from panel normal in degrees')
    ap.add_argument('--tilt-max', type=float, default=27.0, help='max camera angle from panel normal in degrees')
    ap.add_argument('--no-blend', action='store_true', help='save only PNG/metadata, no editable blend')
    ap.add_argument('--list-types', '--list-templates', dest='list_templates', action='store_true', help='print Type1 ... Type10; does not require Blender')
    ap.add_argument('--dry-run', action='store_true', help='print planned outputs; does not require Blender')
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
    if a.views < 1 or a.variants < 1 or a.grid < 81 or a.size < 256 or a.samples < 1:
        ap.error('--variants >= 1, --views >= 1, --grid >= 81, --size >= 256, --samples >= 1 required')
    if not (0 <= a.tilt_min <= a.tilt_max < 70) or a.light_scale <= 0:
        ap.error('require 0 <= --tilt-min <= --tilt-max < 70 and --light-scale > 0')
    a.outdir = a.outdir.resolve()
    return a


def normal_surface(x, y, family, geom):
    """Undamaged continuous painted skin surface, local coordinates in metres.

    All shape changes here are broad background curvature, NOT impact dents.
    This function remains available for future dent injection.
    """
    if family == 'Type2':
        z = 0.065 - x*x / 7.0 + .004 * y*y
    elif family == 'Type8':
        # Rounded external wing/leading-edge region with visibly stronger curvature.
        z = .11 - .21*x*x + .005*y*y
    elif family == 'Type10':
        u = y - (.29*x + .08)
        z = .015*(x*x-.3*y*y) + .005*math.tanh(u/.13)
    elif family == 'Type9':
        z = .012*(x*x-.4*y*y) + .005*math.tanh(y/.16)
    else:
        z = .009 * (x*x - .42*y*y)
    z += geom['global_wave'] * math.sin(2.35*x + .95*y + geom['phase'])
    z += .0007 * math.sin(8.0*x + 2.3*y + geom['phase']*.3)
    return z


def create_collection(bpy, name):
    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)
    return collection


def move_to_collection(obj, collection):
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def principled_material(bpy, name, rgb, metallic=0.25, roughness=0.48, texture=False, rng=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*rgb, 1)
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Roughness'].default_value = roughness
    if texture:
        n = mat.node_tree.nodes
        links = mat.node_tree.links
        base = n.new('ShaderNodeTexNoise')
        base.inputs['Scale'].default_value = (rng.uniform(18, 33) if rng else 25)
        base.inputs['Detail'].default_value = 2
        ramp = n.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position = .14
        ramp.color_ramp.elements[1].position = .88
        ramp.color_ramp.elements[0].color = tuple(max(.04, c*.91) for c in rgb) + (1,)
        ramp.color_ramp.elements[1].color = tuple(min(.95, c*1.07) for c in rgb) + (1,)
        links.new(base.outputs['Fac'], ramp.inputs['Fac'])
        links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
        detail = n.new('ShaderNodeTexNoise')
        detail.inputs['Scale'].default_value = (rng.uniform(150, 270) if rng else 200)
        detail.inputs['Detail'].default_value = 2
        bump = n.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = .09
        bump.inputs['Distance'].default_value = .00013
        links.new(detail.outputs['Fac'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def base_mesh(bpy, coll, family, geom, grid, mat):
    verts, faces = [], []
    for j in range(grid):
        y = -HEIGHT/2 + HEIGHT*j/(grid-1)
        for i in range(grid):
            x = -WIDTH/2 + WIDTH*i/(grid-1)
            verts.append((x, y, normal_surface(x,y,family,geom)))
    for j in range(grid-1):
        for i in range(grid-1):
            k = j*grid+i
            faces.append((k,k+1,k+1+grid,k+grid))
    mesh = bpy.data.meshes.new('AircraftSkin_BaseMesh')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new('AircraftSkin_Base', mesh)
    coll.objects.link(obj)
    mesh.materials.append(mat)
    for face in mesh.polygons:
        face.use_smooth = True
    thick = obj.modifiers.new('SheetThickness', 'SOLIDIFY')
    thick.thickness = .0016
    return obj


def mat_curve(bpy, coll, name, points, family, geom, material, thickness=.0014, zoffset=.002):
    """3D-polyline following undamaged base surface; points are local XY coordinates."""
    if len(points) < 2:
        return None
    cu = bpy.data.curves.new(name+'_Curve', 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = thickness
    cu.bevel_resolution = 2
    spline = cu.splines.new('POLY')
    spline.points.add(len(points)-1)
    for idx, (x,y) in enumerate(points):
        zz = normal_surface(x,y,family,geom) + zoffset
        spline.points[idx].co = (x,y,zz,1)
    ob = bpy.data.objects.new(name,cu)
    coll.objects.link(ob)
    ob.data.materials.append(material)
    return ob


def linspace_xy(x1,y1,x2,y2,n=100):
    return [(x1+(x2-x1)*i/(n-1), y1+(y2-y1)*i/(n-1)) for i in range(n)]


def band_ribbon(bpy, coll, name, points, width, height, family, geom, mat):
    """Raised strip following surface, bevel-like cross-section (separate from dent-able base)."""
    if len(points) < 2:
        return None
    profiles = [-.5,-.475,-.39,-.30,0,.30,.39,.475,.5]
    rise = [0,.19,.84,1,1,1,.84,.19,0]
    vertices=[]
    n=len(points);c=len(profiles)
    for i,(x,y) in enumerate(points):
        a=points[max(0,i-1)];b=points[min(n-1,i+1)]
        dx,dy=b[0]-a[0],b[1]-a[1]
        norm=max(1e-8, math.hypot(dx,dy))
        nx,ny=-dy/norm,dx/norm
        for p,r in zip(profiles,rise):
            xx=x+nx*p*width; yy=y+ny*p*width
            zz=normal_surface(xx,yy,family,geom)+.0014+r*height
            vertices.append((xx,yy,zz))
    faces=[]
    for i in range(n-1):
        for j in range(c-1):
            k=i*c+j
            faces.append((k,k+c,k+c+1,k+1))
    mesh=bpy.data.meshes.new(name+'_Mesh')
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    obj=bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    mesh.materials.append(mat)
    for f in mesh.polygons:f.use_smooth=True
    return obj


def seam(bpy, coll, name, pts, family, geom, dark, light):
    # Optical contact edge: narrow dark gap and tiny adjacent highlight.
    mat_curve(bpy, coll, name+'_Gap', pts, family,geom,dark,thickness=.0009,zoffset=.0024)
    points=[(x,y-.003) for x,y in pts]  # mild offset; enough for preview, not CAD geometry
    mat_curve(bpy, coll, name+'_Lip', points, family,geom,light,thickness=.00065,zoffset=.0030)


def add_rivet(bpy, coll, x, y, family, geom, mat, r=.008):
    z=normal_surface(x,y,family,geom)+.0031
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,radius=1,location=(x,y,z))
    o=bpy.context.object
    o.name='FlushRivet'
    o.scale=(r,r,.0025)
    o.data.materials.append(mat)
    move_to_collection(o,coll)
    for f in o.data.polygons:f.use_smooth=True


def add_rivet_row(bpy, coll, start, end, family, geom, mat, count=9, r=.008, offset=(0,0)):
    for i in range(count):
        t=i/(count-1)
        x=start[0]*(1-t)+end[0]*t + offset[0]
        y=start[1]*(1-t)+end[1]*t + offset[1]
        if -WIDTH*.49 < x < WIDTH*.49 and -HEIGHT*.49 < y < HEIGHT*.49:
            add_rivet(bpy,coll,x,y,family,geom,mat,r)


def add_screw(bpy, coll, x, y, family, geom, mat_screw, mat_slot, radius=.016, angle=0):
    z=normal_surface(x,y,family,geom)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=radius,depth=.0035,location=(x,y,z+.004))
    ob=bpy.context.object;ob.name='SlottedFastener';ob.data.materials.append(mat_screw)
    for face in ob.data.polygons:face.use_smooth=True
    move_to_collection(ob,coll)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x,y,z+.0063))
    slot=bpy.context.object;slot.name='FastenerSlot'
    slot.dimensions=(radius*1.35,radius*.15,.0007)
    slot.rotation_euler[2]=angle
    slot.data.materials.append(mat_slot)
    move_to_collection(slot,coll)


def rounded_rect(xmin,xmax,ymin,ymax,r=.06,segments=8):
    pts=[]
    corners=[(xmax-r,ymin+r,-math.pi/2,0),
             (xmax-r,ymax-r,0,math.pi/2),
             (xmin+r,ymax-r,math.pi/2,math.pi),
             (xmin+r,ymin+r,math.pi,3*math.pi/2)]
    for cx,cy,a0,a1 in corners:
        for j in range(segments+1):
            a=a0+(a1-a0)*j/segments
            pts.append((cx+r*math.cos(a),cy+r*math.sin(a)))
    pts.append(pts[0])
    return pts


def add_scuffs(bpy,coll,family,geom,rng,mat,n=5):
    for k in range(n):
        x=rng.uniform(-.68,.68);y=rng.uniform(-.48,.48)
        angle=rng.uniform(-math.pi,math.pi)
        length=rng.uniform(.035,.11)
        amp=rng.uniform(.0002,.0016)
        pts=[]
        for i in range(13):
            t=i/12-.5
            bx=x+length*t*math.cos(angle)
            by=y+length*t*math.sin(angle)
            bx+=amp*math.sin(6*t+k)*math.sin(angle)
            by+=amp*math.sin(6*t+k)*math.cos(angle)
            pts.append((bx,by))
        mat_curve(bpy,coll,'LightScuff',pts,family,geom,mat,thickness=.00018,zoffset=.0019)


def add_hinge_knuckle(bpy, coll, x, y, family, geom, mat, length=.072):
    """A small hinge barrel aligned with X, on top of a control-surface gap."""
    z=normal_surface(x,y,family,geom)+.013
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=.015, depth=length, location=(x,y,z))
    ob=bpy.context.object
    ob.name='Hinge_Barrel'
    ob.rotation_euler[1] = math.pi/2
    ob.data.materials.append(mat)
    move_to_collection(ob,coll)
    for p in ob.data.polygons:p.use_smooth=True
    return ob


def build_structure(bpy, coll, family, geom, rng, mats):
    """Ten undamaged aircraft-skin structural families; no dents and no dent labels."""
    band, joint, lip, rivet, screw, slot = (mats[k] for k in
                                       ['band','joint','lip','rivet','screw','slot'])
    free_zones = []
    if family == 'Type1':
        # Painted exterior panel, deliberately free of visible fasteners and damage.
        free_zones=[[-.74,.74,-.52,.52]]

    elif family == 'Type2':
        # Curved exterior cylindrical fuselage with just one faint panel edge.
        x0=rng.uniform(-.57,-.38)
        seam(bpy,coll,'LongCurvedPanelJoin',linspace_xy(x0,-.66,x0,.66,100),family,geom,joint,lip)
        if rng.random()<.7:
            y0=rng.uniform(-.48,-.29)
            seam(bpy,coll,'CircumferentialJoin',linspace_xy(-.88,y0,.88,y0,100),family,geom,joint,lip)
        free_zones=[[-.18,.75,-.23,.52]]

    elif family == 'Type3':
        # One straight/oblique skin joint: gap plus lip, one partial fastener row.
        x0=rng.uniform(-.20,.16)
        m=rng.uniform(-.24,.25)
        pts=linspace_xy(-.89,x0-m*.89,.89,x0+m*.89,120)
        seam(bpy,coll,'SinglePanelSeam',pts,family,geom,joint,lip)
        if rng.random()<.75:
            a=(pts[12][0],pts[12][1]+.036)
            b=(pts[-13][0],pts[-13][1]+.036)
            add_rivet_row(bpy,coll,a,b,family,geom,rivet,count=rng.randint(8,12),r=.0065)
        free_zones=[[-.72,.69,-.53,x0-.12]]

    elif family == 'Type4':
        # Multiple connected sheets and joint intersections, with fasteners beside the seams.
        x0=rng.uniform(-.41,-.27);x1=rng.uniform(.26,.46)
        y0=rng.uniform(-.25,-.12)
        for x in (x0,x1):
            seam(bpy,coll,'MultiPanelVertical',linspace_xy(x,-.66,x,.66,95),family,geom,joint,lip)
            add_rivet_row(bpy,coll,(x+.035,-.55),(x+.035,.54),family,geom,rivet,9,r=.0062)
        seam(bpy,coll,'MultiPanelHorizontal',linspace_xy(-.89,y0,.89,y0,105),family,geom,joint,lip)
        if rng.random()<.75:
            add_rivet_row(bpy,coll,(-.82,y0-.035),(.80,y0-.035),family,geom,rivet,12,r=.0062)
        free_zones=[[x0+.10,x1-.10,y0+.12,.52]]

    elif family == 'Type5':
        # Rivet arrays / flush fasteners in a relatively featureless painted exterior.
        row_count=rng.choice([2,3,4]); rows=sorted(rng.sample([-.43,-.13,.16,.43],row_count))
        for i,y in enumerate(rows):
            add_rivet_row(bpy,coll,(-.78,y),(.79,y),family,geom,rivet,10+i%3,r=.0074)
            if i%2==0:
                seam(bpy,coll,'LowProfileRivetLine',linspace_xy(-.89,y-.029,.89,y-.029,90),family,geom,joint,lip)
        if rng.random()<.65:
            for x in (-.53,.52):
                add_screw(bpy,coll,x,.54,family,geom,screw,slot,radius=.013,angle=rng.uniform(0,math.pi))
        free_zones=[[-.65,.65,-.54,.54]]

    elif family == 'Type6':
        # Physically motivated painted lap strap with TWO adjacent rivet lines.
        y0=rng.uniform(-.10,.16)
        strip=linspace_xy(-.92,y0,.92,y0,125)
        band_ribbon(bpy,coll,'LapJoint_Overlap',strip,.133,.0042,family,geom,band)
        for side in (-1,1):
            yy=y0+side*.061
            seam(bpy,coll,'LapJointEdge',linspace_xy(-.90,yy,.90,yy,100),family,geom,joint,lip)
            add_rivet_row(bpy,coll,(-.79,y0+side*.037),(.79,y0+side*.037),family,geom,rivet,11,r=.0074)
        free_zones=[[-.7,.7,-.54,y0-.16],[-.7,.7,y0+.16,.53]]

    elif family == 'Type7':
        # Gently inset access hatch. Outline follows the curved base surface.
        cx=rng.uniform(-.06,.07);cy=rng.uniform(-.04,.05)
        w=rng.uniform(.48,.58);h=rng.uniform(.30,.36)
        border=rounded_rect(cx-w,cx+w,cy-h,cy+h,.075,10)
        inner=rounded_rect(cx-w+.013,cx+w-.013,cy-h+.013,cy+h-.013,.068,10)
        mat_curve(bpy,coll,'AccessPanelInsetGap',border,family,geom,joint,thickness=.0015,zoffset=.0020)
        mat_curve(bpy,coll,'AccessPanelLip',inner,family,geom,lip,thickness=.0011,zoffset=.0028)
        for sx in (cx-w+.075,cx+w-.075):
            for sy in (cy-h+.062,cy+h-.062):
                add_screw(bpy,coll,sx,sy,family,geom,screw,slot,radius=.013,angle=rng.uniform(0,math.pi))
        for sx in (cx-.19,cx+.19):
            for sy in (cy-h+.025,cy+h-.025):
                add_screw(bpy,coll,sx,sy,family,geom,screw,slot,radius=.011,angle=rng.uniform(0,math.pi))
        free_zones=[[cx-w+.16,cx+w-.16,cy-h+.14,cy+h-.14]]

    elif family == 'Type8':
        # Strongly curved leading edge / fairing with spanwise assembly seam.
        x0=rng.uniform(-.48,-.30)
        seam(bpy,coll,'CurvedLeadingEdgePanel',linspace_xy(x0,-.66,x0,.66,105),family,geom,joint,lip)
        add_rivet_row(bpy,coll,(x0+.051,-.55),(x0+.051,.55),family,geom,rivet,10,r=.0063)
        if rng.random()<.75:
            seam(bpy,coll,'WingSpanSeam',linspace_xy(-.88,.37,.88,.37,100),family,geom,joint,lip)
        free_zones=[[-.12,.77,-.33,.25]]

    elif family == 'Type9':
        # External control-surface hinge points, on an articulated panel gap.
        seam(bpy,coll,'ControlSurfaceGap',linspace_xy(-.88,0,.88,0,135),family,geom,joint,lip)
        band_ribbon(bpy,coll,'ControlSurfaceUpperMount',linspace_xy(-.88,.080,.88,.080,105),.105,.0030,family,geom,band)
        band_ribbon(bpy,coll,'ControlSurfaceLowerMount',linspace_xy(-.88,-.078,.88,-.078,105),.097,.0028,family,geom,band)
        for x in (-.60,-.30,0,.30,.60):
            # Alternating hinge knuckles and paired mount fasteners.
            add_hinge_knuckle(bpy,coll,x,0,family,geom,screw,length=.072)
            add_rivet(bpy,coll,x,.099,family,geom,rivet,r=.008)
            add_rivet(bpy,coll,x,-.100,family,geom,rivet,r=.008)
        free_zones=[[-.75,.75,.24,.53],[-.75,.75,-.53,-.23]]

    elif family == 'Type10':
        # Diagonal skin joint meeting a second structural break at an irregular angle.
        diagonal=linspace_xy(-.87,-.47,.55,.43,130)
        band_ribbon(bpy,coll,'ObliqueAttachmentStrap',diagonal,.075,.0038,family,geom,band)
        seam(bpy,coll,'ObliqueJointEdge',diagonal,family,geom,joint,lip)
        add_rivet_row(bpy,coll,(-.68,-.32),(.40,.38),family,geom,rivet,10,r=.0070,offset=(-.012,.040))
        cross=linspace_xy(.25,-.66,.25,.66,96)
        seam(bpy,coll,'CornerPanelBreak',cross,family,geom,joint,lip)
        for y in (-.40,.03,.44):
            add_screw(bpy,coll,.30,y,family,geom,screw,slot,radius=.012,angle=rng.uniform(0,math.pi))
        free_zones=[[-.77,-.32,.06,.52],[.43,.77,-.45,.30]]

    else:
        raise ValueError(f'Unknown template: {family}')
    return free_zones


def point_at(ob, target):
    from mathutils import Vector
    ob.rotation_euler=(Vector(target)-ob.location).to_track_quat('-Z','Y').to_euler()


def add_area(bpy, coll, name, loc, target, power, width, height, rgb):
    bpy.ops.object.light_add(type='AREA', location=loc)
    obj=bpy.context.object
    obj.name=name;obj.data.energy=power
    obj.data.shape='RECTANGLE';obj.data.size=width;obj.data.size_y=height
    obj.data.color=rgb
    point_at(obj,target)
    move_to_collection(obj,coll)
    return obj


def make_camera(bpy, coll, rng, family, opts):
    from mathutils import Quaternion, Vector
    # mild camera obliquity / perspective; avoid overly top-down orthographic look
    tilt_deg=rng.uniform(opts.tilt_min,opts.tilt_max)
    tilt=math.tan(math.radians(tilt_deg))  # horizontal displacement / distance
    azimuth=rng.uniform(-math.pi,math.pi)
    z=rng.uniform(2.12,2.48)
    target=Vector((rng.uniform(-.045,.045),rng.uniform(-.045,.045),0))
    cam_pos=target+Vector((z*tilt*math.cos(azimuth),z*tilt*math.sin(azimuth),z))
    bpy.ops.object.camera_add(location=cam_pos)
    cam=bpy.context.object;cam.name='InspectionCamera'
    point_at(cam,target)
    roll=math.radians(rng.uniform(-9,9))
    cam.rotation_euler=(cam.rotation_euler.to_quaternion() @ Quaternion((0,0,1),roll)).to_euler()
    cam.data.type='PERSP';cam.data.lens=rng.uniform(43,50);cam.data.sensor_width=36.0
    cam.data.clip_start=.05;cam.data.clip_end=20
    move_to_collection(cam,coll)
    bpy.context.scene.camera=cam
    return cam,tilt_deg,roll


def make_lights(bpy, coll, rng, opts):
    # Muted inspection lighting; brighter on seam edges, no blown-out white metal.
    power_main=rng.uniform(130,205)*opts.light_scale
    pos=(-1.1+rng.uniform(-.3,.2),.8+rng.uniform(-.3,.3),1.15+rng.uniform(-.15,.3))
    add_area(bpy,coll,'ObliqueMain',pos,(0,0,0),power_main,1.10,.60,(1.0,.985,.965))
    add_area(bpy,coll,'SoftFill',(1.15,-.35,1.55),(0,0,0),rng.uniform(48,90)*opts.light_scale,1.25,.90,(.87,.92,1.0))
    if rng.random()<.75:
        add_area(bpy,coll,'GrazingStrip',(-.25,-.7,.45),(0,-.12,0),rng.uniform(16,38)*opts.light_scale,1.05,.06,(1,1,.98))
    world=bpy.data.worlds.new('MutedOvercastWorld');world.use_nodes=True
    bg=world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value=(.38,.40,.41,1)
    bg.inputs['Strength'].default_value=.35
    bpy.context.scene.world=world
    return {'main_power_w':power_main,'main_position':list(pos)}


def set_device(bpy,mode):
    s=bpy.context.scene
    if mode=='cpu':
        s.cycles.device='CPU';return 'CPU'
    try:
        import addon_utils
        if 'cycles' not in bpy.context.preferences.addons:
            addon_utils.enable('cycles',default_set=False)
        prefs=bpy.context.preferences.addons['cycles'].preferences
        for backend in ('OPTIX','CUDA'):
            try:
                prefs.compute_device_type=backend;prefs.get_devices()
                matches=[d for d in prefs.devices if d.type==backend]
                if matches:
                    for device in prefs.devices:device.use=(device.type==backend)
                    s.cycles.device='GPU'
                    return backend
            except Exception as error:
                print(f'[GPU {backend}] {error}',flush=True)
    except Exception as error:
        print(f'[GPU] {error}',flush=True)
    print('[WARN] GPU unavailable; falling back to CPU.',flush=True)
    s.cycles.device='CPU'
    return 'CPU'


def scene_setup(bpy, family, geometry_rng, view_rng, opts, scene_seed):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=1.0
    structure=create_collection(bpy,'Structure_DentFree')
    skin_coll=create_collection(bpy,'Skin_Surface_DentInjectHere')
    cam_coll=create_collection(bpy,'Camera')
    light_coll=create_collection(bpy,'Lighting')
    env_coll=create_collection(bpy,'Background')
    geom={'global_wave':geometry_rng.uniform(.0013,.0037),
          'phase':geometry_rng.uniform(0,math.tau)}
    paint_color=tuple(min(.85,max(.2,c+geometry_rng.uniform(-.038,.038))) for c in PALETTES[family])
    paint=principled_material(bpy,'SatinPaintedAircraftSkin',paint_color,
                             metallic=geometry_rng.uniform(.06,.19),
                             roughness=geometry_rng.uniform(.46,.62),
                             texture=True,rng=geometry_rng)
    mats={
        'band':principled_material(bpy,'RaisedPaintedStrip',tuple(c*.96 for c in paint_color),.24,.50),
        'joint':principled_material(bpy,'NarrowPanelGap',(.19,.20,.205),.12,.78),
        'lip':principled_material(bpy,'JointLipHighlight',tuple(min(.91,c*1.10) for c in paint_color),.25,.42),
        'rivet':principled_material(bpy,'FlushRivetHead',tuple(c*.97 for c in paint_color),.17,.55),
        'screw':principled_material(bpy,'ScrewHead',(.43,.45,.45),.38,.49),
        'slot':principled_material(bpy,'RecessedScrewSlot',(.11,.11,.10),.2,.70),
        'scratch':principled_material(bpy,'TinyScuffMark',(.40,.42,.42),.13,.8),
    }
    base_mesh(bpy,skin_coll,family,geom,opts.grid,paint)
    zones=build_structure(bpy,structure,family,geom,geometry_rng,mats)
    add_scuffs(bpy,structure,family,geom,geometry_rng,mats['scratch'],n=(0 if family in ('Type1','Type2') else geometry_rng.randint(1,3)))
    # Background is a matte platform below panel, not part of aircraft geometry.
    bgmat=principled_material(bpy,'NeutralStudioBackdrop',(.14,.15,.16),0,.82)
    bpy.ops.mesh.primitive_plane_add(size=8,location=(0,0,-.24))
    bg=bpy.context.object;bg.name='NeutralBackdrop';bg.data.materials.append(bgmat)
    move_to_collection(bg,env_coll)
    cam,tilt,roll=make_camera(bpy,cam_coll,view_rng,family,opts)
    lighting=make_lights(bpy,light_coll,view_rng,opts)
    scene.render.engine='CYCLES'
    backend=set_device(bpy,opts.device)
    scene.cycles.samples=opts.samples
    scene.cycles.use_adaptive_sampling=True
    scene.cycles.use_denoising=True
    scene.cycles.seed=int(scene_seed%(2**31-1))
    scene.render.resolution_x=opts.size
    scene.render.resolution_y=opts.size
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.film_transparent=False
    scene.view_settings.view_transform='AgX'
    scene.view_settings.exposure=opts.exposure
    bpy.context.view_layer.update()
    return {'template':family,'dent_count':0, 'seed':scene_seed, 'type_id':family, 'has_dent':False,
            'surface_size_m':[WIDTH,HEIGHT], 'reserved_free_zones_xy':zones,
            'note':'Real-photo-inspired procedural structural template. No dent; approximate normal skin; not production aerospace CAD. Validate any future dent injection against nearby objects.',
            'geometry':geom, 'paint_base_rgb':paint_color,'camera':{
                'location':list(cam.location), 'lens_mm':cam.data.lens,
                'matrix_world':[list(r) for r in cam.matrix_world],
                'tilt_degrees':tilt,'roll_rad':roll},'lighting':lighting,
            'render':{'device':backend,'samples':opts.samples,'size':opts.size,
                      'exposure_ev':opts.exposure,'light_scale':opts.light_scale,'view_transform':'AgX'},
            'blender_version':bpy.app.version_string}


def run():
    opts=cli()
    keys=list(TEMPLATES) if opts.only=='all' else [opts.only]
    if opts.list_templates:
        print(json.dumps(TEMPLATES,ensure_ascii=False,indent=2));return
    print('TEMPLATES:',[(key,TEMPLATES[key]) for key in keys],flush=True)
    print('OUTPUT:',opts.outdir,'STRUCTURAL VARIANTS:',opts.variants,'VIEWS:',opts.views,'SIZE:',opts.size,flush=True)
    if opts.dry_run:
        for key in keys:
            for variant in range(opts.variants):
                for v in range(opts.views):
                    print(f'PLAN: {key}/{key}_v{variant:02d}_view{v:02d}.png')
        return
    try:
        import bpy
    except ImportError as exc:
        raise RuntimeError('Use Blender to run this script: blender --background --python ... -- [options]') from exc
    opts.outdir.mkdir(parents=True,exist_ok=True)
    for tidx,key in enumerate(keys):
        for variant in range(opts.variants):
            for v in range(opts.views):
                path=opts.outdir/key/f'{key}_v{variant:02d}_view{v:02d}.png'
                path.parent.mkdir(parents=True,exist_ok=True)
                gseed=opts.seed + list(TEMPLATES).index(key)*13007 + variant*17009
                vseed=gseed+v*7019+37
                geom_rng=random.Random(gseed)
                view_rng=random.Random(vseed)
                meta=scene_setup(bpy,key,geom_rng,view_rng,opts,vseed)
                meta['template_description_zh']=TEMPLATES[key]
                meta['geometry_seed']=gseed
                meta['structural_variant']=variant
                meta['view_index']=v
                bpy.context.scene.render.filepath=str(path.resolve())
                bpy.context.scene.render.image_settings.file_format='PNG'
                bpy.context.scene.render.use_file_extension=True
                if not opts.no_blend:
                    bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix('.blend').resolve()))
                # Reassert absolute render filepath: saving a .blend can rewrite it
                # into a relative // path on some Blender configurations.
                bpy.context.scene.render.filepath=str(path.resolve())
                bpy.ops.render.render(write_still=True)
                if not path.is_file():
                    # Blender sometimes changes relative paths on .blend saving.
                    render_result=bpy.data.images.get('Render Result')
                    if render_result is not None:
                        render_result.save_render(filepath=str(path.resolve()), scene=bpy.context.scene)
                if not path.is_file():
                    raise RuntimeError(f'PNG render did not save: {path}')
                (path.with_suffix('.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
                print(f'[OK] {key} variant={variant} view={v} -> {path} | backend={meta["render"]["device"]}',flush=True)
    print('Done. No dents have been generated.',flush=True)


if __name__=='__main__':
    run()
