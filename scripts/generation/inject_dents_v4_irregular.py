
"""
COMAC V4 - Irregular Dent Generator

Blender: 5.2.x

Required files:
    generate_aircraft_templates_v4.py
    inject_dents_v4.py

Features:
    Type1 - Type10 aircraft templates
    Six irregular dent families
    Close-up camera
    Strong directional reflection
    YOLO bounding boxes
    Optional masks and Blender scenes
"""

import importlib.util
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_SCRIPT = ROOT / "inject_dents_v4.py"

if not BASE_SCRIPT.is_file():
    raise FileNotFoundError(
        f"Missing inject_dents_v4.py in {ROOT}"
    )

spec = importlib.util.spec_from_file_location(
    "comac_base_inject",
    str(BASE_SCRIPT)
)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)

_original_load_v4 = base.load_v4
_original_project = base.projected_polygons


# ===========================================================
# 1. Aircraft template, structural details and lighting
# ===========================================================

def load_styled_v4(source):
    v4 = _original_load_v4(source)

    old_rivet = v4.add_rivet
    old_screw = v4.add_screw
    old_band = v4.band_ribbon
    old_setup = v4.scene_setup

    # -------------------------------------------------------
    # Stronger seams
    # -------------------------------------------------------

    def seam(
        bpy, coll, name, pts,
        family, geom, dark, light
    ):
        v4.mat_curve(
            bpy, coll, name + "_Gap",
            pts, family, geom, dark,
            thickness=0.0028,
            zoffset=0.0031
        )

        if len(pts) > 1:
            lip = []

            for i, (x, y) in enumerate(pts):
                x0, y0 = pts[max(0, i - 1)]
                x1, y1 = pts[min(i + 1, len(pts) - 1)]

                dx = x1 - x0
                dy = y1 - y0
                norm = max(1e-8, math.hypot(dx, dy))

                lip.append((
                    x - 0.0055 * dy / norm,
                    y + 0.0055 * dx / norm
                ))

            v4.mat_curve(
                bpy, coll, name + "_Lip",
                lip, family, geom, light,
                thickness=0.00135,
                zoffset=0.0039
            )

    # -------------------------------------------------------
    # More visible rivets
    # -------------------------------------------------------

    def rivet(
        bpy, coll, x, y,
        family, geom, mat, r=0.008
    ):
        old_rivet(
            bpy, coll, x, y,
            family, geom, mat,
            r=r * 1.45
        )

        obj = bpy.context.object

        if obj and obj.name.startswith("FlushRivet"):
            obj.scale.z *= 1.45
            obj.location.z += 0.00035

            gap = bpy.data.materials.get(
                "NarrowPanelGap"
            )

            if gap:
                rr = r * 1.55

                ring = [
                    (
                        x + rr * math.cos(k * math.tau / 24),
                        y + rr * math.sin(k * math.tau / 24)
                    )
                    for k in range(25)
                ]

                v4.mat_curve(
                    bpy, coll, "RivetSeat",
                    ring, family, geom, gap,
                    thickness=0.00055,
                    zoffset=0.0020
                )

        return obj

    def screw(
        bpy, coll, x, y,
        family, geom, mat_screw,
        mat_slot, radius=0.016, angle=0
    ):
        return old_screw(
            bpy, coll, x, y,
            family, geom,
            mat_screw, mat_slot,
            radius=radius * 1.20,
            angle=angle
        )

    def band(
        bpy, coll, name, points,
        width, height, family, geom, mat
    ):
        return old_band(
            bpy, coll, name, points,
            width, height * 1.25,
            family, geom, mat
        )

    # -------------------------------------------------------
    # Directional reflection
    # -------------------------------------------------------

    def lights(bpy, coll, rng, opts):
        power = rng.uniform(210, 300) * opts.light_scale
        pos = (-1.20, 0.32, 0.52)

        v4.add_area(
            bpy, coll, "DirectionalReflection",
            pos, (0, 0, 0),
            power, 0.95, 0.24,
            (1, 0.98, 0.95)
        )

        v4.add_area(
            bpy, coll, "LowFill",
            (1.3, -0.5, 1.55),
            (0, 0, 0),
            rng.uniform(48, 75) * opts.light_scale,
            1.30, 1.1,
            (0.88, 0.92, 1)
        )

        v4.add_area(
            bpy, coll, "NarrowStrip",
            (-0.4, -1.0, 0.38),
            (0, 0, 0),
            rng.uniform(60, 95) * opts.light_scale,
            1.15, 0.07,
            (1, 1, 0.99)
        )

        world = bpy.data.worlds.new("InspectionWorld")
        world.use_nodes = True

        bg = world.node_tree.nodes["Background"]
        bg.inputs["Color"].default_value = (
            0.31, 0.34, 0.36, 1
        )
        bg.inputs["Strength"].default_value = 0.18

        bpy.context.scene.world = world

        return {
            "main_power_w": power,
            "main_position": list(pos),
            "lighting_style": "grazing_reflection"
        }

    # -------------------------------------------------------
    # Painted-metal material
    # -------------------------------------------------------

    def setup(
        bpy, family, geometry_rng,
        view_rng, opts, scene_seed
    ):
        result = old_setup(
            bpy, family, geometry_rng,
            view_rng, opts, scene_seed
        )

        paint = bpy.data.materials.get(
            "SatinPaintedAircraftSkin"
        )

        if paint and paint.use_nodes:
            bsdf = paint.node_tree.nodes.get(
                "Principled BSDF"
            )

            if bsdf:
                bsdf.inputs["Roughness"].default_value = 0.30
                bsdf.inputs["Metallic"].default_value = 0.17

                for name, value in [
                    ("Coat Weight", 0.23),
                    ("Coat Roughness", 0.20)
                ]:
                    if name in bsdf.inputs:
                        bsdf.inputs[name].default_value = value

        return result

    v4.seam = seam
    v4.add_rivet = rivet
    v4.add_screw = screw
    v4.band_ribbon = band
    v4.make_lights = lights
    v4.scene_setup = setup

    return v4


# ===========================================================
# 2. Six irregular dent families
# ===========================================================

def sample_irregular_dents(
    kind, rng, zones, width, height
):
    if kind == "clustered_small":
        count = rng.randint(2, 4)
    else:
        count = 1

    dents = []

    for i in range(count):
        for trial in range(850):

            # -------------------------------------------------
            # Shape and dimensions
            # -------------------------------------------------

            if kind.startswith("round_"):
                a = rng.uniform(0.087, 0.130)
                b = a * rng.uniform(0.88, 1.12)

            elif kind.startswith("elliptical_"):
                a = rng.uniform(0.120, 0.168)
                b = rng.uniform(0.067, 0.095)

            elif kind == "crease_like":
                a = rng.uniform(0.128, 0.180)
                b = rng.uniform(0.032, 0.052)

            else:
                a = rng.uniform(0.040, 0.060)
                b = rng.uniform(0.036, 0.053)

            # -------------------------------------------------
            # Dent depth
            # -------------------------------------------------

            if "shallow" in kind:
                depth = rng.uniform(0.0050, 0.0090)

            elif "deep" in kind:
                depth = rng.uniform(0.013, 0.023)

            elif kind == "crease_like":
                depth = rng.uniform(0.010, 0.018)

            else:
                depth = rng.uniform(0.0050, 0.0090)

            angle = rng.uniform(0, math.tau)

            ca = math.cos(angle)
            sa = math.sin(angle)

            # Rotated ellipse footprint
            pad_x = (
                1.05 * math.hypot(a * ca, b * sa)
                + 0.008
            )
            pad_y = (
                1.05 * math.hypot(a * sa, b * ca)
                + 0.008
            )

            valid = [
                z for z in zones
                if z[1] - z[0] > 2 * pad_x
                and z[3] - z[2] > 2 * pad_y
            ]

            if not valid:
                continue

            zone = rng.choice(valid)

            # -------------------------------------------------
            # Random positioning
            # -------------------------------------------------

            if kind == "clustered_small" and dents:
                cx = rng.gauss(
                    dents[0]["center"][0], 0.075
                )
                cy = rng.gauss(
                    dents[0]["center"][1], 0.060
                )
            else:
                cx = rng.uniform(
                    zone[0] + pad_x,
                    zone[1] - pad_x
                )
                cy = rng.uniform(
                    zone[2] + pad_y,
                    zone[3] - pad_y
                )

            if not (
                zone[0] + pad_x <= cx <= zone[1] - pad_x
                and zone[2] + pad_y <= cy <= zone[3] - pad_y
                and abs(cx) + pad_x <= width / 2
                and abs(cy) + pad_y <= height / 2
            ):
                continue

            # Avoid excessive overlap
            if any(
                math.hypot(
                    cx - q["center"][0],
                    cy - q["center"][1]
                ) < 0.58 * (
                    max(a, b)
                    + max(q["axis_a"], q["axis_b"])
                )
                for q in dents
            ):
                continue

            # -------------------------------------------------
            # Type-specific irregularity
            # -------------------------------------------------

            if kind in (
                "round_shallow",
                "elliptical_shallow"
            ):
                irregularity = rng.uniform(0.075, 0.15)
                rim_strength = rng.uniform(0.12, 0.20)
                secondary_amp = rng.uniform(0, 0.055)

            elif kind in (
                "round_deep",
                "elliptical_deep"
            ):
                irregularity = rng.uniform(0.12, 0.23)
                rim_strength = rng.uniform(0.15, 0.27)
                secondary_amp = rng.uniform(0.025, 0.13)

            elif kind == "crease_like":
                irregularity = rng.uniform(0.10, 0.19)
                rim_strength = rng.uniform(0.09, 0.17)
                secondary_amp = rng.uniform(0, 0.07)

            else:
                irregularity = rng.uniform(0.10, 0.23)
                rim_strength = rng.uniform(0.12, 0.20)
                secondary_amp = rng.uniform(0, 0.08)

            # -------------------------------------------------
            # Save all random parameters
            # -------------------------------------------------

            dents.append(dict(
                kind=kind,
                center=[cx, cy],
                axis_a=a,
                axis_b=b,
                depth=depth,
                rotation=angle,
                instance_id=i,

                irregularity=irregularity,

                offset_u=rng.uniform(-0.15, 0.15),
                offset_v=rng.uniform(-0.15, 0.15),

                rim_strength=rim_strength,

                phase1=rng.uniform(0, math.tau),
                phase2=rng.uniform(0, math.tau),
                phase3=rng.uniform(0, math.tau),

                secondary_amp=secondary_amp,
                secondary_u=rng.uniform(-0.33, 0.33),
                secondary_v=rng.uniform(-0.30, 0.30),
                secondary_a=rng.uniform(0.17, 0.32),
                secondary_b=rng.uniform(0.15, 0.28),

                rim_break_angle=rng.uniform(0, math.tau),
                rim_break_strength=rng.uniform(0, 0.55),

                ripple_amp=rng.uniform(0, 0.025),

                fold_curve=rng.uniform(-0.17, 0.17),
                fold_taper=rng.uniform(-0.22, 0.22)
            ))

            break

        else:
            raise RuntimeError(
                "Cannot safely position " + kind
                + " on this template."
            )

    return dents


# ===========================================================
# 3. Irregular dent geometry
# ===========================================================

def dent_delta_irregular(x, y, d):

    dx = x - d["center"][0]
    dy = y - d["center"][1]

    ca = math.cos(d["rotation"])
    sa = math.sin(d["rotation"])

    # -------------------------------------------------------
    # Local elliptical coordinates
    # -------------------------------------------------------

    u = (
        ca * dx + sa * dy
    ) / d["axis_a"]

    v = (
        -sa * dx + ca * dy
    ) / d["axis_b"]

    r2 = u * u + v * v

    # All deformations stay inside nominal annotation ellipse
    if r2 >= 1.0:
        return 0.0

    q = 1.0 - r2
    r0 = math.sqrt(r2)
    theta = math.atan2(v, u)

    p1 = d["phase1"]
    p2 = d["phase2"]
    p3 = d["phase3"]

    # -------------------------------------------------------
    # 1. Irregular boundary
    # -------------------------------------------------------

    harm = (
        0.55 * math.sin(2 * theta + p1)
        + 0.31 * math.sin(3 * theta + p2)
        + 0.14 * math.cos(5 * theta + p3)
    )

    edge_scale = 0.85 * (
        1 + d["irregularity"] * harm
    )

    edge_scale = max(
        0.67,
        min(0.99, edge_scale)
    )

    rw = r0 / edge_scale

    # -------------------------------------------------------
    # 2. Off-center deformation
    # -------------------------------------------------------

    uu = u - d["offset_u"] * q
    vv = v - d["offset_v"] * q

    local_r2 = (
        uu * uu + vv * vv
    ) / (edge_scale * edge_scale)

    inner = max(0.0, 1.0 - local_r2)

    depth = d["depth"]

    # -------------------------------------------------------
    # 3. Main deformation
    # -------------------------------------------------------

    if d["kind"] == "crease_like":

        # Slightly curved and uneven crease
        vv_curve = (
            v
            - d["fold_curve"] * math.sin(math.pi * u)
            - 0.13 * d["irregularity"]
            * math.sin(6 * u + p3)
        )

        # Width changes along the crease
        varying_width = 0.18 * (
            1
            + 1.15 * d["irregularity"]
            * math.sin(5 * u + p1)
        )

        along = max(
            0.0, 1 - u * u
        ) ** 1.4

        taper = (
            1.0 + d["fold_taper"] * u
        )

        core = (
            -depth
            * along
            * math.exp(
                -(vv_curve / varying_width) ** 2
            )
            * taper
        )

        # Ridge on one side
        ridge = (
            depth
            * d["rim_strength"]
            * along
            * math.exp(
                -((vv_curve - 0.31) / 0.16) ** 2
            )
            * (
                1 + 0.18 * math.sin(2 * u + p2)
            )
        )

        z = (core + ridge) * q ** 1.2

    else:

        # Asymmetric concave bowl
        bowl = (
            -depth
            * inner ** 1.08
            * q ** 0.35
        )

        # Angularly varying rim
        angular_rim = (
            1
            + 0.38 * math.sin(theta + p2)
            + 0.17 * math.cos(3 * theta + p3)
        )

        # Weaker rim on a randomly chosen side
        rim_break = (
            1
            - d["rim_break_strength"]
            * max(
                0.0,
                math.cos(
                    theta - d["rim_break_angle"]
                )
            )
        )

        rim = (
            depth
            * d["rim_strength"]
            * angular_rim
            * rim_break
            * math.exp(
                -((rw - 0.78) / 0.13) ** 2
            )
            * q ** 1.15
        )

        z = bowl + rim

    # -------------------------------------------------------
    # 4. Secondary local dent
    # -------------------------------------------------------

    if d["secondary_amp"] > 0:

        su = (
            u - d["secondary_u"]
        ) / d["secondary_a"]

        sv = (
            v - d["secondary_v"]
        ) / d["secondary_b"]

        sec_r2 = su * su + sv * sv

        if sec_r2 < 1.0:
            z -= (
                depth
                * d["secondary_amp"]
                * (1 - sec_r2) ** 1.5
                * q ** 1.4
            )

    # -------------------------------------------------------
    # 5. Weak asymmetric buckling
    # -------------------------------------------------------

    z += (
        depth
        * d["ripple_amp"]
        * math.sin(8.5 * r0 + p1)
        * math.sin(theta + p3)
        * q ** 1.6
    )

    return z


# ===========================================================
# 4. Close-up camera and projected annotations
# ===========================================================

def projected_closeup(
    bpy, v4, family,
    record, dents, size
):
    from mathutils import Vector

    cam = bpy.context.scene.camera
    rng = random.Random(
        record["seed"] + 913
    )

    # -------------------------------------------------------
    # Aim camera at the actual damage
    # -------------------------------------------------------

    cx = sum(
        d["center"][0] for d in dents
    ) / len(dents)

    cy = sum(
        d["center"][1] for d in dents
    ) / len(dents)

    nearby = sorted(
        (
            o for o in bpy.data.objects
            if o.name.startswith("SlottedFastener")
            or o.name.startswith("FlushRivet")
        ),
        key=lambda o: (
            (o.location.x - cx) ** 2
            + (o.location.y - cy) ** 2
        )
    )

    # Slightly include nearby structural features
    if nearby:
        cx = (
            0.88 * cx
            + 0.12 * nearby[0].location.x
        )
        cy = (
            0.88 * cy
            + 0.12 * nearby[0].location.y
        )

    focus = Vector((
        cx,
        cy,
        v4.normal_surface(
            cx, cy, family,
            record["geometry"]
        )
    ))

    # -------------------------------------------------------
    # Oblique inspection camera
    # -------------------------------------------------------

    tilt = math.radians(
        rng.uniform(16, 27)
    )

    phi = rng.uniform(
        -math.pi, math.pi
    )

    direction = Vector((
        math.sin(tilt) * math.cos(phi),
        math.sin(tilt) * math.sin(phi),
        math.cos(tilt)
    ))

    cam.data.type = "PERSP"
    cam.data.sensor_width = 36.0
    cam.data.lens = 62.0

    distance = 1.30
    result = None

    # -------------------------------------------------------
    # Automatically choose camera distance
    # -------------------------------------------------------

    for _ in range(12):

        cam.location = focus + direction * distance

        cam.rotation_euler = (
            focus - cam.location
        ).to_track_quat(
            "-Z", "Y"
        ).to_euler()

        bpy.context.view_layer.update()

        try:
            attempt = _original_project(
                bpy, v4, family,
                record, dents, size
            )

        except RuntimeError:
            distance = min(
                3.0,
                distance * 1.24
            )
            continue

        fraction = max(
            max(p["bbox_xywh"][2:])
            for p in attempt
        )

        result = attempt

        if len(dents) == 1:
            lo, hi = 0.22, 0.34
        else:
            lo, hi = 0.14, 0.26

        if lo <= fraction <= hi:
            break

        desired = (lo + hi) / 2

        new_distance = max(
            0.70,
            min(
                3.0,
                distance * fraction / desired
            )
        )

        if abs(new_distance - distance) < 0.015:
            break

        distance = new_distance

    if result is None:
        raise RuntimeError(
            "Cannot frame dents in the image"
        )

    # Recalculate using the final camera pose
    bpy.context.view_layer.update()

    result = _original_project(
        bpy, v4, family,
        record, dents, size
    )

    final_fraction = max(
        max(p["bbox_xywh"][2:])
        for p in result
    )

    minimum = (
        0.18 if len(dents) == 1 else 0.12
    )

    if final_fraction < minimum:
        raise RuntimeError(
            "Dent too small in final image"
        )

    # -------------------------------------------------------
    # Update camera metadata
    # -------------------------------------------------------

    record["camera"].update({
        "location": list(cam.location),
        "lens_mm": cam.data.lens,
        "matrix_world": [
            list(row)
            for row in cam.matrix_world
        ],
        "framing": "irregular_dent_closeup",
        "focus_target": list(focus),
        "camera_distance_m": distance,
        "max_bbox_fraction": final_fraction
    })

    return result


# ===========================================================
# 5. Connect to original V4 export pipeline
# ===========================================================

base.load_v4 = load_styled_v4

base.sample_specs = sample_irregular_dents

base.dent_delta = dent_delta_irregular

base.projected_polygons = projected_closeup


if __name__ == "__main__":
    base.main()
