
"""
COMAC V4 Balanced Image Generator

Keeps the approved irregular dent generator.
Changes only NORMAL image framing.

Requires:
    inject_dents_v4_irregular.py
    inject_dents_v4.py
    generate_aircraft_templates_v4.py
"""

import importlib.util
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "inject_dents_v4_irregular.py"

if not SOURCE.is_file():
    raise FileNotFoundError(f"Missing {SOURCE}")

spec = importlib.util.spec_from_file_location(
    "comac_irregular", str(SOURCE)
)

if spec is None or spec.loader is None:
    raise RuntimeError("Unable to load irregular generator")

irregular = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = irregular
spec.loader.exec_module(irregular)

base = irregular.base
original_render_one = base.render_one


def render_one_balanced(
    a, v4, bpy, family, category, idx
):

    # Keep the approved dent generation unchanged.
    if category != "normal":
        return original_render_one(
            a, v4, bpy, family, category, idx
        )

    original_setup = v4.scene_setup

    def normal_closeup_setup(
        bpy, family, geometry_rng,
        view_rng, opts, scene_seed
    ):
        from mathutils import Vector

        metadata = original_setup(
            bpy, family, geometry_rng,
            view_rng, opts, scene_seed
        )

        rng = random.Random(scene_seed + 93017)

        zones = [
            z for z in metadata["reserved_free_zones_xy"]
            if z[1] > z[0] and z[3] > z[2]
        ]

        if not zones:
            raise RuntimeError(
                f"No normal-surface zone: {family}"
            )

        zone = rng.choice(zones)

        def sample_axis(low, high, margin=0.06):
            if high - low < 2 * margin:
                return (low + high) * 0.5

            return rng.uniform(
                low + margin, high - margin
            )

        cx = sample_axis(zone[0], zone[1])
        cy = sample_axis(zone[2], zone[3])

        # Sometimes include a nearby rivet or screw.
        # This prevents empty metal from being the
        # only type of negative image.
        if rng.random() < 0.5:
            parts = [
                obj for obj in bpy.data.objects
                if obj.name.startswith((
                    "FlushRivet",
                    "SlottedFastener"
                ))
            ]

            if parts:
                part = min(
                    parts,
                    key=lambda o:
                        (o.location.x - cx) ** 2
                        + (o.location.y - cy) ** 2
                )

                cx = (
                    0.80 * cx
                    + 0.20 * part.location.x
                )

                cy = (
                    0.80 * cy
                    + 0.20 * part.location.y
                )

        # Avoid targeting outside the aircraft skin.
        cx = max(
            -v4.WIDTH / 2 + 0.05,
            min(v4.WIDTH / 2 - 0.05, cx)
        )

        cy = max(
            -v4.HEIGHT / 2 + 0.05,
            min(v4.HEIGHT / 2 - 0.05, cy)
        )

        focus = Vector((
            cx,
            cy,
            v4.normal_surface(
                cx, cy, family,
                metadata["geometry"]
            )
        ))

        tilt = math.radians(
            rng.uniform(16, 27)
        )

        azimuth = rng.uniform(
            -math.pi, math.pi
        )

        direction = Vector((
            math.sin(tilt) * math.cos(azimuth),
            math.sin(tilt) * math.sin(azimuth),
            math.cos(tilt)
        ))

        distance = rng.uniform(0.95, 1.65)

        cam = bpy.context.scene.camera
        cam.location = focus + direction * distance

        cam.rotation_euler = (
            focus - cam.location
        ).to_track_quat("-Z", "Y").to_euler()

        cam.data.type = "PERSP"
        cam.data.sensor_width = 36.0
        cam.data.lens = rng.uniform(56, 66)

        bpy.context.view_layer.update()

        metadata["camera"].update({
            "location": list(cam.location),
            "lens_mm": cam.data.lens,
            "matrix_world": [
                list(row)
                for row in cam.matrix_world
            ],
            "framing": "normal_closeup",
            "focus_target": list(focus),
            "camera_distance_m": distance
        })

        return metadata

    # Patch only the normal sample being rendered.
    v4.scene_setup = normal_closeup_setup

    try:
        return original_render_one(
            a, v4, bpy, family, category, idx
        )
    finally:
        v4.scene_setup = original_setup


base.render_one = render_one_balanced

if __name__ == "__main__":
    base.main()
