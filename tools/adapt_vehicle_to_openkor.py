#!/usr/bin/env python3
"""Blender CLI donor adapter for OpenKOR modular vehicle packages (`vehicles/<id>/`).

Imports donor 3D vehicles from ETS2 (SCS Blender Tools / `.glb`/`.fbx`/`.blend`),
BeamNG.drive (`.dae`/`.glb`), or Sketchfab (`.glb`/`.fbx`), aligns them into OpenKOR's
metric Z-up coordinate system (`+X` right, `+Y` forward, `+Z` up), maps common donor
wheel/cab/glass/light/mirror/camera nodes, converts embedded non-PNG textures to PNG
(required by `openkor-formats::png`), grounds excessive glossy roughness to preserve the
2001 atmosphere, validates 4/6-wheel symmetry and glTF resource caps, exports
`exterior.glb` (+ optional `cabin.glb`), and writes a validated `vehicle.ini` (`schema_version = 1`).

Usage (inspect CLI outside Blender):
    uv run --offline python tools/adapt_vehicle_to_openkor.py --help

Usage (run conversion via Blender CLI):
    blender --background --python tools/adapt_vehicle_to_openkor.py -- \\
        --preset ets2 \\
        --input /path/to/scania_r500.fbx \\
        --output-dir /path/to/mod/vehicles/scania_r500 \\
        --id scania_r500 \\
        --inherit Daf \\
        --category tractor \\
        --display-name "Scania R500"
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

MAX_ID_BYTES = 29
MAX_GLTF_VERTS = 250_000
MAX_GLTF_BYTES = 64 * 1024 * 1024

# Common donor name aliases -> OpenKOR semantic node names.
DONOR_NODE_ALIASES: dict[str, tuple[str, ...]] = {
    "Wheel0": (
        "wheel_f_0",
        "wheel_fl",
        "wheel0",
        "wheel_0",
        "fl_wheel",
        "front_left_wheel",
        "tire_fl",
    ),
    "Wheel1": (
        "wheel_f_1",
        "wheel_fr",
        "wheel1",
        "wheel_1",
        "fr_wheel",
        "front_right_wheel",
        "tire_fr",
    ),
    "Wheel2": (
        "wheel_r_0",
        "wheel_rl",
        "wheel_rl1",
        "wheel2",
        "wheel_2",
        "rl_wheel",
        "rear_left_wheel",
        "tire_rl",
    ),
    "Wheel3": (
        "wheel_r_1",
        "wheel_rr",
        "wheel_rr1",
        "wheel3",
        "wheel_3",
        "rr_wheel",
        "rear_right_wheel",
        "tire_rr",
    ),
    "Wheel4": (
        "wheel_r_2",
        "wheel_rl2",
        "wheel4",
        "wheel_4",
        "rl2_wheel",
        "rear_left_wheel_2",
    ),
    "Wheel5": (
        "wheel_r_3",
        "wheel_rr2",
        "wheel5",
        "wheel_5",
        "rr2_wheel",
        "rear_right_wheel_2",
    ),
    "Cab": ("cab", "cabin", "cab_base", "cab_body", "cabbody", "booth"),
    "Glass_Ext": (
        "glass_ext",
        "windshield",
        "glass",
        "windows",
        "window_glass",
        "glass_windows",
    ),
    "ExteriorInterior": (
        "exteriorinterior",
        "interior_lod",
        "interior",
        "cab_interior",
        "salon",
    ),
    "Hitch": ("hook", "fifth_wheel", "fifthwheel", "hitch", "trailer_hook", "saddle"),
    "Cam_Driver": ("cam_driver", "driver_cam", "camera_driver", "eye_driver"),
    "MirrorL": ("mirror_l", "mirrorl", "left_mirror", "mirror_left"),
    "MirrorR": ("mirror_r", "mirrorr", "right_mirror", "mirror_right"),
    "Lamp_HeadL": ("lamp_headl", "flare_vehicle_headl", "headlight_l", "fara_fl"),
    "Lamp_HeadR": ("lamp_headr", "flare_vehicle_headr", "headlight_r", "fara_fr"),
    "Lamp_TailL": ("lamp_taill", "flare_vehicle_taill", "taillight_l", "fara_bl"),
    "Lamp_TailR": ("lamp_tailr", "flare_vehicle_tailr", "taillight_r", "fara_br"),
    "Lamp_BrakeL": ("lamp_brakel", "flare_vehicle_brakel", "brakelight_l", "fara_bls"),
    "Lamp_BrakeR": ("lamp_braker", "flare_vehicle_braker", "brakelight_r", "fara_brs"),
    "Lamp_ReverseL": (
        "lamp_reversel",
        "flare_vehicle_reversel",
        "reverselight_l",
        "fara_revl",
    ),
    "Lamp_ReverseR": (
        "lamp_reverser",
        "flare_vehicle_reverser",
        "reverselight_r",
        "fara_revr",
    ),
}

PRESET_YAW_DEG: dict[str, float] = {
    # ETS2 exports typically face -Y in Blender Z-up -> rotate 180 deg to +Y forward.
    "ets2": 180.0,
    # BeamNG .dae vehicles face -Y forward -> rotate 180 deg to +Y forward.
    "beamng": 180.0,
    # Sketchfab glTF/FBX models vary; default 0 deg (override with --yaw-deg if needed).
    "sketchfab": 0.0,
}


def validate_vehicle_id(raw: str) -> str:
    val = raw.strip()
    if not val or len(val.encode("ascii", errors="ignore")) != len(val):
        raise ValueError(f"vehicle id '{raw}' must be non-empty ASCII")
    if len(val) > MAX_ID_BYTES:
        raise ValueError(f"vehicle id '{val}' exceeds {MAX_ID_BYTES} ASCII bytes")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", val):
        raise ValueError(f"vehicle id '{val}' must match [A-Za-z0-9_-]+")
    return val


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert ETS2 / BeamNG / Sketchfab 3D vehicles into OpenKOR vehicles/<id>/ packages."
    )
    p.add_argument(
        "--preset",
        choices=("ets2", "beamng", "sketchfab"),
        default="sketchfab",
        help="Donor orientation and naming preset (default: sketchfab).",
    )
    p.add_argument(
        "--input",
        required=True,
        help="Path to donor exterior mesh (.glb, .gltf, .fbx, .dae, or .blend).",
    )
    p.add_argument(
        "--output-dir",
        required=True,
        help="Destination folder (typically <mod_dir>/vehicles/<id>).",
    )
    p.add_argument(
        "--id",
        required=True,
        help="ASCII [a-zA-Z0-9_-] vehicle package ID (<= 29 bytes; matches folder name).",
    )
    p.add_argument(
        "--inherit",
        required=True,
        help="Retail Hard Truck 2 template name (e.g. Zil, Daf, Kamaz, BmwM5).",
    )
    p.add_argument(
        "--category",
        choices=("car", "lorry", "tractor"),
        required=True,
        help="Drivable vehicle class (car, lorry, or tractor).",
    )
    p.add_argument("--display-name", default="", help="Human-readable name for F11 / CB Radio.")
    p.add_argument("--scale", type=float, default=1.0, help="Uniform metric scale multiplier.")
    p.add_argument(
        "--yaw-deg",
        type=float,
        default=None,
        help="Optional Z-up yaw rotation override in degrees (default follows --preset).",
    )
    p.add_argument("--mass-kg", type=float, default=None, help="Optional [PHYSICS] mass_kg.")
    p.add_argument("--power-hp", type=float, default=None, help="Optional [PHYSICS] power_hp.")
    p.add_argument(
        "--top-speed-kmh", type=float, default=None, help="Optional [PHYSICS] top_speed_kmh."
    )
    p.add_argument("--gear-count", type=int, default=None, help="Optional [PHYSICS] gear_count.")
    p.add_argument("--price", type=float, default=None, help="Optional [ECONOMY] price (USD).")
    p.add_argument("--payload-kg", type=float, default=None, help="Optional [ECONOMY] payload_kg.")
    p.add_argument(
        "--buyable",
        choices=("true", "false"),
        default="true",
        help="Whether vehicle appears in CB Radio custom truck orders (default: true).",
    )
    p.add_argument(
        "--ai-traffic",
        choices=("true", "false"),
        default="false",
        help="Whether AI traffic/competitors may spawn this vehicle (default: false).",
    )
    p.add_argument(
        "--paint-material",
        default="CabPaint",
        help="Material substring tinted by [PAINT] presets (default: CabPaint).",
    )
    p.add_argument(
        "--cabin-input",
        default=None,
        help="Optional donor interior mesh to export as paired cabin.glb + cabin.ini (space=vehicle).",
    )
    p.add_argument(
        "--dry-run-ini",
        action="store_true",
        help="Write only vehicle.ini without invoking Blender mesh conversion (useful for testing).",
    )
    return p


def format_vehicle_ini(args: argparse.Namespace, has_cabin: bool) -> str:
    display = args.display_name.strip() or args.id
    lines = [
        "[VEHICLE]",
        "schema_version = 1",
        f"inherit = {args.inherit}",
        f"category = {args.category}",
        f"display_name = {display}",
        "model = exterior.glb",
        "preview = preview.png",
        "scale = 1.0",
        "offset = 0.0, 0.0, 0.0",
        "",
        "[PHYSICS]",
    ]
    if args.mass_kg is not None:
        lines.append(f"mass_kg = {args.mass_kg:g}")
    if args.power_hp is not None:
        lines.append(f"power_hp = {args.power_hp:g}")
    if args.top_speed_kmh is not None:
        lines.append(f"top_speed_kmh = {args.top_speed_kmh:g}")
    if args.gear_count is not None:
        lines.append(f"gear_count = {args.gear_count}")
    lines += [
        "",
        "[ECONOMY]",
    ]
    if args.price is not None:
        lines.append(f"price = {args.price:g}")
    if args.payload_kg is not None:
        lines.append(f"payload_kg = {args.payload_kg:g}")
    lines += [
        f"buyable = {args.buyable}",
        f"ai_traffic = {args.ai_traffic}",
        "",
        "[PAINT]",
        f"material = {args.paint_material}",
        "preset.0 = 0.88, 0.88, 0.88",
        "preset.1 = 0.78, 0.16, 0.14",
        "preset.2 = 0.16, 0.34, 0.62",
        "preset.3 = 0.18, 0.44, 0.24",
        "",
        "[LIGHTS]",
        "headlight_color = 1.0, 0.96, 0.88",
        "headlight_range = 95.0",
    ]
    if has_cabin:
        lines += [
            "",
            "[CABIN]",
            "model = cabin.glb",
            "ini = cabin.ini",
        ]
    return "\n".join(lines) + "\n"


def format_cabin_ini(paint_material: str) -> str:
    return (
        "[CABIN]\n"
        "schema_version = 1\n"
        "model = cabin.glb\n"
        "space = vehicle\n"
        "scale = 1.0\n"
        "offset = 0.0, 0.0, 0.0\n"
        "\n"
        "[PAINT]\n"
        "mode = tint\n"
        f"material = {paint_material}\n"
    )


def _blender_import(path: Path) -> None:
    import bpy  # type: ignore

    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=str(path))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise RuntimeError(f"Unsupported donor format '{ext}' (expected .glb/.gltf/.fbx/.dae/.blend)")


def _blender_convert_images_to_png() -> int:
    import bpy  # type: ignore

    converted = 0
    for img in list(bpy.data.images):
        if img.source not in ("FILE", "GENERATED") or img.size[0] == 0:
            continue
        if img.file_format != "PNG":
            img.file_format = "PNG"
            converted += 1
        try:
            img.pack()
        except RuntimeError:
            pass
    return converted


def _blender_ground_pbr_materials(paint_material: str) -> None:
    import bpy  # type: ignore

    paint_low = paint_material.lower()
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        is_paint = bool(paint_low) and paint_low in mat.name.lower()
        is_glass = "glass" in mat.name.lower()
        min_rough = 0.08 if is_glass else (0.42 if is_paint else 0.72)
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                rough = node.inputs.get("Roughness")
                if rough is not None and not rough.is_linked:
                    rough.default_value = max(float(rough.default_value), min_rough)
                for cc_name in ("Coat Weight", "Clearcoat"):
                    cc = node.inputs.get(cc_name)
                    if cc is not None and not cc.is_linked and not is_glass:
                        cc.default_value = 0.0


def _blender_rename_donor_nodes() -> dict[str, str]:
    import bpy  # type: ignore

    alias_lookup: dict[str, str] = {}
    for canonical, aliases in DONOR_NODE_ALIASES.items():
        for a in aliases:
            alias_lookup[a] = canonical

    mapped: dict[str, str] = {}
    for obj in bpy.data.objects:
        base = obj.name.split(".")[0].strip().lower()
        if base in alias_lookup and alias_lookup[base] not in bpy.data.objects:
            old_name = obj.name
            obj.name = alias_lookup[base]
            mapped[old_name] = obj.name
    return mapped


def _blender_validate_wheels_and_budget() -> list[str]:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    warnings: list[str] = []
    total_verts = 0
    wheel_hubs: dict[int, tuple[float, float, float]] = {}

    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.data:
            total_verts += len(obj.data.vertices)
            sx, sy, sz = obj.scale
            if sx * sy * sz < 0.0:
                warnings.append(f"Negative scale on '{obj.name}' ({sx:.3f}, {sy:.3f}, {sz:.3f})")
        m = re.fullmatch(r"Wheel([0-5])", obj.name)
        if m:
            slot = int(m.group(1))
            if obj.type == "MESH" and obj.bound_box:
                pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))
                cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))
                cz = 0.5 * (min(p.z for p in pts) + max(p.z for p in pts))
                wheel_hubs[slot] = (cx, cy, cz)
            else:
                loc = obj.matrix_world.translation
                wheel_hubs[slot] = (loc.x, loc.y, loc.z)

    if total_verts > MAX_GLTF_VERTS:
        warnings.append(
            f"Vertex count {total_verts} exceeds OpenKOR glTF cap ({MAX_GLTF_VERTS}); decimate mesh!"
        )
    if wheel_hubs and len(wheel_hubs) not in (4, 6):
        warnings.append(
            f"Found {len(wheel_hubs)} Wheel nodes (expected 4 or 6 for Stage 1 OpenKOR physics)."
        )
    if len(wheel_hubs) == 6 and all(k in wheel_hubs for k in range(6)):
        h = [wheel_hubs[i] for i in range(6)]
        if (
            h[0][1] < 0.0
            or h[1][1] < 0.0
            or any(h[i][1] > 0.0 for i in (2, 3, 4, 5))
            or any(h[i][0] > 0.0 for i in (0, 2, 4))
            or any(h[i][0] < 0.0 for i in (1, 3, 5))
        ):
            warnings.append(
                "6-wheel symmetry warning: expected Wheel0/1 at +Y, Wheel2..5 at -Y, even X<=0, odd X>=0."
            )
    return warnings


def run_blender_pipeline(args: argparse.Namespace) -> None:
    import bpy  # type: ignore

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def convert_one(src_path: Path, dst_glb: Path) -> list[str]:
        from mathutils import Matrix  # type: ignore

        bpy.ops.wm.read_factory_settings(use_empty=True)
        _blender_import(src_path)

        yaw_deg = args.yaw_deg if args.yaw_deg is not None else PRESET_YAW_DEG[args.preset]
        yaw_rad = math.radians(yaw_deg)
        # Left-multiply `matrix_world` by `R_z(yaw) @ S(scale)` so quaternion-rotated glTF roots
        # AND off-origin multi-root hierarchies transform cleanly around the world origin.
        world_xform = Matrix.Rotation(yaw_rad, 4, "Z") @ Matrix.Scale(args.scale, 4)
        for obj in bpy.context.scene.objects:
            if obj.parent is None:
                obj.matrix_world = world_xform @ obj.matrix_world

        bpy.context.view_layer.update()
        mapped = _blender_rename_donor_nodes()
        png_count = _blender_convert_images_to_png()
        _blender_ground_pbr_materials(args.paint_material)
        for mat in bpy.data.materials:
            if not mat or not mat.node_tree:
                continue
            for node in list(mat.node_tree.nodes):
                if node.type == "MAPPING":
                    mat.node_tree.nodes.remove(node)
        warnings = _blender_validate_wheels_and_budget()

        bpy.ops.export_scene.gltf(
            filepath=str(dst_glb),
            export_format="GLB",
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_materials="EXPORT",
            export_image_format="AUTO",
        )
        size = dst_glb.stat().st_size if dst_glb.exists() else 0
        if size > MAX_GLTF_BYTES:
            warnings.append(
                f"Exported '{dst_glb.name}' is {size / (1024 * 1024):.1f} MiB (cap: 64 MiB)."
            )
        print(
            f"[adapt_vehicle] exported {dst_glb} ({size / 1024:.1f} KiB, "
            f"mapped={len(mapped)}, png_converted={png_count})"
        )
        return warnings

    ext_warnings = convert_one(Path(args.input), out_dir / "exterior.glb")
    has_cabin = False
    if args.cabin_input:
        has_cabin = True
        ext_warnings.extend(convert_one(Path(args.cabin_input), out_dir / "cabin.glb"))
        (out_dir / "cabin.ini").write_text(
            format_cabin_ini(args.paint_material), encoding="utf-8"
        )

    (out_dir / "vehicle.ini").write_text(
        format_vehicle_ini(args, has_cabin=has_cabin), encoding="utf-8"
    )
    for w in ext_warnings:
        print(f"[adapt_vehicle] WARNING: {w}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # When invoked via `blender --background --python script.py -- <args>`, strip Blender args.
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    args.id = validate_vehicle_id(args.id)

    if args.dry_run_ini:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        has_cabin = bool(args.cabin_input)
        (out_dir / "vehicle.ini").write_text(
            format_vehicle_ini(args, has_cabin=has_cabin), encoding="utf-8"
        )
        if has_cabin:
            (out_dir / "cabin.ini").write_text(
                format_cabin_ini(args.paint_material), encoding="utf-8"
            )
        return 0

    try:
        import bpy  # type: ignore  # noqa: F401
    except ImportError:
        print(
            "ERROR: Blender's `bpy` module is required for 3D conversion.\n"
            "Run via: blender --background --python tools/adapt_vehicle_to_openkor.py -- <args>\n"
            "(or pass --dry-run-ini to generate vehicle.ini without Blender).",
            file=sys.stderr,
        )
        return 2

    run_blender_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
