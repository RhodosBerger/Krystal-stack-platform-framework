"""Headless Blender 5.2 LTS generator for high-craft PBR .glb game assets.

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" --background --python scripts/build_blender_glb_assets.py
"""
from __future__ import annotations

import math
from pathlib import Path
import bpy
import bmesh

OUT_DIR = Path(__file__).resolve().parents[1] / "krystal_web_hub" / "godot_assets" / "generated_glb"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.5, metallic: float = 0.0, emission: tuple[float, float, float] | None = None, emission_strength: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if emission is not None and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def add_box(bm, loc: tuple[float, float, float], size: tuple[float, float, float], mat_idx: int = 0, rot_z: float = 0.0, rot_x: float = 0.0):
    res = bmesh.ops.create_cube(bm, size=1.0)
    verts = res["verts"]
    bmesh.ops.scale(bm, vec=size, verts=verts)
    if rot_x:
        from mathutils import Matrix
        bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=Matrix.Rotation(rot_x, 3, "X"))
    if rot_z:
        from mathutils import Matrix
        bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=Matrix.Rotation(rot_z, 3, "Z"))
    bmesh.ops.translate(bm, vec=loc, verts=verts)
    for v in verts:
        for f in v.link_faces:
            f.material_index = mat_idx
    return verts


def add_cone(bm, loc: tuple[float, float, float], r1: float, r2: float, depth: float, segs: int = 8, mat_idx: int = 0, rot_z: float = 0.0):
    res = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    verts = res["verts"]
    if rot_z:
        from mathutils import Matrix
        bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=Matrix.Rotation(rot_z, 3, "Z"))
    bmesh.ops.translate(bm, vec=loc, verts=verts)
    for v in verts:
        for f in v.link_faces:
            f.material_index = mat_idx
    return verts


def finish_and_export(name: str, mats: list, bm, bevel_width: float = 0.015, apply_array: int = 0, array_offset=(0.0, 0.0, 0.0)) -> Path:
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m in mats:
        obj.data.materials.append(m)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    if bevel_width > 0.0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = 1
        bpy.ops.object.modifier_apply(modifier="Bevel")

    if apply_array > 1:
        arr = obj.modifiers.new(name="Array", type="ARRAY")
        arr.use_relative_offset = False
        arr.use_constant_offset = True
        arr.constant_offset_displace = array_offset
        arr.count = apply_array
        bpy.ops.object.modifier_apply(modifier="Array")

    out_path = OUT_DIR / f"{name}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_normals=True,
        export_yup=True,
    )
    print(f"Exported {out_path.name}: {out_path.stat().st_size} bytes")
    return out_path


def build_bastion_castle():
    reset_scene()
    stone = make_mat("CastleStone", (0.19, 0.21, 0.26, 1.0), roughness=0.72, metallic=0.12)
    dark_trim = make_mat("DarkIron", (0.07, 0.08, 0.11, 1.0), roughness=0.45, metallic=0.65)
    gold = make_mat("BastionGold", (0.88, 0.64, 0.20, 1.0), roughness=0.28, metallic=0.85)
    glow = make_mat("GateLantern", (0.15, 0.85, 1.0, 1.0), roughness=0.2, emission=(0.18, 0.90, 1.0), emission_strength=2.2)

    bm = bmesh.new()
    # Hex-aligned stone base plinth
    add_cone(bm, (0, 0, 0.14), 1.42, 1.32, 0.28, segs=6, mat_idx=0)
    # Curtain wall ring (4 segments + corner watchtowers)
    add_box(bm, (0, 0.88, 0.56), (1.70, 0.22, 0.64), mat_idx=0)
    add_box(bm, (0, -0.88, 0.56), (1.70, 0.22, 0.64), mat_idx=0)
    add_box(bm, (-0.88, 0, 0.56), (0.22, 1.70, 0.64), mat_idx=0)
    add_box(bm, (0.88, 0, 0.56), (0.22, 1.70, 0.64), mat_idx=0)
    # 12 Crenellation Merlons
    for side_x in (-0.6, -0.2, 0.2, 0.6):
        add_box(bm, (side_x, 0.88, 0.96), (0.18, 0.24, 0.18), mat_idx=0)
        add_box(bm, (side_x, -0.88, 0.96), (0.18, 0.24, 0.18), mat_idx=0)
    # 4 Octagonal Corner Watchtowers with gold bands & pointed roofs
    for tx, ty in ((-0.88, -0.88), (0.88, -0.88), (-0.88, 0.88), (0.88, 0.88)):
        add_cone(bm, (tx, ty, 0.72), 0.30, 0.27, 1.18, segs=8, mat_idx=0)
        add_cone(bm, (tx, ty, 1.33), 0.33, 0.33, 0.08, segs=8, mat_idx=2)
        add_cone(bm, (tx, ty, 1.56), 0.32, 0.02, 0.42, segs=8, mat_idx=1)
    # Central Sovereign Keep & arched entrance + glowing portal crystal
    add_box(bm, (0, 0, 0.92), (0.86, 0.86, 1.35), mat_idx=0)
    add_cone(bm, (0, 0, 1.66), 0.54, 0.54, 0.10, segs=4, mat_idx=2, rot_z=math.pi * 0.25)
    add_cone(bm, (0, 0, 2.02), 0.50, 0.02, 0.65, segs=4, mat_idx=1, rot_z=math.pi * 0.25)
    # Arched Gateway Frame on Front (+Y in Blender Z-up -> +Z or -Z in Y-up)
    add_box(bm, (0, -0.96, 0.48), (0.48, 0.26, 0.58), mat_idx=2)
    add_box(bm, (0, -1.00, 0.42), (0.30, 0.20, 0.44), mat_idx=1)
    add_box(bm, (-0.32, -1.03, 0.68), (0.08, 0.08, 0.14), mat_idx=3)
    add_box(bm, (0.32, -1.03, 0.68), (0.08, 0.08, 0.14), mat_idx=3)
    finish_and_export("krystal_bastion_castle", [stone, dark_trim, gold, glow], bm, bevel_width=0.015)


def build_shop_building(name: str, is_apothecary: bool = True):
    reset_scene()
    plinth = make_mat("ShopPlinth", (0.14, 0.16, 0.20, 1.0), roughness=0.78)
    plaster = make_mat("PlasterWall", (0.48, 0.44, 0.38, 1.0), roughness=0.82)
    timber = make_mat("DarkTimber", (0.20, 0.13, 0.09, 1.0), roughness=0.68)
    roof_col = (0.10, 0.32, 0.46, 1.0) if is_apothecary else (0.48, 0.20, 0.14, 1.0)
    roof = make_mat("ShopRoof", roof_col, roughness=0.58)
    sign_col = (0.14, 0.92, 1.0) if is_apothecary else (1.0, 0.65, 0.14)
    beacon = make_mat("ShopSignGlow", (*sign_col, 1.0), roughness=0.15, emission=sign_col, emission_strength=2.8)

    bm = bmesh.new()
    # Hex plinth + timber framed main house
    add_cone(bm, (0, 0, 0.09), 0.92, 0.86, 0.18, segs=6, mat_idx=0)
    add_box(bm, (0, 0.05, 0.48), (1.08, 0.88, 0.64), mat_idx=1)
    # Half-timber corner pillars & beams
    for tx in (-0.54, 0.54):
        for ty in (-0.39, 0.49):
            add_box(bm, (tx, ty, 0.48), (0.10, 0.10, 0.68), mat_idx=2)
    add_box(bm, (0, -0.39, 0.78), (1.16, 0.10, 0.08), mat_idx=2)
    # Pitched Gable Roof (left & right sloped panels + ridge beam)
    add_box(bm, (-0.34, 0.05, 1.02), (0.82, 1.06, 0.09), mat_idx=3, rot_x=0.0)
    from mathutils import Matrix
    for side in (-1, 1):
        res = bmesh.ops.create_cube(bm, size=1.0)
        verts = res["verts"]
        bmesh.ops.scale(bm, vec=(0.76, 1.08, 0.09), verts=verts)
        bmesh.ops.rotate(bm, verts=verts, cent=(0, 0, 0), matrix=Matrix.Rotation(side * 0.62, 3, "Y"))
        bmesh.ops.translate(bm, vec=(side * 0.31, 0.05, 1.00), verts=verts)
        for v in verts:
            for f in v.link_faces:
                f.material_index = 3
    add_box(bm, (0, 0.05, 1.22), (0.12, 1.12, 0.12), mat_idx=2)
    # Chimney + Front Shop Counter & Awning + Glowing Sign
    add_box(bm, (-0.36, 0.34, 1.18), (0.20, 0.20, 0.56), mat_idx=0)
    add_box(bm, (0, -0.52, 0.30), (0.76, 0.22, 0.26), mat_idx=2)
    add_box(bm, (0, -0.54, 0.62), (0.82, 0.34, 0.06), mat_idx=3)
    add_cone(bm, (0.48, -0.46, 0.72), 0.12, 0.04, 0.24, segs=8, mat_idx=4)
    finish_and_export(name, [plinth, plaster, timber, roof, beacon], bm, bevel_width=0.012)


def build_array_staircase():
    reset_scene()
    stone = make_mat("StairStone", (0.28, 0.31, 0.36, 1.0), roughness=0.72)
    gold = make_mat("StairTrim", (0.78, 0.58, 0.22, 1.0), roughness=0.35, metallic=0.65)
    bm = bmesh.new()
    # Single unit step + side rails tiled cleanly via Blender ARRAY modifier (6 steps)
    add_box(bm, (0, 0, 0), (0.86, 0.28, 0.14), mat_idx=0)
    add_box(bm, (-0.46, 0, 0.14), (0.10, 0.30, 0.30), mat_idx=1)
    add_box(bm, (0.46, 0, 0.14), (0.10, 0.30, 0.30), mat_idx=1)
    finish_and_export("krystal_array_staircase", [stone, gold], bm, bevel_width=0.014, apply_array=6, array_offset=(0.0, 0.26, 0.14))


def build_alpine_mountain():
    reset_scene()
    basalt = make_mat("BasaltRock", (0.14, 0.16, 0.21, 1.0), roughness=0.86)
    snow = make_mat("AlpineFrost", (0.82, 0.89, 0.98, 1.0), roughness=0.38)
    bm = bmesh.new()
    peaks = [
        ((0.0, 0.0, 1.25), 0.96, 0.10, 2.50, 7, 0.2),
        ((-0.52, 0.34, 0.85), 0.64, 0.08, 1.70, 6, 0.8),
        ((0.50, -0.30, 0.95), 0.68, 0.09, 1.90, 6, 1.4),
        ((-0.18, -0.48, 0.68), 0.52, 0.08, 1.36, 5, 2.1),
    ]
    for loc, r1, r2, d, s, rz in peaks:
        add_cone(bm, loc, r1, r2, d, segs=s, mat_idx=0, rot_z=rz)
        add_cone(bm, (loc[0], loc[1], loc[2] + d * 0.35), r1 * 0.38, 0.02, d * 0.38, segs=s, mat_idx=1, rot_z=rz)
    finish_and_export("krystal_alpine_mountain", [basalt, snow], bm, bevel_width=0.022)


def build_treasure_chest():
    reset_scene()
    oak = make_mat("ChestOak", (0.34, 0.18, 0.08, 1.0), roughness=0.72)
    gold = make_mat("ChestGold", (0.94, 0.72, 0.18, 1.0), roughness=0.28, metallic=0.82)
    gem = make_mat("ChestSapphire", (0.20, 0.84, 1.0, 1.0), roughness=0.16, metallic=0.1, emission=(0.15, 0.78, 1.0), emission_strength=1.9)
    bm = bmesh.new()
    # Chest base + arched lid + gold bands + lockplate & glowing sapphire crest
    add_box(bm, (0, 0, 0.24), (0.94, 0.62, 0.48), mat_idx=0)
    add_box(bm, (0, 0, 0.54), (0.98, 0.66, 0.20), mat_idx=0)
    add_box(bm, (0, 0, 0.65), (0.86, 0.48, 0.12), mat_idx=0)
    for sx in (-0.34, 0.34):
        add_box(bm, (sx, 0, 0.38), (0.09, 0.68, 0.56), mat_idx=1)
    add_box(bm, (0, -0.34, 0.44), (0.22, 0.08, 0.20), mat_idx=1)
    add_cone(bm, (0, -0.37, 0.56), 0.10, 0.02, 0.16, segs=6, mat_idx=2)
    finish_and_export("krystal_treasure_chest", [oak, gold, gem], bm, bevel_width=0.015)


def build_loot_relic():
    reset_scene()
    obsidian = make_mat("RelicObsidian", (0.11, 0.13, 0.18, 1.0), roughness=0.45, metallic=0.25)
    gold = make_mat("RelicGold", (0.96, 0.76, 0.22, 1.0), roughness=0.24, metallic=0.88)
    core = make_mat("RelicKrystal", (0.65, 0.92, 0.22, 1.0), roughness=0.18, emission=(0.64, 0.94, 0.20), emission_strength=2.2)
    bm = bmesh.new()
    add_cone(bm, (0, 0, 0.14), 0.48, 0.36, 0.28, segs=6, mat_idx=0)
    add_cone(bm, (0, 0, 0.38), 0.22, 0.32, 0.24, segs=6, mat_idx=1)
    add_cone(bm, (0, 0, 0.72), 0.24, 0.02, 0.42, segs=6, mat_idx=2, rot_z=0.4)
    add_cone(bm, (0, 0, 0.48), 0.02, 0.24, 0.22, segs=6, mat_idx=2, rot_z=0.4)
    finish_and_export("krystal_loot_relic", [obsidian, gold, core], bm, bevel_width=0.012)


def build_fairy_wisp():
    reset_scene()
    aura = make_mat("FairyAura", (0.48, 0.95, 0.85, 1.0), roughness=0.18, emission=(0.35, 0.92, 0.82), emission_strength=2.4)
    wing = make_mat("FairyWing", (0.86, 0.56, 0.98, 1.0), roughness=0.22, emission=(0.76, 0.45, 0.96), emission_strength=1.7)
    bm = bmesh.new()
    add_cone(bm, (0, 0, 0.55), 0.14, 0.02, 0.28, segs=6, mat_idx=0)
    add_cone(bm, (0, 0, 0.34), 0.02, 0.14, 0.22, segs=6, mat_idx=0)
    for s in (-1, 1):
        add_box(bm, (s * 0.24, 0.04, 0.54), (0.34, 0.03, 0.20), mat_idx=1, rot_z=s * 0.35, rot_x=0.2)
        add_box(bm, (s * 0.18, 0.04, 0.38), (0.22, 0.03, 0.14), mat_idx=1, rot_z=s * -0.28, rot_x=0.2)
    finish_and_export("krystal_fairy_wisp", [aura, wing], bm, bevel_width=0.008)


def build_windmill_farm():
    reset_scene()
    stone = make_mat("MillStone", (0.34, 0.32, 0.30, 1.0), roughness=0.80)
    roof = make_mat("MillRoof", (0.58, 0.24, 0.14, 1.0), roughness=0.62)
    sail = make_mat("MillSail", (0.90, 0.84, 0.68, 1.0), roughness=0.55)
    bm = bmesh.new()
    add_cone(bm, (0, 0, 0.55), 0.42, 0.28, 1.10, segs=8, mat_idx=0)
    add_cone(bm, (0, 0, 1.24), 0.34, 0.02, 0.36, segs=8, mat_idx=1)
    # 4 Windmill Sail Blades oriented along front (-Y) face
    for ang in (0.4, 0.4 + math.pi * 0.5, 0.4 + math.pi, 0.4 + math.pi * 1.5):
        bx = math.cos(ang) * 0.46
        bz = 0.88 + math.sin(ang) * 0.46
        add_box(bm, (bx, -0.42, bz), (0.76, 0.04, 0.18), mat_idx=2, rot_x=0.0, rot_z=0.0)
    finish_and_export("krystal_windmill_farm", [stone, roof, sail], bm, bevel_width=0.012)


def build_watchtower():
    reset_scene()
    granite = make_mat("TowerGranite", (0.24, 0.28, 0.35, 1.0), roughness=0.72)
    timber = make_mat("TowerTimber", (0.32, 0.19, 0.10, 1.0), roughness=0.78)
    beacon = make_mat("TowerBeacon", (1.0, 0.68, 0.20, 1.0), roughness=0.22, emission=(1.0, 0.58, 0.14), emission_strength=2.1)
    bm = bmesh.new()
    add_box(bm, (0, 0, 0.12), (0.96, 0.96, 0.24), mat_idx=0)
    add_cone(bm, (0, 0, 0.92), 0.42, 0.34, 1.38, segs=6, mat_idx=0)
    add_box(bm, (0, 0, 1.66), (0.92, 0.92, 0.14), mat_idx=1)
    add_cone(bm, (0, 0, 1.98), 0.56, 0.04, 0.52, segs=6, mat_idx=1)
    add_cone(bm, (0, -0.44, 1.52), 0.10, 0.02, 0.22, segs=6, mat_idx=2)
    finish_and_export("krystal_watchtower", [granite, timber, beacon], bm, bevel_width=0.015)


def build_pine_forest():
    reset_scene()
    bark = make_mat("PineBark", (0.22, 0.14, 0.09, 1.0), roughness=0.88)
    pine = make_mat("EmeraldPine", (0.10, 0.38, 0.16, 1.0), roughness=0.72)
    pine_top = make_mat("EmeraldTip", (0.16, 0.52, 0.22, 1.0), roughness=0.65)
    bm = bmesh.new()
    trees = [(-0.42, -0.32, 1.0), (0.40, -0.20, 0.86), (0.04, 0.42, 1.12)]
    for tx, ty, sc in trees:
        add_cone(bm, (tx, ty, 0.26 * sc), 0.10 * sc, 0.05 * sc, 0.52 * sc, segs=6, mat_idx=0)
        add_cone(bm, (tx, ty, 0.62 * sc), 0.42 * sc, 0.06 * sc, 0.58 * sc, segs=7, mat_idx=1, rot_z=0.2)
        add_cone(bm, (tx, ty, 0.96 * sc), 0.33 * sc, 0.05 * sc, 0.50 * sc, segs=7, mat_idx=1, rot_z=0.7)
        add_cone(bm, (tx, ty, 1.26 * sc), 0.22 * sc, 0.02 * sc, 0.40 * sc, segs=7, mat_idx=2, rot_z=1.1)
    finish_and_export("krystal_pine_forest", [bark, pine, pine_top], bm, bevel_width=0.01)


def build_spectral_eagle():
    reset_scene()
    body_mat = make_mat("EagleSpectral", (0.28, 0.86, 1.0, 1.0), roughness=0.22, metallic=0.25, emission=(0.18, 0.82, 1.0), emission_strength=1.5)
    beak_mat = make_mat("EagleGold", (0.98, 0.78, 0.22, 1.0), roughness=0.25, metallic=0.82, emission=(0.98, 0.72, 0.15), emission_strength=1.0)
    slate_mat = make_mat("EagleSlateMimicry", (0.14, 0.22, 0.34, 1.0), roughness=0.52, metallic=0.35)
    from mathutils import Matrix

    def _export_part(name, mats, bm_part, parent=None, loc=(0, 0, 0), bevel_w=0.01):
        mesh = bpy.data.meshes.new(name + "_mesh")
        bm_part.normal_update()
        bm_part.to_mesh(mesh)
        bm_part.free()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = loc
        for m in mats:
            obj.data.materials.append(m)
        bpy.context.collection.objects.link(obj)
        if parent is not None:
            obj.parent = parent
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        if bevel_w > 0:
            bev = obj.modifiers.new(name="Bevel", type="BEVEL")
            bev.width = bevel_w
            bev.segments = 1
            bpy.ops.object.modifier_apply(modifier="Bevel")
        return obj

    # Root fuselage & low-poly mimicry crest + fanned tail
    bm_body = bmesh.new()
    add_cone(bm_body, (0, 0, 0), 0.18, 0.05, 1.02, segs=6, mat_idx=0)
    for v in bm_body.verts:
        v.co = Matrix.Rotation(math.pi * 0.5, 3, "X") @ v.co
    add_cone(bm_body, (0, -0.60, 0.09), 0.11, 0.02, 0.30, segs=6, mat_idx=1)
    add_box(bm_body, (0, 0.62, 0.02), (0.56, 0.42, 0.04), mat_idx=2)
    root_obj = _export_part("EagleBody", [body_mat, beak_mat, slate_mat], bm_body)

    # Articulated Left & Right Two-Segment Low-Poly Mimicry Wings
    for side, wname in ((-1, "EagleWingL"), (1, "EagleWingR")):
        bm_w = bmesh.new()
        add_box(bm_w, (side * 0.48, 0.0, 0.02), (0.94, 0.42, 0.05), mat_idx=2, rot_z=side * -0.10)
        add_box(bm_w, (side * 1.10, 0.14, 0.08), (0.72, 0.26, 0.04), mat_idx=0, rot_z=side * -0.22)
        add_cone(bm_w, (side * 1.48, 0.22, 0.10), 0.10, 0.02, 0.26, segs=5, mat_idx=1, rot_z=side * 0.4)
        _export_part(wname, [body_mat, beak_mat, slate_mat], bm_w, parent=root_obj, loc=(side * 0.16, -0.05, 0.08))

    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.context.collection.objects:
        o.select_set(True)
    out_path = OUT_DIR / "krystal_spectral_eagle.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_normals=True,
        export_yup=True,
    )
    print(f"Exported {out_path.name}: {out_path.stat().st_size} bytes")


def build_hex_column():
    reset_scene()
    slate = make_mat("HexSlate", (0.09, 0.11, 0.15, 1.0), roughness=0.55, metallic=0.15)
    bm = bmesh.new()
    add_cone(bm, (0, 0, -0.18), 0.96, 1.0, 0.56, segs=6, mat_idx=0, rot_z=0.0)
    finish_and_export("krystal_hex_column", [slate], bm, bevel_width=0.035)


if __name__ == "__main__":
    build_bastion_castle()
    build_shop_building("krystal_shop_apothecary", is_apothecary=True)
    build_shop_building("krystal_shop_smithy", is_apothecary=False)
    build_array_staircase()
    build_alpine_mountain()
    build_pine_forest()
    build_spectral_eagle()
    build_hex_column()
    build_treasure_chest()
    build_loot_relic()
    build_fairy_wisp()
    build_windmill_farm()
    build_watchtower()
    print("ALL BLENDER 5.2 GLB ASSETS EXPORTED CLEANLY.")
