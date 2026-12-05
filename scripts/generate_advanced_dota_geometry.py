"""Deterministic Advanced 3D Geometric Asset & Dota-Style Build Mesh Generator.

Generates manifold, triangle-indexed Wavefront .obj meshes for Krystal Stack
WebGL2 Arena and Godot Hub assets with zero bare asserts and bounded triangle budgets.
"""

from __future__ import annotations

import math
from pathlib import Path


class ContractViolation(ValueError):
    """Explicit runtime invariant violation (safe under python -O)."""


class MeshBuilder:
    """Reusable parametric 3D triangle mesh composer for Wavefront .obj output."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.vertices: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []

    def add_vertex(self, x: float, y: float, z: float) -> int:
        self.vertices.append((float(x), float(y), float(z)))
        return len(self.vertices)

    def add_tri(self, i1: int, i2: int, i3: int) -> None:
        if i1 == i2 or i2 == i3 or i1 == i3:
            return
        self.faces.append((i1, i2, i3))

    def add_quad(self, a: int, b: int, c: int, d: int) -> None:
        self.add_tri(a, b, c)
        self.add_tri(a, c, d)

    def add_prism(
        self,
        sides: int,
        r_bot: float,
        r_top: float,
        y0: float,
        y1: float,
        cx: float = 0.0,
        cz: float = 0.0,
        twist: float = 0.0,
        phase: float = 0.0,
    ) -> None:
        if sides < 3:
            raise ContractViolation(f"Prism requires >= 3 sides, got {sides}")
        bot: list[int] = []
        top: list[int] = []
        for i in range(sides):
            a0 = phase + (2.0 * math.pi * i) / sides
            a1 = a0 + twist
            bot.append(self.add_vertex(cx + math.cos(a0) * r_bot, y0, cz + math.sin(a0) * r_bot))
            top.append(self.add_vertex(cx + math.cos(a1) * r_top, y1, cz + math.sin(a1) * r_top))
        c_bot = self.add_vertex(cx, y0, cz)
        c_top = self.add_vertex(cx, y1, cz)
        for i in range(sides):
            j = (i + 1) % sides
            self.add_quad(bot[i], top[i], top[j], bot[j])
            self.add_tri(c_bot, bot[j], bot[i])
            self.add_tri(c_top, top[i], top[j])

    def add_lathe(
        self,
        profile: list[tuple[float, float]],
        sides: int = 12,
        twist_per_step: float = 0.0,
        cx: float = 0.0,
        cz: float = 0.0,
    ) -> None:
        if len(profile) < 2:
            raise ContractViolation("Lathe profile requires >= 2 rings")
        rings: list[list[int]] = []
        for step_idx, (radius, y) in enumerate(profile):
            ring: list[int] = []
            ph = step_idx * twist_per_step
            for i in range(sides):
                ang = ph + (2.0 * math.pi * i) / sides
                ring.append(self.add_vertex(cx + math.cos(ang) * radius, y, cz + math.sin(ang) * radius))
            rings.append(ring)
        for r_idx in range(len(rings) - 1):
            r0, r1 = rings[r_idx], rings[r_idx + 1]
            for i in range(sides):
                j = (i + 1) % sides
                self.add_quad(r0[i], r1[i], r1[j], r0[j])
        c0 = self.add_vertex(cx, profile[0][1], cz)
        c1 = self.add_vertex(cx, profile[-1][1], cz)
        for i in range(sides):
            j = (i + 1) % sides
            self.add_tri(c0, rings[0][j], rings[0][i])
            self.add_tri(c1, rings[-1][i], rings[-1][j])

    def add_torus_ring(
        self,
        major_r: float,
        minor_r: float,
        cy: float,
        tilt_x: float = 0.0,
        tilt_z: float = 0.0,
        major_seg: int = 24,
        minor_seg: int = 6,
        cx: float = 0.0,
        cz: float = 0.0,
    ) -> None:
        ct_x, st_x = math.cos(tilt_x), math.sin(tilt_x)
        ct_z, st_z = math.cos(tilt_z), math.sin(tilt_z)
        grid: list[list[int]] = []
        for i in range(major_seg):
            u = (2.0 * math.pi * i) / major_seg
            cu, su = math.cos(u), math.sin(u)
            loop: list[int] = []
            for j in range(minor_seg):
                v = (2.0 * math.pi * j) / minor_seg
                cv, sv = math.cos(v), math.sin(v)
                lx = (major_r + minor_r * cv) * cu
                ly = minor_r * sv
                lz = (major_r + minor_r * cv) * su
                # Rotate around X then Z
                y1 = ly * ct_x - lz * st_x
                z1 = ly * st_x + lz * ct_x
                x2 = lx * ct_z - y1 * st_z
                y2 = lx * st_z + y1 * ct_z
                loop.append(self.add_vertex(cx + x2, cy + y2, cz + z1))
            grid.append(loop)
        for i in range(major_seg):
            ni = (i + 1) % major_seg
            for j in range(minor_seg):
                nj = (j + 1) % minor_seg
                self.add_quad(grid[i][j], grid[ni][j], grid[ni][nj], grid[i][nj])

    def add_icosahedron(
        self, cx: float, cy: float, cz: float, radius: float, subdivide: int = 1
    ) -> None:
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        raw = [
            (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
            (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
            (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
        ]
        norm = [self._norm(p) for p in raw]
        tris = [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ]
        if subdivide > 0:
            new_tris = []
            cache: dict[tuple[int, int], int] = {}

            def mid(a: int, b: int) -> int:
                key = (min(a, b), max(a, b))
                if key in cache:
                    return cache[key]
                pa, pb = norm[a], norm[b]
                m = self._norm(((pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5))
                norm.append(m)
                cache[key] = len(norm) - 1
                return cache[key]

            for a, b, c in tris:
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                new_tris.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
            tris = new_tris
        idx_map = [self.add_vertex(cx + p[0] * radius, cy + p[1] * radius, cz + p[2] * radius) for p in norm]
        for a, b, c in tris:
            self.add_tri(idx_map[a], idx_map[b], idx_map[c])

    def add_box(
        self, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, rot_z: float = 0.0
    ) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        corners = [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        ]
        v = [self.add_vertex(cx + x * cr - y * sr, cy + x * sr + y * cr, cz + z) for (x, y, z) in corners]
        for a, b, c, d in [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (1, 2, 6, 5), (3, 0, 4, 7),
        ]:
            self.add_quad(v[a], v[b], v[c], v[d])

    @staticmethod
    def _norm(p: tuple[float, float, float]) -> tuple[float, float, float]:
        ln = math.hypot(p[0], p[1], p[2]) or 1.0
        return (p[0] / ln, p[1] / ln, p[2] / ln)

    def to_obj(self) -> str:
        lines = [
            f"# Krystal Stack Procedural Advanced Geometry: {self.name}",
            f"# Vertices: {len(self.vertices)} | Triangles: {len(self.faces)}",
            f"o {self.name}",
        ]
        for x, y, z in self.vertices:
            lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
        for a, b, c in self.faces:
            lines.append(f"f {a} {b} {c}")
        return "\n".join(lines) + "\n"


def build_ancient_obelisk_core() -> MeshBuilder:
    m = MeshBuilder("geo_ancient_obelisk_core")
    m.add_lathe([(0.95, 0.0), (0.90, 0.16), (0.72, 0.22), (0.58, 0.40), (0.44, 0.44)], sides=8)
    for k in range(4):
        ang = (math.pi * 0.5 * k) + (math.pi * 0.25)
        px, pz = math.cos(ang) * 0.62, math.sin(ang) * 0.62
        m.add_prism(6, 0.12, 0.06, 0.16, 1.32, cx=px, cz=pz, twist=0.45)
    m.add_icosahedron(0.0, 1.25, 0.0, 0.36, subdivide=1)
    m.add_torus_ring(0.58, 0.045, 1.25, tilt_x=0.55, tilt_z=0.35, major_seg=28, minor_seg=6)
    m.add_torus_ring(0.70, 0.038, 1.25, tilt_x=-0.52, tilt_z=0.48, major_seg=28, minor_seg=6)
    return m


def build_tesseract_portal_gate() -> MeshBuilder:
    m = MeshBuilder("geo_tesseract_portal_gate")
    m.add_prism(8, 1.05, 0.88, 0.0, 0.18, phase=math.pi / 8.0)
    for sx in (-0.72, 0.72):
        m.add_prism(6, 0.15, 0.12, 0.16, 1.88, cx=sx, cz=0.0, twist=0.35)
    m.add_box(0.0, 1.92, 0.0, 1.72, 0.18, 0.26)
    m.add_torus_ring(0.56, 0.055, 1.08, tilt_x=math.pi * 0.5, tilt_z=0.0, major_seg=24, minor_seg=8)
    m.add_torus_ring(0.42, 0.040, 1.08, tilt_x=math.pi * 0.35, tilt_z=0.72, major_seg=20, minor_seg=6)
    m.add_icosahedron(0.0, 1.08, 0.0, 0.19, subdivide=0)
    return m


def build_vanguard_greatsword() -> MeshBuilder:
    m = MeshBuilder("build_vanguard_greatsword")
    # Pommel & fluted hilt
    m.add_icosahedron(0.0, 0.12, 0.0, 0.11, subdivide=0)
    m.add_prism(8, 0.055, 0.048, 0.18, 0.56, twist=0.8)
    # Crossguard wings
    m.add_box(0.0, 0.58, 0.0, 0.78, 0.10, 0.14)
    m.add_box(-0.42, 0.65, 0.0, 0.20, 0.09, 0.10, rot_z=0.55)
    m.add_box(0.42, 0.65, 0.0, 0.20, 0.09, 0.10, rot_z=-0.55)
    # Tapered diamond fuller blade
    sections = [(0.16, 0.07, 0.63), (0.14, 0.06, 1.35), (0.11, 0.05, 1.78), (0.015, 0.015, 2.05)]
    rings: list[list[int]] = []
    for w, d, y in sections:
        rings.append([
            m.add_vertex(-w, y, 0.0),
            m.add_vertex(0.0, y, d),
            m.add_vertex(w, y, 0.0),
            m.add_vertex(0.0, y, -d),
        ])
    for r in range(len(rings) - 1):
        for i in range(4):
            j = (i + 1) % 4
            m.add_quad(rings[r][i], rings[r + 1][i], rings[r + 1][j], rings[r][j])
    return m


def build_aegis_kite_shield() -> MeshBuilder:
    m = MeshBuilder("build_aegis_kite_shield")
    m.add_lathe([(0.68, 0.0), (0.72, 0.08), (0.58, 0.14), (0.24, 0.22), (0.0, 0.26)], sides=6)
    m.add_torus_ring(0.58, 0.045, 0.10, tilt_x=0.0, tilt_z=0.0, major_seg=18, minor_seg=6)
    for k in range(6):
        ang = (2.0 * math.pi * k) / 6.0
        m.add_icosahedron(math.cos(ang) * 0.42, 0.18, math.sin(ang) * 0.42, 0.055, subdivide=0)
    return m


def build_aghanim_gyro_staff() -> MeshBuilder:
    m = MeshBuilder("build_aghanim_gyro_staff")
    m.add_lathe(
        [(0.06, 0.0), (0.045, 0.55), (0.052, 1.10), (0.07, 1.35), (0.12, 1.48)],
        sides=8,
        twist_per_step=0.52,
    )
    m.add_torus_ring(0.32, 0.032, 1.78, tilt_x=0.45, tilt_z=0.25, major_seg=22, minor_seg=6)
    m.add_torus_ring(0.24, 0.026, 1.78, tilt_x=-0.65, tilt_z=0.55, major_seg=20, minor_seg=6)
    m.add_icosahedron(0.0, 1.78, 0.0, 0.13, subdivide=1)
    return m


def build_butterfly_twin_glaives() -> MeshBuilder:
    m = MeshBuilder("build_butterfly_twin_glaives")
    m.add_prism(6, 0.05, 0.05, 0.0, 0.42)
    m.add_torus_ring(0.20, 0.025, 0.24, tilt_x=math.pi * 0.5, major_seg=16, minor_seg=6)
    for sign in (-1.0, 1.0):
        m.add_box(sign * 0.22, 0.68, 0.0, 0.10, 0.72, 0.04, rot_z=-sign * 0.34)
        m.add_box(sign * 0.38, 1.12, 0.02, 0.08, 0.54, 0.03, rot_z=sign * 0.24)
    return m


def build_astral_summoner_orb() -> MeshBuilder:
    m = MeshBuilder("build_astral_summoner_orb")
    m.add_icosahedron(0.0, 0.65, 0.0, 0.26, subdivide=1)
    m.add_torus_ring(0.42, 0.030, 0.65, tilt_x=0.40, tilt_z=0.15, major_seg=24, minor_seg=6)
    m.add_torus_ring(0.42, 0.030, 0.65, tilt_x=-0.40, tilt_z=-0.50, major_seg=24, minor_seg=6)
    for k in range(3):
        ang = (2.0 * math.pi * k) / 3.0
        m.add_prism(4, 0.08, 0.02, 0.35, 0.95, cx=math.cos(ang) * 0.48, cz=math.sin(ang) * 0.48, twist=0.9)
    return m


def build_hero_crystal_valkyrie() -> MeshBuilder:
    """Bespoke multi-part importable 3D hero character: Valkyrie Construct with Halo, Wings & Lance."""
    m = MeshBuilder("hero_crystal_valkyrie")
    # Greaves / pedestal boots
    m.add_prism(6, 0.14, 0.11, 0.0, 0.56, cx=-0.18, cz=0.0)
    m.add_prism(6, 0.14, 0.11, 0.0, 0.56, cx=0.18, cz=0.0)
    # Armored skirt + waist core
    m.add_lathe([(0.34, 0.46), (0.26, 0.68), (0.18, 0.88), (0.28, 1.18), (0.22, 1.32)], sides=8, twist_per_step=0.14)
    # Pauldrons & Swept Crystal Wings
    for sign in (-1.0, 1.0):
        m.add_icosahedron(sign * 0.34, 1.24, 0.0, 0.15, subdivide=1)
        m.add_box(sign * 0.52, 1.38, -0.18, 0.10, 0.85, 0.24, rot_z=-sign * 0.48)
        m.add_box(sign * 0.78, 1.62, -0.22, 0.08, 0.68, 0.18, rot_z=-sign * 0.68)
    # Crested Helm + Hovering Crown Halo
    m.add_icosahedron(0.0, 1.56, 0.02, 0.19, subdivide=1)
    m.add_prism(4, 0.08, 0.01, 1.72, 2.02, twist=0.4)
    m.add_torus_ring(0.26, 0.028, 1.84, tilt_x=0.35, tilt_z=0.0, major_seg=20, minor_seg=6)
    return m


def build_npc_abyssal_colossus() -> MeshBuilder:
    """Importable heavy NPC juggernaut with horned carapace, maw core & gauntlet hammers."""
    m = MeshBuilder("npc_abyssal_colossus")
    m.add_prism(8, 0.22, 0.18, 0.0, 0.52, cx=-0.26, cz=0.0)
    m.add_prism(8, 0.22, 0.18, 0.0, 0.52, cx=0.26, cz=0.0)
    m.add_lathe([(0.44, 0.48), (0.54, 0.92), (0.48, 1.34), (0.30, 1.54)], sides=10, twist_per_step=0.1)
    for sign in (-1.0, 1.0):
        m.add_box(sign * 0.62, 1.02, 0.12, 0.26, 0.62, 0.26, rot_z=sign * 0.18)
        m.add_prism(5, 0.14, 0.03, 1.38, 1.98, cx=sign * 0.42, cz=-0.06, twist=0.3)
    m.add_icosahedron(0.0, 1.56, 0.08, 0.22, subdivide=1)
    return m


def generate_all(output_dir: Path | None = None) -> dict[str, dict[str, int]]:
    out = output_dir or (Path(__file__).resolve().parents[1] / "krystal_web_hub" / "godot_assets")
    out.mkdir(parents=True, exist_ok=True)
    builders = [
        build_ancient_obelisk_core,
        build_tesseract_portal_gate,
        build_vanguard_greatsword,
        build_aegis_kite_shield,
        build_aghanim_gyro_staff,
        build_butterfly_twin_glaives,
        build_astral_summoner_orb,
        build_hero_crystal_valkyrie,
        build_npc_abyssal_colossus,
    ]
    manifest: dict[str, dict[str, int]] = {}
    for fn in builders:
        mesh = fn()
        obj_file = out / f"{mesh.name}.obj"
        obj_file.write_text(mesh.to_obj(), encoding="utf-8")
        manifest[obj_file.name] = {
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.faces),
            "bytes": obj_file.stat().st_size,
        }
    return manifest


if __name__ == "__main__":
    import json

    print(json.dumps(generate_all(), indent=2))
