#!/usr/bin/env python3
"""
Builds `monetizacia/krystal_stack_gameplay_showcase.mp4` from real Chromium
captures rendered by Krystal Web Hub (`127.0.0.1:8080`) using OpenCV + Pillow.
Zero bare `assert` statements.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
MONET_DIR = REPO_ROOT / "monetizacia"
OUT_MP4 = MONET_DIR / "krystal_stack_gameplay_showcase.mp4"

SLIDES: List[Tuple[Path, str, str]] = [
    (
        REPO_ROOT / "docs/assets/renders/krystal_hub_design_manual_v2.png",
        "01 // DESIGN MANUAL v2.0 HUB (127.0.0.1:8080)",
        "6 Organized Dropdowns · Obsidian Bevel UI · Live Telemetry Tracker (0 Console Errors)",
    ),
    (
        REPO_ROOT / "docs/assets/renders/lost_heaven_hybrid_studio.png",
        "02 // MULTI-MODE PROJECTION: LOST HEAVEN HYBRID",
        "Three-Space T7 Phase Sync · Dual Game Modes · Same State S -> Different Render(S)",
    ),
    (
        REPO_ROOT / "docs/assets/renders/krystal_engine_v2_witcher_battle.png",
        "03 // 3D STRESS-TEST HARNESS: WITCHER x TATRY ARENA",
        "50-58 FPS Chromium · 132-155 Draw Calls · Dual Combatant Lunge + VITAL_MAX_HP == 6",
    ),
    (
        REPO_ROOT / "docs/assets/renders/krystal_engine_v2_live_telemetry.png",
        "04 // CROSS-UI TELEMETRY & MEDALLION VERIFICATION",
        "Live Medallion Scan · Blade Oil Preparation · /api/showcase/telemetry_track Verified",
    ),
]


def _render_frame(img_path: Path, title: str, subtitle: str, size: Tuple[int, int] = (1280, 720)) -> np.ndarray:
    w, h = size
    canvas = Image.new("RGB", (w, h), (3, 7, 18))
    src = Image.open(img_path).convert("RGB")
    bar_h = 84
    avail_h = h - bar_h
    scale = min(w / src.width, avail_h / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((w - nw) // 2, bar_h + (avail_h - nh) // 2))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, bar_h], fill=(9, 13, 24))
    draw.rectangle([0, 0, w, 4], fill=(237, 28, 36))
    font_lg = ImageFont.load_default()
    draw.text((24, 18), title, fill=(251, 191, 36), font=font_lg)
    draw.text((24, 46), subtitle, fill=(56, 189, 248), font=font_lg)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def main() -> None:
    MONET_DIR.mkdir(parents=True, exist_ok=True)
    fps = 24
    writer = cv2.VideoWriter(str(OUT_MP4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    frames = [_render_frame(p, t, s) for (p, t, s) in SLIDES if p.exists()]
    if not frames:
        raise RuntimeError("No verified render PNGs found in docs/assets/renders/")
    for idx, frame in enumerate(frames):
        # 3 seconds hold per verified slide + 0.5s crossfade transition
        for _ in range(fps * 3):
            writer.write(frame)
        nxt = frames[(idx + 1) % len(frames)]
        for step in range(12):
            alpha = step / 12.0
            blend = cv2.addWeighted(frame, 1.0 - alpha, nxt, alpha, 0.0)
            writer.write(blend)
    writer.release()
    print({"status": "OK", "mp4": str(OUT_MP4), "bytes": OUT_MP4.stat().st_size, "slides": len(frames)})


if __name__ == "__main__":
    main()
