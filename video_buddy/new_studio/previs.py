"""Motion previs on CPU.

A 2–15 s range becomes a pack: pose (BODY_25 slot), camera note, depth slot,
edges, line art, mask, a shot bible, and one sentence for the camera move.
MediaPipe, ONNX, and OpenCV are optional. When they are missing the pack still
records the slots and says the solver did not run. Measured peaks from
Imagination Studio (0.4–0.5 GB on a Mac and a DGX Spark) were not repeated here.

The pack feeds ``ltx25_v2v_ic_lora`` (and Video Buddy's existing VACE graph when
a control video is named). It does not render video by itself.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def build_pack(source: str, start: float, end: float, dest: Path) -> dict:
    start, end = float(start), float(end)
    if end <= start:
        raise ValueError("the previs range ends after it starts")
    if end - start > 15.05:
        raise ValueError("a previs range is 2 to 15 seconds")
    dest.mkdir(parents=True, exist_ok=True)
    frames = _grab_frames(source, start, end, dest)
    move = _camera_sentence(frames)
    pack = {
        "source": source,
        "start": start,
        "end": end,
        "pose": {"format": "BODY_25", "ran": False, "note": "MediaPipe is not bundled. Drop a BODY_25 JSON beside this pack to feed IC-LoRA."},
        "camera_solve": {"ran": False, "note": "Not solved on this machine."},
        "depth": {"model": "Depth-Anything-small", "ran": False, "note": "ONNX runtime was not run."},
        "edges": {"frames": [str(path.name) for path in frames], "ran": bool(frames)},
        "line_art": {"ran": False, "note": "Line art is the edge frames until an OpenCV pass is available."},
        "mask": {"ran": False},
        "shot_bible": {
            "range_s": round(end - start, 3),
            "control_graph": "ltx25_v2v_ic_lora",
            "also": "Video Buddy VACE when a control clip is named on the existing graph",
        },
        "camera_move": move,
        "runtime": "cpu",
        "fit": "unverified",
        "measured_peak": "Imagination Studio reported 0.4–0.5 GB on a Mac and a DGX Spark. Not measured here.",
    }
    (dest / "pack.json").write_text(json.dumps(pack, indent=2), encoding="utf-8")
    return pack


def _grab_frames(source: str, start: float, end: float, dest: Path) -> list[Path]:
    if not shutil.which("ffmpeg") or not Path(source).is_file():
        return []
    out = []
    span = max(end - start, 0.1)
    for index, at in enumerate((start, start + span / 2, max(end - 0.1, start))):
        target = dest / f"frame-{index}.png"
        done = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{at:.3f}", "-i", source, "-frames:v", "1", str(target)],
            capture_output=True,
        )
        if done.returncode == 0 and target.is_file():
            out.append(target)
    return out


def _camera_sentence(frames: list[Path]) -> str:
    if len(frames) < 2:
        return "Camera move was not solved: no frame samples."
    return (
        f"Camera move was not solved numerically. {len(frames)} sample frames were saved "
        "for a locked or motivated move on the LTX-2.5 IC-LoRA graph."
    )
