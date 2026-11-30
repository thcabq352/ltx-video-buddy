"""Edit desk: concat, dialogue ducking, and FCPXML / EDL export. CPU only."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape


def duck_filter(music_db: float = -12) -> str:
    """FFmpeg filter: music sidechained under the clip's own dialogue."""

    return (
        "[1:a]volume="
        + format(music_db, ".1f")
        + "dB[bed];"
        "[0:a][bed]sidechaincompress=threshold=0.05:ratio=8:attack=20:release=250[mix]"
    )


def edl(title: str, clips: list[dict], fps: int = 24) -> str:
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    at = 0
    for index, clip in enumerate(clips, start=1):
        length = float(clip.get("duration") or clip.get("seconds") or 5)
        start = _tc(at, fps)
        at += length
        end = _tc(at, fps)
        src_in = _tc(float(clip.get("in") or 0), fps)
        src_out = _tc(float(clip.get("in") or 0) + length, fps)
        name = Path(str(clip.get("path") or clip.get("name") or f"clip-{index}")).name
        lines.append(f"{index:03d}  AX       V     C        {src_in} {src_out} {start} {end}")
        lines.append(f"* FROM CLIP NAME: {name}")
        lines.append("")
    return "\n".join(lines)


def fcpxml(title: str, clips: list[dict], fps: int = 24) -> str:
    assets = []
    spine = []
    for index, clip in enumerate(clips, start=1):
        length = float(clip.get("duration") or clip.get("seconds") or 5)
        frames = max(1, int(round(length * fps)))
        ref = f"r{index}"
        name = Path(str(clip.get("path") or f"clip-{index}.mp4")).name
        assets.append(
            f'<asset id="{ref}" name="{escape(name)}" src="{escape(str(clip.get("path") or name))}" '
            f'start="0s" duration="{frames}/{fps}s" hasVideo="1" hasAudio="1"/>'
        )
        spine.append(
            f'<asset-clip ref="{ref}" name="{escape(name)}" duration="{frames}/{fps}s" offset="{frames * (index - 1)}/{fps}s"/>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE fcpxml>\n'
        '<fcpxml version="1.9">\n'
        "  <resources>\n"
        f'    <format id="f1" frameDuration="1/{fps}s" width="1152" height="640"/>\n'
        + "\n".join(f"    {row}" for row in assets)
        + "\n  </resources>\n"
        "  <library>\n"
        "    <event>\n"
        f'      <project name="{escape(title)}">\n'
        '        <sequence format="f1">\n'
        "          <spine>\n"
        + "\n".join(f"            {row}" for row in spine)
        + "\n          </spine>\n"
        "        </sequence>\n"
        "      </project>\n"
        "    </event>\n"
        "  </library>\n"
        "</fcpxml>\n"
    )


def rough_cut(title: str, clips: list[dict], beats: list[float] | None = None) -> dict:
    """Lay clips so each cut sits on the next beat when beats are given."""

    ordered = []
    cursor = 0.0
    beat_at = list(beats or [])
    for index, clip in enumerate(clips):
        length = float(clip.get("duration") or clip.get("seconds") or 5)
        if beat_at:
            target = next((beat for beat in beat_at if beat > cursor + 0.2), cursor + length)
            length = max(0.5, target - cursor)
        ordered.append({**clip, "in": float(clip.get("in") or 0), "duration": round(length, 3), "start": round(cursor, 3)})
        cursor += length
    return {
        "title": title,
        "timeline": ordered,
        "edl": edl(title, ordered),
        "fcpxml": fcpxml(title, ordered),
        "duck": duck_filter(),
        "duration": round(cursor, 3),
    }


def concat_command(clips: list[Path], dest: Path) -> list[str]:
    listing = dest.with_suffix(".txt")
    listing.write_text("".join(f"file '{path}'\n" for path in clips), encoding="utf-8")
    return ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(dest)]


def try_concat(clips: list[Path], dest: Path) -> dict:
    if not shutil.which("ffmpeg"):
        return {"ran": False, "note": "ffmpeg is not on PATH"}
    missing = [str(path) for path in clips if not path.is_file()]
    if missing:
        return {"ran": False, "note": "missing clips", "missing": missing}
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = concat_command(clips, dest)
    done = subprocess.run(command, capture_output=True, text=True)
    return {"ran": done.returncode == 0, "returncode": done.returncode, "stderr": (done.stderr or "")[-400:]}


def _tc(seconds: float, fps: int) -> str:
    frames = int(round(seconds * fps))
    seconds_whole, frame = divmod(frames, fps)
    minutes, second = divmod(seconds_whole, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}:{minute:02d}:{second:02d}:{frame:02d}"
