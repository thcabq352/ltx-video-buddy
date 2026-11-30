"""LTX-2.5 frame counts. Valid lengths are 8n+1, minimum 9. Never 8.

Spoken lines are a separate cap: lip tracking on the audio-to-video graph
was measured in Video Buddy as dying near 7.4 s, so a line stays at or under
6.5 s and a longer line is stitched from those pieces.
"""

from __future__ import annotations

FPS = 24
STEP = 8
MIN_FRAMES = 9
# One LTX-2.5 distilled clip: 8*24+1.
MAX_FRAMES = 193
# Chatterbox, then ltx25_a2v. Pieces stay at or under this.
DIALOGUE_MAX_S = 6.5


def valid(frames: int) -> bool:
    return MIN_FRAMES <= int(frames) <= MAX_FRAMES and (int(frames) - 1) % STEP == 0


def snap(n: int) -> int:
    """Nearest legal count. 8 becomes 9. Counts above the clip max clamp."""

    try:
        raw = int(n)
    except (TypeError, ValueError):
        return MIN_FRAMES
    if raw <= MIN_FRAMES:
        return MIN_FRAMES
    k = max(1, round((raw - 1) / STEP))
    frames = k * STEP + 1
    return min(frames, MAX_FRAMES)


def nearest(seconds: float, longest: int = MAX_FRAMES) -> int:
    frames = snap(int(round(float(seconds) * FPS)))
    if frames > longest:
        return snap(longest)
    return frames


def dialogue_frames(seconds: float) -> int:
    """Legal count for one spoken piece, never longer than ``DIALOGUE_MAX_S``."""

    cap = snap(int(DIALOGUE_MAX_S * FPS))
    return nearest(min(float(seconds), DIALOGUE_MAX_S), longest=cap)


def says(frames: int) -> str:
    return f"{frames} frames, {frames / FPS:.3f}".rstrip("0").rstrip(".") + " s"


def pieces_for_line(seconds: float) -> list[int]:
    """Split a spoken line into 6.5 s pieces, each 8n+1 frames."""

    left = max(float(seconds), 0.5)
    out: list[int] = []
    while left > 0.05 and len(out) < 24:
        chunk = min(left, DIALOGUE_MAX_S)
        out.append(dialogue_frames(chunk))
        left -= chunk
    return out or [dialogue_frames(1)]
