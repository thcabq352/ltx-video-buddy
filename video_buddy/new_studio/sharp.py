"""Sizes this studio will render. Wasserman's 1376x768 Sharp Spec is refused.

The 16 GB stand-in is 1152x640 at seed 42. It is labeled as a smaller variant.
Whether that size fits an RTX 5060 Ti with the LTX-2.5 Q3 weights is unverified
on this machine.
"""

from __future__ import annotations

BANNED_SIZES = {(1376, 768)}
SHARP16 = {
    "id": "sharp16",
    "width": 1152,
    "height": 640,
    "seed": 42,
    "seconds": (8, 10),
    "label": (
        "16 GB Sharp Spec variant, 1152x640, seed 42. "
        "Not Wasserman's Sharp Spec (1376x768). Fit on an RTX 5060 Ti is unverified."
    ),
    "fit": "unverified",
}
PRESETS = {
    "sharp16": SHARP16,
    "small": {"id": "small", "width": 864, "height": 480, "seed": None, "label": "Small 864x480"},
    "square": {"id": "square", "width": 768, "height": 768, "seed": None, "label": "Square 768"},
    "portrait": {"id": "portrait", "width": 768, "height": 1152, "seed": None, "label": "Portrait 768x1152"},
}
QA_TAKES = 2


class SharpSpecError(ValueError):
    pass


def banned(width: int, height: int) -> bool:
    return (int(width), int(height)) in BANNED_SIZES


def resolve(preset: str | None = None, width: int | None = None, height: int | None = None) -> dict:
    """A size this studio will queue. ``sharp`` and 1376x768 are refused."""

    name = (preset or "sharp16").strip().lower()
    if name in {"sharp", "wasserman", "1376x768"}:
        raise SharpSpecError(
            "1376x768 is Wasserman's Sharp Spec and is not rendered on a 16 GB card. "
            "Use preset sharp16 (1152x640, seed 42), which is a labeled smaller variant."
        )
    if width not in (None, "") and height not in (None, ""):
        w, h = int(width), int(height)
        if banned(w, h):
            raise SharpSpecError(
                f"{w}x{h} is Wasserman's Sharp Spec and is not rendered here. Use sharp16 (1152x640)."
            )
        if w % 32 or h % 32:
            raise SharpSpecError("width and height must be multiples of 32")
        if w * h > 1152 * 640:
            raise SharpSpecError(
                f"{w}x{h} is larger than the 16 GB variant (1152x640). "
                "A bigger frame was not measured on a 16 GB card."
            )
        return {"id": "custom", "width": w, "height": h, "seed": None, "label": f"Custom {w}x{h}", "fit": "unverified"}
    if name not in PRESETS:
        known = ", ".join(PRESETS)
        raise SharpSpecError(f"unknown preset {preset!r}. This studio has {known}.")
    chosen = dict(PRESETS[name])
    if name == "sharp16":
        chosen["seed"] = SHARP16["seed"]
    return chosen
