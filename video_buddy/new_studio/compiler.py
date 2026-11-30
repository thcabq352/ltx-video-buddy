"""Six-section Slate shot to an LTX-2.5 prompt, a dialogue list, and a cue list.

Sections follow Imagination Studio's Slate (subject, composition, lighting,
camera, style, mood). Frame counts are 8n+1. Spoken lines are emitted as
``<d>`` tags so the Sharp Spec gate can read them, then rendered as Chatterbox
audio followed by the LTX-2.5 audio-to-video graph.
"""

from __future__ import annotations

import re

from new_studio import lengths
from new_studio.models import VIDEO, reject_video_choice
from new_studio.sharp import SharpSpecError, resolve

SECTIONS = ("subject", "composition", "lighting", "camera", "style", "mood")
NEGATIONS = re.compile(r"\b(no|not|without|never|n't)\b", re.I)


def _sentence(text: str) -> str:
    text = " ".join(str(text or "").split())
    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    return text


def sections_of(shot: dict) -> dict:
    raw = shot.get("sections") or shot.get("promptSections") or {}
    if not isinstance(raw, dict):
        raw = {}
    # Slate's prompt field is the working text when a section was not split yet.
    prompt = (shot.get("prompt") or "").strip()
    out = {name: _sentence(raw.get(name) or "") for name in SECTIONS}
    if prompt and not any(out.values()):
        out["subject"] = _sentence(prompt)
    return out


def dialogue_tags(lines: list[dict]) -> str:
    tags = []
    for line in lines:
        text = " ".join(str(line.get("text") or "").split())
        if not text:
            continue
        lang = line.get("language") or "English"
        tags.append(f"<d>[{lang}] {text}</d>")
    return " ".join(tags)


def _lines(shot: dict) -> list[dict]:
    extra = shot.get("tf") or {}
    found = extra.get("lines") or shot.get("lines") or []
    out = []
    for line in found:
        if not isinstance(line, dict):
            continue
        text = (line.get("text") or "").strip()
        if text:
            out.append(line)
    return out


def compile_shot(project: dict, shot: dict, *, chain: str | None = None) -> dict:
    """Compile one shot. A stored ``minimax-h3`` target is ignored and warned."""

    warnings: list[str] = []
    defaults = project.get("defaults") or {}
    stored = defaults.get("targetModel") or shot.get("targetModel")
    try:
        reject_video_choice(None if stored in (None, "", "ltx-2.5") else stored)
    except Exception as exc:
        warnings.append(f"Stored target {stored} is ignored. {exc}")
    spec = shot.get("spec") or {}
    try:
        size = resolve(spec.get("preset") or defaults.get("preset") or "sharp16", spec.get("width"), spec.get("height"))
    except SharpSpecError as exc:
        raise SharpSpecError(str(exc)) from exc
    part = sections_of(shot)
    asked = float(spec.get("durationSec") or defaults.get("durationSec") or 8)
    spoken = _lines(shot)
    if spoken:
        frames = lengths.dialogue_frames(asked)
        if asked > lengths.DIALOGUE_MAX_S:
            warnings.append(
                f"Spoken lines stay at or under {lengths.DIALOGUE_MAX_S} s "
                f"({lengths.says(frames)}). A longer line is stitched from those pieces."
            )
    else:
        frames = lengths.nearest(asked)
        if abs(frames / lengths.FPS - asked) > 0.4:
            warnings.append(f"The shot asks for {asked:g} s and renders as {lengths.says(frames)} (8n+1 frames).")
    if spec.get("fps") and int(spec["fps"]) != lengths.FPS:
        warnings.append(f"LTX-2.5 clips in this studio are {lengths.FPS} fps. The shot says {spec['fps']}.")

    extra = shot.get("tf") or {}
    start = extra.get("start") or ("references" if extra.get("cast") else "text")
    references = [p for p in (extra.get("references") or []) if isinstance(p, str)]
    image = extra.get("image") if start == "image" else None
    previous = chain if start == "previous" else extra.get("first_frame_from")
    if start == "cast" and not references:
        warnings.append("No pinned stills on the cast. The shot renders from text.")
        start = "text"
    mode = "references" if references else "image" if image else "previous" if previous else "text"
    workflow = {
        "text": VIDEO["workflow_text"],
        "image": VIDEO["workflow_image"],
        "references": VIDEO["workflow_references"],
        "previous": VIDEO["workflow_last_frame"],
    }[mode]
    picture = " ".join(bit for bit in (part["style"], part["subject"], part["composition"], part["lighting"], part["mood"]) if bit)
    camera = " ".join(bit for bit in (part["camera"],) if bit)
    cues = extra.get("cues") or []
    if isinstance(cues, str):
        cues = [cues]
    music = extra.get("music") or ""
    tags = dialogue_tags(spoken)
    prompt = " ".join(bit for bit in (picture, camera, tags) if bit)
    for field, text in {**part, "prompt": prompt}.items():
        if text and NEGATIONS.search(text):
            warnings.append(
                f"{field}: a negation is in the words. LTX has no negative prompt, and what a prompt names tends to appear."
            )
    passes = []
    if spoken:
        passes.append({
            "module": "voice",
            "engine": "chatterbox",
            "what": "TTS for the spoken lines",
            "max_s": lengths.DIALOGUE_MAX_S,
            "pieces": lengths.pieces_for_line(asked),
        })
        passes.append({
            "module": "comfy",
            "workflow": VIDEO["workflow_audio"],
            "what": "LTX-2.5 audio-to-video, after Chatterbox is unloaded",
            "resident": "ltx-2.5-dit",
        })
    else:
        passes.append({"module": "comfy", "workflow": VIDEO["workflow_text"], "what": "text encoder, then offload", "resident": "gemma-encoder"})
        passes.append({
            "module": "comfy",
            "workflow": workflow,
            "what": "LTX-2.5 DiT joint audio-video, encoder unloaded",
            "resident": "ltx-2.5-dit",
        })
    # Keyframes and a last-frame chain stay on the LTX graphs even for a still opener.
    if mode == "previous":
        passes[-1]["workflow"] = VIDEO["workflow_last_frame"]
        passes[-1]["chain"] = previous
    if mode == "references":
        passes[-1]["workflow"] = VIDEO["workflow_references"]
        passes[-1]["references"] = references
    plan = {
        "model": "ltx-2.5",
        "quant": "Q3_K_S",
        "frames": frames,
        "seconds": round(frames / lengths.FPS, 3),
        "fps": lengths.FPS,
        "width": size["width"],
        "height": size["height"],
        "preset": size["id"],
        "preset_label": size.get("label"),
        "seed": int(extra.get("seed") or size.get("seed") or 1),
        "workflow": passes[-1]["workflow"],
        "mode": mode,
        "fit": "unverified",
        "passes": passes,
        "dialogue": [line.get("text") for line in spoken],
        "cues": list(cues),
        "music": music,
    }
    if image:
        plan["image"] = image
    if references:
        plan["references"] = references
    return {
        "prompt": prompt,
        "sections": part,
        "plan": plan,
        "mode": mode,
        "dialogue": "chatterbox" if spoken else "joint",
        "warnings": warnings,
        "chars": len(prompt),
        "model": "ltx-2.5",
    }
