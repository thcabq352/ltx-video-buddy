"""Plans for the six engines. GPU work is a ComfyUI graph id, not a second video model."""

from __future__ import annotations

from new_studio import lengths
from new_studio.compiler import dialogue_tags
from new_studio.models import IMAGES, MUSIC, SOUND, VIDEO, VOICES, ModelRejected, reject_video_choice, require_experimental
from new_studio.sharp import banned, resolve

_HEAVY_GIB = {
    "comfy": VIDEO["file_gib"],
    "voice": VOICES["chatterbox"]["files_gib"],
    "music": MUSIC["ace-step"]["files_gib"],
    "bolt": 0.2,
}


def need_mb(kind: str, params: dict | None = None) -> int:
    params = params or {}
    if kind == "voice":
        engine = params.get("engine") or "chatterbox"
        return int(VOICES.get(engine, VOICES["chatterbox"])["files_gib"] * 1024) + 512
    if kind == "music":
        engine = params.get("engine") or "ace-step"
        return int(MUSIC.get(engine, MUSIC["ace-step"])["files_gib"] * 1024) + 512
    if kind in {"video", "studio", "long", "scout", "edit", "sfx", "foley"}:
        return int(VIDEO["file_gib"] * 1024) + 768
    return 256


def plan_for(kind: str, params: dict) -> dict:
    params = dict(params or {})
    reject_video_choice(params.get("model") or params.get("video_model"))
    if kind in {"video", "long"}:
        return plan_video(params, long=kind == "long")
    if kind == "studio":
        still = plan_still(params)
        video = plan_video({**params, "image": "studio-still"}, long=False)
        video["passes"] = still["passes"] + video["passes"]
        video["still"] = still
        video["kind"] = "studio"
        return video
    if kind == "scout":
        return plan_still(params)
    if kind == "edit":
        return plan_picture_edit(params)
    if kind == "voice":
        return plan_voice(params)
    if kind == "music":
        return plan_music(params)
    if kind == "sfx":
        return plan_sfx(params)
    if kind == "foley":
        return plan_foley(params)
    if kind == "previs":
        return {"kind": "previs", "passes": [{"module": "cpu", "what": "motion previs"}], "source": params.get("source") or params.get("clip"), "start": params.get("start") or 0, "end": params.get("end") or 5, "fit": "unverified"}
    if kind in {"export", "roughcut"}:
        return {"kind": kind, "passes": [{"module": "cpu", "what": "edit desk"}], "clips": params.get("clips") or [], "fit": "unverified"}
    if kind == "qa":
        return {"kind": "qa", "passes": [{"module": "cpu", "what": "sharp spec gate"}], "path": params.get("path"), "prompt": params.get("prompt") or "", "fit": "unverified"}
    if kind == "graphics":
        return {"kind": "graphics", "passes": [{"module": "cpu", "what": "ffmpeg title"}], "title": (params.get("title") or params.get("data") or {}).get("text") if isinstance(params.get("data"), dict) else params.get("title") or "Title", "fit": "unverified"}
    if kind == "story":
        return {"kind": "story", "passes": [{"module": "bolt", "what": "first AD on CPU"}], "logline": params.get("logline") or "", "fit": "unverified"}
    raise ModelRejected(f"unknown job kind {kind}")


def plan_video(params: dict, *, long: bool) -> dict:
    size = resolve(params.get("preset"), params.get("width"), params.get("height"))
    prompt = " ".join(str(params.get("prompt") or "").split())
    if not prompt and not params.get("lines"):
        raise ModelRejected("a clip needs a prompt")
    lines = list(params.get("lines") or [])
    if not lines and "<d>" in prompt:
        lines = [{"text": "from prompt", "language": "English"}]
    spoken = bool(lines) or bool(params.get("dialogue"))
    seconds = float(params.get("seconds") or params.get("total_seconds") or 8)
    if spoken:
        frames = lengths.dialogue_frames(min(seconds, lengths.DIALOGUE_MAX_S))
        pieces = lengths.pieces_for_line(seconds)
    else:
        frames = lengths.nearest(seconds)
        pieces = [frames]
    if "<d>" not in prompt and lines:
        prompt = (prompt + " " + dialogue_tags([{"text": line if isinstance(line, str) else line.get("text", ""), "language": "English"} for line in lines])).strip()
    passes = []
    if spoken:
        passes.append({"module": "voice", "engine": "chatterbox", "resident": "chatterbox", "what": "TTS, then unload"})
        workflow = VIDEO["workflow_audio"]
    elif params.get("references"):
        workflow = VIDEO["workflow_references"]
    elif params.get("image") or params.get("first_frame"):
        workflow = VIDEO["workflow_image"]
    else:
        passes.append({"module": "comfy", "resident": "gemma-encoder", "what": "text encoder, then offload"})
        workflow = VIDEO["workflow_text"]
    chained = long or seconds > (frames / lengths.FPS + 0.2)
    if chained and not spoken:
        workflow = VIDEO["workflow_last_frame"]
    if params.get("keyframes") and not spoken:
        workflow = VIDEO["workflow_keyframes"]
    what = "Chatterbox audio, then LTX-2.5 audio-to-video" if spoken else "LTX-2.5 Q3 joint audio-video"
    if chained and not spoken:
        what = "last-frame chain"
    passes.append({"module": "comfy", "resident": "ltx-2.5-dit", "what": what, "workflow": workflow})
    if spoken and len(pieces) > 1:
        chain = [
            {
                "index": index,
                "duration_s": round(count / lengths.FPS, 3),
                "frames": count,
                "use_last_frame": index > 0,
                "workflow": VIDEO["workflow_audio"],
            }
            for index, count in enumerate(pieces)
        ]
    elif chained:
        chain = _chain(seconds, spoken=False)
    else:
        chain = []
    _assert_sequence(passes)
    return {
        "kind": "long" if long else "video",
        "model": "ltx-2.5",
        "quant": "Q3_K_S",
        "file": VIDEO["file"],
        "advertised_gb": VIDEO["advertised_gb"],
        "file_gib": VIDEO["file_gib"],
        "fit": "unverified",
        "prompt": prompt,
        "frames": frames,
        "pieces": pieces,
        "seconds": round(frames / lengths.FPS, 3),
        "width": size["width"],
        "height": size["height"],
        "preset": size["id"],
        "preset_label": size.get("label"),
        "seed": int(params.get("seed") or size.get("seed") or 1),
        "workflow": passes[-1]["workflow"],
        "passes": passes,
        "chain": chain,
        "references": list(params.get("references") or []),
        "image": params.get("image") or params.get("first_frame"),
        "joint_audio_video": not spoken,
        "spoken": "chatterbox-then-ltx25_a2v" if spoken else None,
    }


def plan_still(params: dict) -> dict:
    model = params.get("image_model") or "flux3-klein"
    if model not in IMAGES or model == "qwen-image-edit":
        raise ModelRejected("stills are flux3-klein or qwen-image")
    width = int(params.get("width") or 1024)
    height = int(params.get("height") or 1024)
    if banned(width, height):
        raise ModelRejected("1376x768 is not rendered. Pick another still size.")
    row = IMAGES[model]
    return {
        "kind": "scout",
        "model": model,
        "label": row["label"],
        "files_gib": row["files_gib"],
        "license": row["license"],
        "fit": "unverified",
        "prompt": params.get("prompt") or "",
        "width": width,
        "height": height,
        "count": int(params.get("count") or 1),
        "seed": int(params.get("seed") or 1),
        "passes": [{"module": "comfy", "resident": model, "what": row["label"]}],
    }


def plan_picture_edit(params: dict) -> dict:
    row = IMAGES["qwen-image-edit"]
    if not params.get("image") or not params.get("prompt"):
        raise ModelRejected("a picture edit needs image and prompt")
    return {
        "kind": "edit",
        "model": row["id"],
        "label": row["label"],
        "files_gib": row["files_gib"],
        "fit": "unverified",
        "license": row["license"],
        "note": row.get("note"),
        "passes": [{"module": "comfy", "resident": "qwen-image-edit", "what": row["label"]}],
    }


def plan_voice(params: dict) -> dict:
    engine = params.get("engine") or "chatterbox"
    if engine not in VOICES:
        raise ModelRejected("voices are chatterbox, qwen3-tts, or drama3 (experimental)")
    require_experimental(engine)
    if not (params.get("text") or "").strip():
        raise ModelRejected("a voice take needs text")
    row = VOICES[engine]
    return {
        "kind": "voice",
        "engine": engine,
        "label": row["label"],
        "files_gib": row["files_gib"],
        "license": row["license"],
        "fit": "unverified",
        "experimental": row["experimental"],
        "text": params["text"].strip(),
        "passes": [{"module": "voice", "resident": engine, "what": row["label"]}],
    }


def plan_music(params: dict) -> dict:
    engine = params.get("engine") or "ace-step"
    if engine not in MUSIC:
        raise ModelRejected("music is ace-step, or music3 when that experiment is on")
    require_experimental(engine)
    if not (params.get("caption") or params.get("prompt") or "").strip():
        raise ModelRejected("a song needs a caption")
    row = MUSIC[engine]
    return {
        "kind": "music",
        "engine": engine,
        "label": row["label"],
        "files_gib": row["files_gib"],
        "license": row["license"],
        "fit": "unverified",
        "experimental": row["experimental"],
        "caption": (params.get("caption") or params.get("prompt")).strip(),
        "lyrics": params.get("lyrics") or "",
        "seconds": float(params.get("seconds") or 30),
        "passes": [{"module": "music", "resident": engine, "what": row["label"]}],
    }


def plan_sfx(params: dict) -> dict:
    if not (params.get("prompt") or "").strip():
        raise ModelRejected("a sound effect needs a prompt")
    row = SOUND["sfx"]
    return {
        "kind": "sfx",
        "model": row["id"],
        "label": row["label"],
        "files_gib": row["files_gib"],
        "fit": "unverified",
        "seconds": float(params.get("seconds") or 5),
        "passes": [{"module": "comfy", "resident": "stable-audio-open", "what": row["label"]}],
    }


def plan_foley(params: dict) -> dict:
    if not params.get("video"):
        raise ModelRejected("foley needs a video path")
    return {
        "kind": "foley",
        "model": "ltx-2.5",
        "workflow": VIDEO["workflow_foley"],
        "label": SOUND["foley"]["label"],
        "fit": "unverified",
        "passes": [{"module": "comfy", "resident": "ltx-2.5-dit", "what": "video-to-audio, DiT alone"}],
    }


def _chain(seconds: float, spoken: bool) -> list[dict]:
    try:
        from master_agent.hands import plan_last_frame_chain

        planned = plan_last_frame_chain(seconds)
        clips = [{"index": clip.index, "duration_s": clip.duration_s, "use_last_frame": clip.use_last_frame} for clip in planned.clips]
    except Exception:
        step = lengths.DIALOGUE_MAX_S if spoken else 8.0
        count = max(1, int(round(seconds / step + 0.49)))
        clips = [{"index": i, "duration_s": step, "use_last_frame": i > 0} for i in range(count)]
    if spoken:
        for clip in clips:
            clip["duration_s"] = min(float(clip["duration_s"]), lengths.DIALOGUE_MAX_S)
            clip["workflow"] = VIDEO["workflow_audio"]
    else:
        for clip in clips:
            clip["workflow"] = VIDEO["workflow_last_frame"] if clip["use_last_frame"] else VIDEO["workflow_text"]
    return clips


def _assert_sequence(passes: list[dict]) -> None:
    residents = [row.get("resident") for row in passes]
    if "gemma-encoder" in residents and "ltx-2.5-dit" in residents:
        enc = residents.index("gemma-encoder")
        dit = residents.index("ltx-2.5-dit")
        if enc == dit:
            raise ModelRejected("the text encoder and the DiT are not loaded together")
    if residents.count("ltx-2.5-dit") and "chatterbox" in residents:
        if residents.index("chatterbox") > residents.index("ltx-2.5-dit"):
            raise ModelRejected("Chatterbox runs before the audio-to-video graph and is unloaded first")
