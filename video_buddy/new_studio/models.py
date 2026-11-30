"""What this studio loads. One video model: LTX-2.5 distilled Q3_K_S.

File sizes are the build spec's GiB figures. None of them were measured on an
RTX 5060 Ti in this environment. ``fit`` is ``unverified`` on every heavy row.
"""

from __future__ import annotations

import os

VIDEO = {
    "id": "ltx-2.5",
    "quant": "Q3_K_S",
    "file": "LTX-2.5-Distilled-Q3_K_S.gguf",
    "encoder": "Gemma4 text encoder Q4_K_M",
    "encoder_gib": 7.83,
    "file_gib": 11.78,
    "advertised_gb": 12.6,
    "license": "LTX-2 Community",
    "joint_audio_video": True,
    "fit": "unverified",
    "workflow_text": "ltx25_t2v_i2v",
    "workflow_image": "ltx25_t2v_i2v",
    "workflow_references": "ltx25_msr",
    "workflow_keyframes": "ltx25_flf2v",
    "workflow_last_frame": "ltx25_flf2v",
    "workflow_audio": "ltx25_a2v",
    "workflow_foley": "ltx25_t2a",
    "workflow_control": "ltx25_v2v_ic_lora",
    "note": (
        "The text encoder and the DiT are sequenced. They are not on the card together. "
        "Activations and a LoRA on top of 11.78 GiB were not measured."
    ),
}

# Names a job must not select. Existing Video Buddy graphs stay on disk for the
# older CLI. This studio does not queue them.
REJECTED_VIDEO = (
    "ltx-2.3",
    "ltx2.3",
    "ltx23",
    "minimax-h3",
    "minimax_h3",
    "minimax h3",
    "fl2va",
    "ref2va",
    "h3",
    "h3-q3",
    "h3_q3",
)

IMAGES = {
    "flux3-klein": {
        "id": "flux3-klein",
        "label": "FLUX 3 Klein GGUF Q4_K_M",
        "files_gib": 8.27,
        "license": "FLUX Kommunity",
        "fit": "unverified",
        "role": "default stills",
    },
    "qwen-image": {
        "id": "qwen-image",
        "label": "Qwen-Image GGUF Q4_K_M",
        "files_gib": 10.42,
        "license": "Qwen research (non-commercial)",
        "fit": "unverified",
        "role": "alternate stills",
    },
    "qwen-image-edit": {
        "id": "qwen-image-edit",
        "label": "Qwen-Image-Edit-2511 GGUF Q3_K_M",
        "files_gib": 9.24,
        "license": "Apache-2.0",
        "fit": "unverified",
        "role": "picture edit",
        "note": "Encoder size was not checked in the build spec.",
    },
}

VOICES = {
    "chatterbox": {
        "id": "chatterbox",
        "label": "Chatterbox 23-lang",
        "files_gib": 2.98,
        "license": "MIT",
        "fit": "unverified",
        "default": True,
        "experimental": False,
    },
    "qwen3-tts": {
        "id": "qwen3-tts",
        "label": "Qwen3-TTS 1.7B VoiceDesign",
        "files_gib": 4.20,
        "license": "Apache-2.0",
        "fit": "unverified",
        "default": False,
        "experimental": False,
    },
    "drama3": {
        "id": "drama3",
        "label": "Fish Audio Drama 3 (audio.cpp, experimental)",
        "files_gib": 15.88,
        "license": "Fish research",
        "fit": "unverified",
        "default": False,
        "experimental": True,
        "env": "STUDIO_EXPERIMENTAL_DRAMA3",
    },
}

MUSIC = {
    "ace-step": {
        "id": "ace-step",
        "label": "ACE-Step 1.5 turbo",
        "files_gib": 8.24,
        "license": "MIT",
        "fit": "unverified",
        "default": True,
        "experimental": False,
    },
    "music3": {
        "id": "music3",
        "label": "MiniMax-Music 3 (audio.cpp Q4, experimental)",
        "files_gib": 8.67,
        "license": "Music3 Community",
        "fit": "unverified",
        "default": False,
        "experimental": True,
        "env": "STUDIO_EXPERIMENTAL_MUSIC3",
    },
}

SOUND = {
    "sfx": {
        "id": "stable-audio-open",
        "label": "Stable Audio Open 1.0",
        "files_gib": 4.52,
        "license": "Stability Community",
        "fit": "unverified",
    },
    "foley": {
        "id": "ltx-2.5-v2a",
        "label": "LTX-2.5 video-to-audio (same family as the video DiT, loaded alone)",
        "workflow": "ltx25_t2a",
        "fit": "unverified",
    },
}

QA_WEIGHTS = {
    "speech": {"id": "faster-whisper-large-v3-turbo", "files_gib": 1.51, "where": "CPU, or GPU only between renders", "fit": "unverified"},
    "identity": {"id": "qwen3-vl-4b-heretic-q4", "files_gib": 3.11, "where": "CPU under 20 GB, matching Video Buddy", "fit": "unverified"},
}


class ModelRejected(ValueError):
    pass


def reject_video_choice(name: str | None) -> None:
    """Raise when a caller asks for any video model other than LTX-2.5."""

    if name in (None, "", "ltx-2.5", "ltx25", "ltx2.5", "LTX-2.5"):
        return
    key = str(name).strip().lower().replace("_", "-")
    if key in REJECTED_VIDEO or key.startswith("h3") or "ltx-2.3" in key or "ltx23" in key:
        raise ModelRejected(
            f"{name} is not available. This studio renders video with LTX-2.5 Q3_K_S only."
        )
    if key not in {"ltx-2.5", "q3", "q3_k_s", "q3-k-s"}:
        raise ModelRejected(
            f"{name} is not a video model this studio loads. The only video model is LTX-2.5 Q3_K_S."
        )


def experimental_on(route: str) -> bool:
    table = {**VOICES, **MUSIC}
    row = table.get(route)
    if not row or not row.get("experimental"):
        return True
    return os.environ.get(str(row["env"]), "").strip() == "1"


def require_experimental(route: str) -> None:
    if route in VOICES or route in MUSIC:
        row = (VOICES | MUSIC)[route]
        if row.get("experimental") and not experimental_on(route):
            raise ModelRejected(
                f"{row['label']} is experimental and off. "
                f"Set {row['env']}=1 to opt in. It was not measured on a 16 GB card."
            )
        return
    raise ModelRejected(f"unknown route {route}")


def vram_budget() -> list[dict]:
    """One heavy resident at a time. Peaks are file sizes, not measured peaks."""

    return [
        {"stage": "video encode", "what": VIDEO["encoder"], "gib": VIDEO["encoder_gib"], "then": "offload before the DiT", "fit": "unverified"},
        {"stage": "video denoise", "what": f"{VIDEO['file']} ({VIDEO['advertised_gb']} GB advertised, {VIDEO['file_gib']} GiB file)", "gib": VIDEO["file_gib"], "then": "resident alone", "fit": "unverified"},
        {"stage": "video decode", "what": "LTX-2.5 video VAE + audio VAE", "gib": None, "then": "after the DiT is offloaded", "fit": "unverified"},
        {"stage": "stills", "what": IMAGES["flux3-klein"]["label"], "gib": IMAGES["flux3-klein"]["files_gib"], "then": "alone", "fit": "unverified"},
        {"stage": "stills alt", "what": IMAGES["qwen-image"]["label"], "gib": IMAGES["qwen-image"]["files_gib"], "then": "alone, non-commercial license", "fit": "unverified"},
        {"stage": "picture edit", "what": IMAGES["qwen-image-edit"]["label"], "gib": IMAGES["qwen-image-edit"]["files_gib"], "then": "alone", "fit": "unverified"},
        {"stage": "voice", "what": VOICES["chatterbox"]["label"], "gib": VOICES["chatterbox"]["files_gib"], "then": "alone, before audio-to-video", "fit": "unverified"},
        {"stage": "voice design", "what": VOICES["qwen3-tts"]["label"], "gib": VOICES["qwen3-tts"]["files_gib"], "then": "alone", "fit": "unverified"},
        {"stage": "music", "what": MUSIC["ace-step"]["label"], "gib": MUSIC["ace-step"]["files_gib"], "then": "alone", "fit": "unverified"},
        {"stage": "sfx", "what": SOUND["sfx"]["label"], "gib": SOUND["sfx"]["files_gib"], "then": "alone", "fit": "unverified"},
        {"stage": "speech gate", "what": QA_WEIGHTS["speech"]["id"], "gib": QA_WEIGHTS["speech"]["files_gib"], "then": QA_WEIGHTS["speech"]["where"], "fit": "unverified"},
        {"stage": "identity gate", "what": QA_WEIGHTS["identity"]["id"], "gib": QA_WEIGHTS["identity"]["files_gib"], "then": QA_WEIGHTS["identity"]["where"], "fit": "unverified"},
        {"stage": "experimental voice", "what": VOICES["drama3"]["label"], "gib": VOICES["drama3"]["files_gib"], "then": "opt-in only", "fit": "unverified"},
        {"stage": "experimental music", "what": MUSIC["music3"]["label"], "gib": MUSIC["music3"]["files_gib"], "then": "opt-in only", "fit": "unverified"},
    ]
