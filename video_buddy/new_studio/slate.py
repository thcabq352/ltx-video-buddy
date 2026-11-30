"""Slate films in Imagination Studio's project.json shape.

The file shape (Bible, Casting, Art Department, Locations, Lookbook, scenes
and shots) is Wasserman's, Apache-2.0, so a film written here still opens in
that Slate. The compile target is LTX-2.5. Coverage plans are the twelve
plans shipped with Slate, planning only.

Copyright 2026 Sam Wasserman. Credit and the NOTICE are in ``data/SLATE-NOTICE``.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path

from new_studio.compiler import SECTIONS, compile_shot

AUTO = "auto"


def new_id(prefix: str = "p") -> str:
    return f"{prefix}-{int(time.time() * 1000):x}-{uuid.uuid4().hex[:6]}"


def now() -> str:
    stamp = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(stamp)) + f".{int(stamp * 1000) % 1000:03d}Z"


def blank(name: str) -> dict:
    return {
        "id": new_id(),
        "name": name,
        "logline": "",
        "world": "",
        "defaults": {
            "aspectRatio": "16:9",
            "fps": 24,
            "durationSec": 8,
            "targetModel": "ltx-2.5",
            "preset": "sharp16",
            "brain": AUTO,
            "localEndpoint": "",
            "localModel": "",
            "renderTier": "sharp16",
        },
        "scenes": [],
        "characters": [],
        "artDept": [],
        "locations": [],
        "lookbook": [],
        "references": [],
        "mySetups": [],
        "music": [],
        "voices": [],
        "copilot": [],
        "createdAt": now(),
        "updatedAt": now(),
    }


class SlateStore:
    def __init__(self, home: Path):
        self.home = home
        self.root = home / "slate"
        self.root.mkdir(parents=True, exist_ok=True)

    def file_of(self, project_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", project_id):
            raise ValueError("bad project id")
        return self.root / project_id / "project.json"

    def write(self, data: dict) -> dict:
        path = self.file_of(data["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        data["updatedAt"] = now()
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return data

    def list(self) -> list[dict]:
        out = []
        for path in sorted(self.root.glob("*/project.json"), key=lambda item: item.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            scenes = [scene for scene in data.get("scenes") or [] if isinstance(scene, dict)]
            out.append({
                "id": data.get("id", path.parent.name),
                "name": data.get("name", ""),
                "logline": data.get("logline", ""),
                "updatedAt": data.get("updatedAt", ""),
                "sceneCount": len(scenes),
                "shotCount": sum(len(scene.get("shots") or []) for scene in scenes),
            })
        return out

    def create(self, body: dict) -> dict:
        given = body.get("project")
        if given is None:
            return self.write(blank((body.get("name") or "Untitled film").strip()))
        if not isinstance(given, dict) or not isinstance(given.get("scenes"), list):
            raise ValueError("this is not a Slate project.json")
        data = {**blank(given.get("name") or "Imported film"), **given}
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(data.get("id", ""))):
            data["id"] = new_id()
        if self.file_of(data["id"]).exists() or self.file_of(data["id"]).parent.exists():
            data["id"] = new_id()
        data.setdefault("defaults", {})["targetModel"] = "ltx-2.5"
        return self.write(data)

    def get(self, project_id: str) -> dict:
        path = self.file_of(project_id)
        if not path.is_file():
            raise FileNotFoundError(project_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("this film's project.json cannot be read as a film")
        return data

    def save(self, project_id: str, body: dict) -> dict:
        path = self.file_of(project_id)
        if not path.is_file():
            raise FileNotFoundError(project_id)
        if body.get("updatedAt"):
            kept = json.loads(path.read_text(encoding="utf-8")).get("updatedAt") or ""
            if str(body["updatedAt"]) < str(kept):
                raise RuntimeError("the film changed on the server since it was loaded")
        body["id"] = project_id
        defaults = body.setdefault("defaults", {})
        defaults["targetModel"] = "ltx-2.5"
        return {"updatedAt": self.write(body)["updatedAt"]}

    def remove(self, project_id: str) -> dict:
        path = self.file_of(project_id)
        if not path.is_file():
            raise FileNotFoundError(project_id)
        trash = self.home / "trash" / f"slate-{project_id}-{int(time.time())}"
        trash.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path.parent), str(trash))
        return {"trashed": trash.name}

    def compile(self, project_id: str, shot_id: str, chain: str | None = None) -> dict:
        project = self.get(project_id)
        shot = _find_shot(project, shot_id)
        return compile_shot(project, shot, chain=chain)

    def coverage(self) -> dict:
        path = Path(__file__).resolve().parent / "data" / "coverage-plans.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def apply_coverage(self, project_id: str, scene_id: str, plan_id: str) -> dict:
        project = self.get(project_id)
        plans = {plan["id"]: plan for plan in self.coverage()["plans"]}
        if plan_id not in plans:
            raise ValueError(f"no coverage plan {plan_id}")
        scene = next((item for item in project.get("scenes") or [] if item.get("id") == scene_id), None)
        if scene is None:
            raise FileNotFoundError(scene_id)
        for shot in plans[plan_id].get("shots") or []:
            scene.setdefault("shots", []).append(_shot_from_coverage(shot))
        self.write(project)
        return project


def _find_shot(project: dict, shot_id: str) -> dict:
    for scene in project.get("scenes") or []:
        for shot in scene.get("shots") or []:
            if shot.get("id") == shot_id:
                return shot
    raise FileNotFoundError(shot_id)


def _shot_from_coverage(shot: dict) -> dict:
    text = shot.get("prompt") or shot.get("promptGuidance") or shot.get("intent") or ""
    return {
        "id": new_id("shot"),
        "name": shot.get("name") or shot.get("slot") or shot.get("label") or "Shot",
        "prompt": text,
        "sections": {name: "" for name in SECTIONS} | {
            "subject": text,
            "camera": " ".join(bit for bit in (shot.get("size"), shot.get("angle"), shot.get("movement")) if bit),
        },
        "spec": {"durationSec": shot.get("durationSec") or 8, "aspectRatio": "16:9", "fps": 24, "preset": "sharp16"},
        "tf": {"start": "text", "lines": [], "cues": []},
        "beatSheet": [],
        "takes": [],
        "createdAt": now(),
        "updatedAt": now(),
    }


def first_ad_from_logline(logline: str, name: str = "Untitled film") -> dict:
    """A film a person can edit when no signed-in CLI is answering.

    The six sections are filled from the logline. This is a planning skeleton,
    not a claim that a 4B model wrote it.
    """

    film = blank(name)
    film["logline"] = logline.strip()
    scene_id = new_id("scene")
    line = logline.strip() or "A person crosses a quiet room."
    film["scenes"] = [{
        "id": scene_id,
        "name": "Scene 1",
        "synopsis": line,
        "shots": [{
            "id": new_id("shot"),
            "name": "Shot 01",
            "prompt": line,
            "sections": {
                "subject": line,
                "composition": "Medium shot, subject placed on the left third.",
                "lighting": "Soft practical light, one direction, readable faces.",
                "camera": "Locked camera, slight push only if the action needs it.",
                "style": "Grounded contemporary, natural colour.",
                "mood": "The mood of the logline, held through the shot.",
            },
            "spec": {"durationSec": 8, "aspectRatio": "16:9", "fps": 24, "preset": "sharp16"},
            "tf": {"start": "text", "lines": [], "cues": [], "seed": 42},
            "beatSheet": [{"text": line}],
            "takes": [],
            "createdAt": now(),
            "updatedAt": now(),
        }],
    }]
    return film
