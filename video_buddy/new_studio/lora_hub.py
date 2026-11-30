"""LoRA hub for the models this studio loads.

Groups are LTX-2.5, FLUX Klein, and Qwen-Image. A stack is at most four.
sha256 is checked when the file is on disk. Training a video LoRA on 16 GB
is unverified. Flux LoRA training stays on Video Buddy's existing ``lora`` command.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GROUPS = {
    "ltx-2.5": {
        "label": "LTX-2.5 Q3_K_S",
        "base": "LTX-2.5-Distilled-Q3_K_S.gguf",
        "max_stack": 4,
        "training": "unverified on 16 GB",
    },
    "flux-klein": {
        "label": "FLUX 3 Klein",
        "base": "flux-3-image-klein-Q4_K_M.gguf",
        "max_stack": 4,
        "training": "Video Buddy Flux LoRA path (ai-toolkit, rank 16) is the existing trainer. Klein 3 training on 16 GB is unverified.",
    },
    "qwen-image": {
        "label": "Qwen-Image",
        "base": "qwen-image-Q4_K_M.gguf",
        "max_stack": 4,
        "training": "unverified on 16 GB",
    },
}


class LoraError(ValueError):
    pass


class LoraHub:
    def __init__(self, home: Path):
        self.path = home / "loras" / "hub.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.is_file():
            self._write({"loras": []})

    def _read(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def groups(self) -> dict:
        return GROUPS

    def list(self) -> list[dict]:
        return list(self._read().get("loras") or [])

    def add(self, body: dict) -> dict:
        group = body.get("group")
        if group not in GROUPS:
            raise LoraError(f"group must be one of {', '.join(GROUPS)}")
        name = " ".join(str(body.get("name") or "").split())
        if not name:
            raise LoraError("a LoRA needs a name")
        strength = float(body.get("strength") if body.get("strength") not in (None, "") else 1.0)
        if not 0 < strength <= 2:
            raise LoraError("strength is between 0 and 2")
        row = {
            "id": _slug(name),
            "name": name,
            "group": group,
            "trigger": str(body.get("trigger") or ""),
            "strength": strength,
            "file": str(body.get("file") or ""),
            "sha256": None,
            "note": str(body.get("note") or ""),
        }
        if row["file"]:
            path = Path(row["file"])
            if path.is_file():
                digest = _sha256(path)
                given = (body.get("sha256") or "").strip().lower()
                if given and given != digest:
                    raise LoraError("sha256 does not match the file")
                row["sha256"] = digest
            elif body.get("sha256"):
                row["sha256"] = str(body["sha256"]).lower()
        data = self._read()
        data["loras"] = [one for one in data["loras"] if one["id"] != row["id"]]
        data["loras"].append(row)
        self._write(data)
        return row

    def stack(self, ids: list[str]) -> list[dict]:
        if len(ids) > 4:
            raise LoraError("a clip takes at most 4 LoRAs")
        known = {row["id"]: row for row in self.list()}
        picked = []
        groups = set()
        for one in ids:
            if one not in known:
                raise LoraError(f"no LoRA {one}")
            row = known[one]
            groups.add(row["group"])
            picked.append({"id": row["id"], "strength": row["strength"], "trigger": row["trigger"], "group": row["group"]})
        if len(groups) > 1:
            raise LoraError("a stack stays on one group. LTX-2.5, Klein, and Qwen-Image do not load together.")
        return picked


def _slug(name: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-")
    return cleaned or "lora"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
