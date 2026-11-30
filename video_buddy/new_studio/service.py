"""One queue, the six engines, and the files the HTTP API serves."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

from new_studio import edit, previs, qa
from new_studio.engines import need_mb, plan_for
from new_studio.lora_hub import LoraHub
from new_studio.memory_guard import MemoryGuard
from new_studio.models import IMAGES, MUSIC, VIDEO, VOICES, experimental_on, vram_budget
from new_studio.paths import ensure_home
from new_studio.sharp import PRESETS, SHARP16
from new_studio.slate import SlateStore, first_ad_from_logline, new_id

CPU_KINDS = {"previs", "export", "roughcut", "qa", "story", "graphics"}


class Studio:
    def __init__(self, home: Path | None = None, *, sync: bool | None = None, execute: str | None = None):
        self.home = ensure_home(home)
        self.sync = _flag("STUDIO_SYNC", "0") if sync is None else sync
        self.execute = (execute or os.environ.get("STUDIO_EXECUTE") or "comfy").strip().lower()
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.guard = MemoryGuard(release_hook=self._release_module)
        self.slate = SlateStore(self.home)
        self.loras = LoraHub(self.home)
        self.timelines: dict[str, dict] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def state(self) -> dict:
        import sys

        return {
            "version": "1.0.0",
            "engine": "new-video-buddy",
            "video_model": {k: VIDEO[k] for k in ("id", "quant", "file", "file_gib", "advertised_gb", "license", "joint_audio_video", "fit")},
            "presets": {key: {"label": row["label"], "width": row["width"], "height": row["height"]} for key, row in PRESETS.items()},
            "sharp16": SHARP16,
            "qualities": {"q3": "LTX-2.5 distilled Q3_K_S, joint audio and video"},
            "lengths": {"frame_law": "8n+1", "min": 9, "max": 193, "dialogue_max_s": 6.5},
            "image_models": list(IMAGES),
            "voices": {key: {"label": row["label"], "experimental": row["experimental"], "enabled": experimental_on(key)} for key, row in VOICES.items()},
            "music": {key: {"label": row["label"], "experimental": row["experimental"], "enabled": experimental_on(key)} for key, row in MUSIC.items()},
            "turbo": False,
            "capabilities": {
                "story": True,
                "image": True,
                "video": True,
                "previs": True,
                "sound": True,
                "edit": True,
                "slate": True,
                "qa": True,
                "lora_hub": True,
                "memory_guard": True,
                "one_video_model": "ltx-2.5",
            },
            "platform": sys.platform,
            "platform_label": "Windows" if sys.platform == "win32" else sys.platform,
            "home": str(self.home),
            "experimental": {"music3": experimental_on("music3"), "drama3": experimental_on("drama3")},
            "vram_budget": vram_budget(),
            "fit_note": "File sizes only. Not measured on an RTX 5060 Ti in this environment.",
        }

    def enqueue(self, kind: str, title: str, params: dict | None = None) -> dict:
        params = dict(params or {})
        plan = plan_for(kind, params)
        job = {
            "id": "job-" + uuid.uuid4().hex[:12],
            "kind": kind,
            "title": title or kind,
            "status": "queued",
            "params": params,
            "plan": plan,
            "outputs": [],
            "error": "",
            "log": "",
            "progress": None,
            "created": time.time(),
            "executed": False,
            "fit": "unverified",
        }
        try:
            if self.execute == "record" or os.environ.get("STUDIO_MEMORY_GUARD") == "off":
                # A recorded plan does not load weights. The heavy-model lock still applies.
                keep = set()
                others = [name for name in self.guard.resident_heavy() if name not in keep]
                if others:
                    raise RuntimeError("One heavy model at a time. Unload the resident module before another plan.")
                job["log"] += "[studio] memory: plan only, weights not loaded, RAM fit not applied\n"
            else:
                job["log"] += self.guard.admit(job, need_mb(kind, params), wait_s=0 if self.sync else None)
        except RuntimeError as exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            self._store(job)
            return job
        hot = self.guard.too_hot()
        if hot and "stop" in hot:
            job["status"] = "failed"
            job["error"] = hot
            self._store(job)
            return job
        if hot:
            job["log"] += f"[studio] heat: {hot}. The job waits for a cooler card before a real render.\n"
        self._store(job)
        if self.sync:
            self._run(job)
        else:
            self._ensure_thread()
        return job

    def list_jobs(self) -> list[dict]:
        return sorted(self.jobs.values(), key=lambda job: job["created"], reverse=True)

    def get_job(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return self.jobs[job_id]

    def cancel(self, job_id: str) -> dict:
        job = self.get_job(job_id)
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        job["status"] = "cancelled"
        job["log"] += "[studio] cancelled\n"
        self._store(job)
        return job

    def library(self) -> list[dict]:
        index = self.home / "library" / "index.json"
        if not index.is_file():
            return []
        return json.loads(index.read_text(encoding="utf-8"))

    def search_library(self, query: str) -> dict:
        needle = query.lower().strip()
        items = []
        for row in self.library():
            blob = " ".join(str(row.get(key) or "") for key in ("caption", "title", "path", "kind")).lower()
            if needle and needle not in blob:
                continue
            items.append({**row, "score": 1.0 if needle else 0.0})
        return {"items": items, "query": query}

    def _run(self, job: dict) -> None:
        if job["status"] == "cancelled":
            return
        job["status"] = "running"
        kind = job["kind"]
        module = next((name for name in ("voice", "music", "comfy", "bolt") if any(p.get("module") == name for p in job["plan"].get("passes") or [])), None)
        if module:
            self.guard.mark(module, True, held_mb=need_mb(kind, job["params"]), busy=True)
        try:
            if job["status"] == "cancelled":
                return
            outputs = self._perform(job)
            if job["status"] == "cancelled":
                return
            job["outputs"] = outputs
            job["status"] = "done"
            self._index(job)
        except Exception as exc:  # noqa: BLE001 - a failed job is a result, not a dead queue
            job["status"] = "failed"
            job["error"] = str(exc)
            job["log"] += f"[studio] {exc}\n"
        finally:
            if module:
                self.guard.mark(module, False)
            self._store(job)

    def _perform(self, job: dict) -> list[dict]:
        kind = job["kind"]
        plan_path = self.home / "renders" / f"{job['id']}.plan.json"
        plan_path.write_text(json.dumps(job["plan"], indent=2), encoding="utf-8")
        if kind == "previs":
            pack_dir = self.home / "previs" / job["id"]
            pack = previs.build_pack(str(job["plan"].get("source") or ""), float(job["plan"]["start"]), float(job["plan"]["end"]), pack_dir)
            return [{"path": str(pack_dir / "pack.json"), "kind": "previs", "pack": pack}]
        if kind in {"export", "roughcut"}:
            cut = edit.rough_cut(job["title"], job["params"].get("clips") or [], job["params"].get("beats"))
            folder = self.home / "exports" / job["id"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "cut.edl").write_text(cut["edl"], encoding="utf-8")
            (folder / "cut.fcpxml").write_text(cut["fcpxml"], encoding="utf-8")
            return [{"path": str(folder / "cut.fcpxml"), "kind": "fcpxml"}, {"path": str(folder / "cut.edl"), "kind": "edl", "duck": cut["duck"]}]
        if kind == "qa":
            return [self._qa(job)]
        if kind == "story":
            film = first_ad_from_logline(job["params"].get("logline") or job["title"], job["title"] or "Untitled film")
            self.slate.write(film)
            return [{"path": str(self.slate.file_of(film["id"])), "kind": "slate", "film": film["id"]}]
        if kind == "graphics":
            return [self._title(job)]
        if self.execute == "comfy" and kind not in CPU_KINDS:
            return self._comfy(job, plan_path)
        job["executed"] = False
        job["log"] += (
            "[studio] plan recorded. ComfyUI was not asked to load weights "
            f"(STUDIO_EXECUTE={self.execute}). Fit on a 16 GB card is unverified.\n"
        )
        return [{"path": str(plan_path), "kind": "plan", "executed": False, "fit": "unverified"}]

    def _comfy(self, job: dict, plan_path: Path) -> list[dict]:
        from master_agent.comfy.client import ComfyClient

        client = ComfyClient()
        if not client.is_up():
            job["executed"] = False
            job["log"] += "[studio] ComfyUI is not reachable. The plan is saved. No weights were loaded.\n"
            return [{"path": str(plan_path), "kind": "plan", "executed": False, "fit": "unverified", "comfy": "down"}]
        from master_agent.comfy.cli_run import prepare_run

        workflow = job["plan"].get("workflow")
        if not workflow:
            job["executed"] = False
            job["log"] += (
                "[studio] This plan has no LTX-2.5 graph id (a still, a voice, or a song). "
                "Weights were not loaded through the video graph.\n"
            )
            return [{"path": str(plan_path), "kind": "plan", "executed": False, "fit": "unverified"}]
        prepared = prepare_run(
            "generate",
            variant=workflow,
            prompt=job["plan"].get("prompt") or job["params"].get("prompt") or "",
            width=job["plan"].get("width"),
            height=job["plan"].get("height"),
            frames=job["plan"].get("frames"),
            seed=job["plan"].get("seed"),
        )
        prompt_id = client.queue_prompt(prepared)
        job["executed"] = True
        job["log"] += f"[studio] queued on ComfyUI as {prompt_id} with {workflow}. Speed was not measured here.\n"
        return [{"path": str(plan_path), "kind": "comfy", "prompt_id": prompt_id, "workflow": workflow, "fit": "unverified"}]

    def _qa(self, job: dict) -> dict:
        raw = job["params"].get("path") or ""
        clip = Path(raw)
        if not clip.is_file():
            result = qa.not_run("no clip at that path, so the gate did not run")
            return {"kind": "qa", "result": result}
        picture = self.home / "qa" / f"{job['id']}.jpg"
        try:
            result = qa.check(clip, job["params"].get("prompt") or "", picture, {})
        except Exception as exc:  # noqa: BLE001
            result = qa.not_run(str(exc))
        takes = result.get("takes") if isinstance(result, dict) else None
        result = {**result, "max_takes": 2} if isinstance(result, dict) else result
        if takes is not None:
            result["takes"] = takes[:2]
        return {"kind": "qa", "path": str(picture), "result": result}

    def _title(self, job: dict) -> dict:
        title = str(job["plan"].get("title") or "Title")
        dest = self.home / "renders" / f"{job['id']}-title.txt"
        dest.write_text(title, encoding="utf-8")
        return {"path": str(dest), "kind": "title", "title": title}

    def _index(self, job: dict) -> None:
        index = self.home / "library" / "index.json"
        rows = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []
        for output in job["outputs"]:
            rows.insert(0, {
                "path": output.get("path"),
                "kind": output.get("kind") or job["kind"],
                "title": job["title"],
                "caption": job["plan"].get("prompt") or job["title"],
                "job": job["id"],
            })
        index.write_text(json.dumps(rows[:500], indent=2), encoding="utf-8")

    def _store(self, job: dict) -> None:
        with self.lock:
            self.jobs[job["id"]] = job
            path = self.home / "jobs" / f"{job['id']}.json"
            path.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")

    def _release_module(self, name: str) -> None:
        if name != "comfy":
            return
        try:
            from master_agent.comfy.client import ComfyClient

            ComfyClient().free_memory()
        except Exception:
            return

    def _ensure_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="new-studio-queue", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            nxt = next((job for job in self.list_jobs() if job["status"] == "queued"), None)
            if nxt is None:
                time.sleep(0.05)
                continue
            self._run(nxt)

    def inside(self, relative: str) -> Path:
        root = self.home.resolve()
        path = (root / relative).resolve()
        if root != path and root not in path.parents:
            raise ValueError("path is outside the studio folder")
        return path


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip() == "1"


def new_timeline(name: str) -> dict:
    return {"id": new_id("tl"), "name": name, "timeline": [], "created": time.time()}
