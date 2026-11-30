"""Imagination Studio HTTP contract on port 7870, served with the local UI.

Routes the Hermes plugin and ``studio-mcp.py`` call are here: ``/api/state``,
``/api/jobs``, voice and music takes, library, memory, sound state, and Slate.
"""

from __future__ import annotations

import os
from pathlib import Path

from new_studio.models import ModelRejected
from new_studio.service import Studio, new_timeline
from new_studio.sharp import SharpSpecError

_studio: Studio | None = None


def get_studio() -> Studio:
    global _studio
    if _studio is None:
        _studio = Studio()
    return _studio


def create_app(studio: Studio | None = None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="New Video Buddy", version="1.0.0")
    app.state.studio = studio or get_studio()
    static = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    def current() -> Studio:
        return app.state.studio

    def fail(exc: Exception) -> HTTPException:
        code = 404 if isinstance(exc, (KeyError, FileNotFoundError)) else 400
        detail = str(exc) or "not found"
        return HTTPException(code, detail)

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (static / "index.html").read_text(encoding="utf-8")

    @app.get("/api/state")
    def api_state():
        return current().state()

    @app.get("/api/sound/state")
    def sound_state():
        state = current().state()
        return {"voices": state["voices"], "music": state["music"], "sfx": "stable-audio-open", "foley": "ltx-2.5 video-to-audio"}

    @app.post("/api/jobs")
    def post_job(body: dict):
        try:
            return current().enqueue(body.get("kind") or "", body.get("title") or "", body.get("params") or {})
        except (ModelRejected, SharpSpecError, ValueError) as exc:
            raise fail(exc) from exc

    @app.get("/api/jobs")
    def list_jobs():
        return current().list_jobs()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        try:
            return current().get_job(job_id)
        except KeyError as exc:
            raise fail(exc) from exc

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        try:
            return current().cancel(job_id)
        except KeyError as exc:
            raise fail(exc) from exc

    @app.post("/api/voice/takes")
    def voice_take(body: dict):
        try:
            return current().enqueue("voice", body.get("title") or "voice", body)
        except (ModelRejected, ValueError) as exc:
            raise fail(exc) from exc

    @app.post("/api/music/takes")
    def music_take(body: dict):
        try:
            return current().enqueue("music", body.get("title") or "song", body)
        except (ModelRejected, ValueError) as exc:
            raise fail(exc) from exc

    @app.post("/api/music/soundtrack")
    def soundtrack(body: dict):
        params = {"clips": [{"path": body.get("video"), "duration": 8}], "song": body.get("take")}
        return current().enqueue("export", "soundtrack", params)

    @app.post("/api/music/beats")
    def beats(body: dict):
        return {"path": body.get("path"), "bpm": None, "beats": [], "note": "No beat tracker ran. Pass beats into a rough cut when you have them."}

    @app.get("/api/library")
    def library():
        return current().library()

    @app.get("/api/library/search")
    def library_search(q: str = ""):
        return current().search_library(q)

    @app.get("/api/memory")
    def memory():
        return current().guard.state(current().list_jobs())

    @app.post("/api/memory/release")
    def memory_release(body: dict | None = None):
        body = body or {}
        names = body.get("modules")
        if names is not None and (not isinstance(names, list) or not all(isinstance(n, str) for n in names)):
            raise HTTPException(400, "modules is a list of names: voice, music, comfy, bolt")
        running = {job["kind"] for job in current().list_jobs() if job["status"] == "running"}
        keep = set()
        if running & {"video", "studio", "long", "scout", "edit", "sfx", "foley"}:
            keep.add("comfy")
        if "voice" in running:
            keep.add("voice")
        if "music" in running:
            keep.add("music")
        if "story" in running:
            keep.add("bolt")
        done = current().guard.release_idle(str(body.get("why") or "asked through /api/memory/release")[:200], keep, names)
        return {"released": done, **current().guard.state(current().list_jobs())}

    @app.post("/api/qa")
    def post_qa(body: dict):
        try:
            return current().enqueue("qa", "qa", body)
        except (ModelRejected, ValueError) as exc:
            raise fail(exc) from exc

    @app.post("/api/motion/jobs")
    def motion(body: dict):
        try:
            return current().enqueue("previs", body.get("title") or "previs", body)
        except (ModelRejected, ValueError) as exc:
            raise fail(exc) from exc

    @app.post("/api/motion/jobs/{job_id}/cancel")
    def motion_cancel(job_id: str):
        return cancel_job(job_id)

    @app.get("/api/probe")
    def probe(path: str):
        file = Path(path)
        if not file.is_file():
            raise HTTPException(404, "no such file")
        return {"path": path, "duration": None, "bytes": file.stat().st_size}

    @app.get("/api/projects")
    def projects():
        return list(current().timelines.values())

    @app.post("/api/projects")
    def new_project(body: dict):
        row = new_timeline(body.get("name") or "Timeline")
        current().timelines[row["id"]] = row
        return row

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str):
        if project_id not in current().timelines:
            raise HTTPException(404, "no such timeline")
        return current().timelines[project_id]

    @app.put("/api/projects/{project_id}")
    def put_project(project_id: str, body: dict):
        if project_id not in current().timelines and body.get("id") != project_id:
            raise HTTPException(404, "no such timeline")
        body["id"] = project_id
        current().timelines[project_id] = body
        return body

    @app.post("/api/roughcut")
    def roughcut(body: dict):
        params = {"clips": body.get("clips") or [], "beats": body.get("beats"), "film": body.get("film")}
        if body.get("film") and not params["clips"]:
            try:
                film = current().slate.get(body["film"])
            except (FileNotFoundError, ValueError) as exc:
                raise fail(exc) from exc
            params["clips"] = [
                {"path": shot.get("name") or shot.get("id"), "duration": (shot.get("spec") or {}).get("durationSec") or 8, "name": shot.get("name")}
                for scene in film.get("scenes") or []
                for shot in scene.get("shots") or []
            ]
        return current().enqueue("roughcut", body.get("title") or "rough cut", params)

    @app.get("/api/roughcut/{project_id}")
    def roughcut_status(project_id: str):
        try:
            job = current().get_job(project_id)
        except KeyError as exc:
            raise fail(exc) from exc
        return {"project": project_id, "title": job["title"], "stage": job["status"], "error": job["error"], "job": job["id"], "files": job["outputs"]}

    @app.get("/api/slate/projects")
    def slate_list():
        return current().slate.list()

    @app.post("/api/slate/projects")
    def slate_create(body: dict):
        try:
            return current().slate.create(body)
        except ValueError as exc:
            raise fail(exc) from exc

    @app.get("/api/slate/projects/{project_id}")
    def slate_get(project_id: str):
        try:
            return current().slate.get(project_id)
        except (FileNotFoundError, ValueError) as exc:
            raise fail(exc) from exc

    @app.put("/api/slate/projects/{project_id}")
    def slate_put(project_id: str, body: dict):
        try:
            return current().slate.save(project_id, body)
        except FileNotFoundError as exc:
            raise fail(exc) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/slate/projects/{project_id}")
    def slate_delete(project_id: str):
        try:
            return current().slate.remove(project_id)
        except (FileNotFoundError, ValueError) as exc:
            raise fail(exc) from exc

    @app.get("/api/slate/coverage")
    def coverage():
        return current().slate.coverage()

    @app.post("/api/slate/coverage")
    def apply_coverage(body: dict):
        try:
            return current().slate.apply_coverage(body["projectId"], body["sceneId"], body["planId"])
        except (FileNotFoundError, ValueError, KeyError) as exc:
            raise fail(exc) from exc

    @app.post("/api/slate/compile")
    def compile_shot(body: dict):
        try:
            return current().slate.compile(body.get("projectId") or "", body.get("shotId") or "", body.get("chain"))
        except (FileNotFoundError, ValueError, SharpSpecError) as exc:
            raise fail(exc) from exc

    @app.post("/api/slate/direct")
    def direct(body: dict):
        return current().enqueue("story", body.get("name") or "Film", {"logline": body.get("logline") or ""})

    @app.get("/api/lora")
    def lora_list():
        return {"groups": current().loras.groups(), "loras": current().loras.list()}

    @app.post("/api/lora")
    def lora_add(body: dict):
        try:
            return current().loras.add(body)
        except ValueError as exc:
            raise fail(exc) from exc

    @app.post("/api/lora/stack")
    def lora_stack(body: dict):
        try:
            return {"stack": current().loras.stack(list(body.get("ids") or []))}
        except ValueError as exc:
            raise fail(exc) from exc

    @app.get("/files/{path:path}")
    def files(path: str):
        try:
            target = current().inside(path)
        except ValueError as exc:
            raise fail(exc) from exc
        if not target.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(target)

    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("STUDIO_HOST", "127.0.0.1")
    port = int(os.environ.get("STUDIO_PORT", "7870"))
    uvicorn.run(create_app(), host=host, port=port)
