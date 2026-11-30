"""MCP stdio server with Imagination Studio's tool names.

The tools call the studio HTTP API, the same way ``mcp/studio-mcp.py`` does.
``queue_clip`` always asks for LTX-2.5. Drama 3 and Music 3 are not the default
voice or song. Set ``STUDIO_URL`` (default http://127.0.0.1:7870).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

VERSION = "2024-11-05"
SERVER = {"name": "new-video-buddy", "version": "1.0.0"}

TOOLS = [
    {"name": "studio_state", "description": "What this studio offers. Video is LTX-2.5 Q3_K_S only."},
    {"name": "list_library", "description": "Clips and stills in the library, newest first."},
    {"name": "search_library", "description": "Search the library by caption."},
    {"name": "queue_still", "description": "Queue a still. Default model is FLUX 3 Klein GGUF."},
    {"name": "queue_clip", "description": "Queue an LTX-2.5 clip with sound. Spoken lines are Chatterbox, then audio-to-video."},
    {"name": "queue_voice", "description": "Queue a spoken line. Chatterbox is the default. Drama 3 is experimental."},
    {"name": "queue_song", "description": "Queue a song. ACE-Step 1.5 is the default. Music 3 is experimental."},
    {"name": "queue_edit", "description": "Queue a picture edit on Qwen-Image-Edit."},
    {"name": "queue_long", "description": "Queue a long take as an LTX-2.5 last-frame chain."},
    {"name": "queue_sound", "description": "Queue a sound effect or LTX-2.5 foley."},
    {"name": "queue_soundtrack", "description": "Lay a song under a clip."},
    {"name": "music_beats", "description": "Ask for beats. This build does not measure them."},
    {"name": "rough_cut", "description": "Cut clips and write FCPXML and EDL."},
    {"name": "check_clip", "description": "Run the Sharp Spec QA gate."},
    {"name": "motion_previs", "description": "Build a motion previs pack for LTX-2.5 IC-LoRA."},
    {"name": "memory_status", "description": "Memory guard: headroom, modules, other programs."},
    {"name": "release_memory", "description": "Unload idle modules: voice, music, comfy, bolt."},
    {"name": "cancel_job", "description": "Cancel a queued or running job."},
    {"name": "list_projects", "description": "Editor timelines."},
    {"name": "add_to_timeline", "description": "Append a clip path to a timeline."},
    {"name": "export_timeline", "description": "Export a timeline to FCPXML and EDL."},
    {"name": "job_status", "description": "One job."},
    {"name": "wait_for_jobs", "description": "Poll jobs until they finish or the wait ends."},
    {"name": "list_jobs", "description": "The queue, newest first."},
    {"name": "slate_films", "description": "Slate films."},
    {"name": "slate_film", "description": "One Slate film."},
    {"name": "slate_new_film", "description": "Make a Slate film."},
    {"name": "slate_add_scene", "description": "Add a scene."},
    {"name": "slate_add_shot", "description": "Add a shot."},
    {"name": "slate_render_shot", "description": "Compile a shot and queue an LTX-2.5 clip."},
    {"name": "direct_film", "description": "First AD skeleton from a logline, saved as a Slate film."},
]


class StudioError(RuntimeError):
    pass


def studio_url() -> str:
    return os.environ.get("STUDIO_URL", "http://127.0.0.1:7870").rstrip("/")


def http_call(method: str, path: str, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        studio_url() + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read()
            return json.loads(raw.decode() or "null")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise StudioError(f"({exc.code}) {detail}") from exc


def run_tool(name: str, args: dict, call=http_call):
    args = args or {}
    if name == "studio_state":
        return call("GET", "/api/state")
    if name == "list_library":
        return call("GET", "/api/library")[: int(args.get("limit") or 50)]
    if name == "search_library":
        return call("GET", "/api/library/search?" + urllib.parse.urlencode({"q": args.get("query") or ""}))["items"]
    if name == "queue_still":
        params = {k: args[k] for k in ("prompt", "count", "preset", "width", "height", "seed", "image_model") if args.get(k) not in (None, "")}
        params.setdefault("image_model", "flux3-klein")
        return call("POST", "/api/jobs", {"kind": "scout", "title": "agent: still", "params": params})
    if name == "queue_clip":
        params = {k: args[k] for k in ("prompt", "preset", "seconds", "seed", "lines") if args.get(k) not in (None, "")}
        params["model"] = "ltx-2.5"
        if args.get("references"):
            params["references"] = args["references"] if isinstance(args["references"], list) else [args["references"]]
        if args.get("first_frame"):
            params["image"] = args["first_frame"]
        kind = "studio" if args.get("image_prompt") else "video"
        if args.get("image_prompt"):
            params["prompt"] = args["image_prompt"]
        return call("POST", "/api/jobs", {"kind": kind, "title": args.get("title") or "agent: clip", "params": params})
    if name == "queue_voice":
        body = {k: args[k] for k in ("text", "seed", "title", "engine") if args.get(k) not in (None, "")}
        body.setdefault("engine", "chatterbox")
        return call("POST", "/api/voice/takes", body)
    if name == "queue_song":
        body = {k: args[k] for k in ("caption", "lyrics", "seconds", "seed", "title", "engine") if args.get(k) not in (None, "")}
        body.setdefault("engine", "ace-step")
        return call("POST", "/api/music/takes", body)
    if name == "queue_edit":
        params = {k: args[k] for k in ("image", "prompt", "seed") if args.get(k) not in (None, "")}
        return call("POST", "/api/jobs", {"kind": "edit", "title": "agent: edit", "params": params})
    if name == "queue_long":
        params = {k: args[k] for k in ("prompt", "total_seconds", "seed") if args.get(k) not in (None, "")}
        params["model"] = "ltx-2.5"
        return call("POST", "/api/jobs", {"kind": "long", "title": "agent: long take", "params": params})
    if name == "queue_sound":
        kind = args.get("kind")
        if kind not in ("sfx", "foley"):
            raise StudioError("kind is sfx or foley")
        return call("POST", "/api/jobs", {"kind": kind, "title": args.get("title") or kind, "params": args})
    if name == "queue_soundtrack":
        return call("POST", "/api/music/soundtrack", {"take": args.get("song"), "video": args.get("video")})
    if name == "music_beats":
        return call("POST", "/api/music/beats", {"path": args.get("path")})
    if name == "rough_cut":
        return call("POST", "/api/roughcut", {k: args[k] for k in ("film", "clips", "beats", "title") if k in args})
    if name == "check_clip":
        return call("POST", "/api/qa", {"path": args.get("path"), "prompt": args.get("prompt") or ""})
    if name == "motion_previs":
        return call("POST", "/api/motion/jobs", {"source": args.get("clip"), "start": args.get("start") or 0, "end": args.get("end") or 5, "title": args.get("title")})
    if name == "memory_status":
        return call("GET", "/api/memory")
    if name == "release_memory":
        body = {"why": "an agent asked (release_memory)"}
        if args.get("modules"):
            body["modules"] = list(args["modules"])
        return call("POST", "/api/memory/release", body)
    if name == "cancel_job":
        return call("POST", f"/api/jobs/{urllib.parse.quote(str(args['id']), safe='')}/cancel")
    if name == "list_projects":
        return call("GET", "/api/projects")
    if name == "add_to_timeline":
        project = _project(call, args.get("project"))
        project.setdefault("timeline", []).append({"path": args.get("path"), "duration": args.get("duration") or 5})
        return call("PUT", "/api/projects/" + urllib.parse.quote(project["id"], safe=""), project)
    if name == "export_timeline":
        project = _project(call, args.get("project"))
        return call("POST", "/api/jobs", {"kind": "export", "title": "Export", "params": {"clips": project.get("timeline") or []}})
    if name == "job_status":
        return call("GET", "/api/jobs/" + urllib.parse.quote(str(args["id"]), safe=""))
    if name == "wait_for_jobs":
        ids = args.get("ids") if isinstance(args.get("ids"), list) else [args.get("ids")]
        return [call("GET", "/api/jobs/" + urllib.parse.quote(str(one), safe="")) for one in ids if one]
    if name == "list_jobs":
        return call("GET", "/api/jobs")
    if name == "slate_films":
        return call("GET", "/api/slate/projects")
    if name == "slate_film":
        return call("GET", "/api/slate/projects/" + urllib.parse.quote(str(args["film"]), safe=""))
    if name == "slate_new_film":
        made = call("POST", "/api/slate/projects", {"name": args.get("name") or "Film"})
        if args.get("logline"):
            made["logline"] = args["logline"]
            call("PUT", "/api/slate/projects/" + urllib.parse.quote(made["id"], safe=""), made)
        return {"film": made["id"], "name": made.get("name")}
    if name == "slate_add_scene":
        film = call("GET", "/api/slate/projects/" + urllib.parse.quote(str(args["film"]), safe=""))
        scene = {"id": "scene-" + str(len(film.get("scenes") or []) + 1), "name": args.get("name") or "Scene", "synopsis": args.get("synopsis") or "", "shots": []}
        film.setdefault("scenes", []).append(scene)
        call("PUT", "/api/slate/projects/" + urllib.parse.quote(film["id"], safe=""), film)
        return {"film": film["id"], "scene": scene["id"]}
    if name == "slate_add_shot":
        film = call("GET", "/api/slate/projects/" + urllib.parse.quote(str(args["film"]), safe=""))
        scene = next(item for item in film.get("scenes") or [] if item.get("id") == args.get("scene") or item.get("name") == args.get("scene"))
        shot = {
            "id": "shot-" + str(len(scene.get("shots") or []) + 1),
            "name": args.get("name") or "Shot",
            "prompt": args.get("prompt") or "",
            "sections": {"subject": args.get("prompt") or ""},
            "spec": {"durationSec": args.get("seconds") or 8, "preset": "sharp16", "fps": 24},
            "tf": {"lines": args.get("lines") or []},
            "takes": [],
        }
        scene.setdefault("shots", []).append(shot)
        call("PUT", "/api/slate/projects/" + urllib.parse.quote(film["id"], safe=""), film)
        return {"film": film["id"], "shot": shot["id"]}
    if name == "slate_render_shot":
        compiled = call("POST", "/api/slate/compile", {"projectId": args.get("film"), "shotId": args.get("shot")})
        return call("POST", "/api/jobs", {"kind": "video", "title": "slate shot", "params": {"prompt": compiled["prompt"], "seconds": compiled["plan"]["seconds"], "preset": compiled["plan"]["preset"], "model": "ltx-2.5", "lines": compiled["plan"].get("dialogue")}})
    if name == "direct_film":
        return call("POST", "/api/slate/direct", {"name": args.get("name") or "Film", "logline": args.get("logline") or ""})
    raise StudioError(f"no tool named {name}")


def _project(call, ref) -> dict:
    rows = call("GET", "/api/projects")
    if not ref:
        if rows:
            return rows[0]
        return call("POST", "/api/projects", {"name": "Agent timeline"})
    for row in rows:
        if row.get("id") == ref or row.get("name") == ref:
            return row
    raise StudioError(f"no timeline {ref}")


def answer(message: dict) -> dict | None:
    method = message.get("method")
    if method == "initialize":
        return {"protocolVersion": VERSION, "capabilities": {"tools": {}}, "serverInfo": SERVER}
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"tools": [{"name": tool["name"], "description": tool["description"], "inputSchema": {"type": "object", "properties": {}}} for tool in TOOLS]}
    if method == "tools/call":
        params = message.get("params") or {}
        try:
            result = run_tool(params.get("name"), params.get("arguments") or {})
            return {"content": [{"type": "text", "text": json.dumps(result)}], "isError": False}
        except Exception as exc:  # noqa: BLE001
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    if method == "ping":
        return {}
    return {"error": f"unknown method {method}"}


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        replied = answer(message)
        if replied is None:
            continue
        payload = {"jsonrpc": "2.0", "id": message.get("id"), "result": replied}
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()
    return 0
