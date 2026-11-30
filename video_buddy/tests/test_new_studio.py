"""New Video Buddy: LTX-2.5 only, six engines, Slate, QA, memory guard, API, MCP."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from new_studio import lengths
from new_studio.compiler import compile_shot
from new_studio.engines import plan_for
from new_studio.lora_hub import LoraHub
from new_studio.mcp_server import TOOLS, StudioError, run_tool
from new_studio.memory_guard import MemoryGuard
from new_studio.models import ModelRejected, experimental_on, reject_video_choice
from new_studio.paths import WINDOWS_CHECKOUT, models_dir
from new_studio.qa import lines
from new_studio.service import Studio
from new_studio.sharp import SharpSpecError, resolve
from new_studio.slate import SlateStore, first_ad_from_logline

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from new_studio.api import create_app


def _studio(tmp_path: Path) -> Studio:
    return Studio(tmp_path, sync=True, execute="record")


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(_studio(tmp_path)))


def _call(client: TestClient):
    def call(method, path, body=None):
        response = client.request(method, path, json=body)
        if response.status_code >= 400:
            raise StudioError(f"({response.status_code}) {response.text}")
        return response.json()

    return call


def test_only_ltx25_video_model():
    reject_video_choice("ltx-2.5")
    reject_video_choice(None)
    for name in ("ltx-2.3", "LTX-2.3 Q4_K_S", "ltx23", "minimax-h3", "h3", "fl2va", "ref2va"):
        with pytest.raises(ModelRejected):
            reject_video_choice(name)
    with pytest.raises(ModelRejected):
        plan_for("video", {"prompt": "a bell", "model": "ltx-2.3"})
    plan = plan_for("video", {"prompt": "a bell rings once"})
    assert plan["model"] == "ltx-2.5"
    assert plan["quant"] == "Q3_K_S"
    assert plan["file_gib"] == 11.78
    assert plan["advertised_gb"] == 12.6
    assert plan["fit"] == "unverified"
    assert plan["joint_audio_video"] is True
    assert "ltx23" not in plan["workflow"]
    assert "h3" not in plan["workflow"]


def test_frame_law_and_spoken_cap():
    assert lengths.snap(8) == 9
    assert lengths.valid(9)
    assert not lengths.valid(8)
    spoken = plan_for("video", {"prompt": "the clerk speaks", "seconds": 12, "lines": [{"text": "We're closed."}]})
    assert spoken["spoken"] == "chatterbox-then-ltx25_a2v"
    assert spoken["seconds"] <= 6.5
    assert spoken["passes"][0]["engine"] == "chatterbox"
    assert spoken["passes"][1]["workflow"] == "ltx25_a2v"
    assert len(spoken["chain"]) >= 2
    assert {clip["workflow"] for clip in spoken["chain"]} == {"ltx25_a2v"}
    assert max(clip["duration_s"] for clip in spoken["chain"]) <= 6.5
    assert spoken["passes"][0]["module"] != spoken["passes"][1]["resident"]
    assert all(piece <= lengths.snap(int(6.5 * 24)) for piece in spoken["pieces"])
    refs = plan_for("video", {"prompt": "two people at a counter", "references": ["a.png", "b.png"]})
    assert refs["workflow"] == "ltx25_msr"
    long = plan_for("long", {"prompt": "a walk across town", "total_seconds": 20})
    assert long["chain"]
    assert long["chain"][1]["use_last_frame"] is True
    assert long["chain"][1]["workflow"] == "ltx25_flf2v"


def test_sharp_spec_rejects_1376_and_labels_the_16gb_variant():
    with pytest.raises(SharpSpecError):
        resolve("sharp")
    with pytest.raises(SharpSpecError):
        resolve(width=1376, height=768)
    size = resolve("sharp16")
    assert (size["width"], size["height"]) == (1152, 640)
    assert size["seed"] == 42
    assert "Not Wasserman" in size["label"]
    assert size["fit"] == "unverified"


def test_compiler_sections_and_gate_tags(tmp_path: Path):
    film = first_ad_from_logline("A clerk hears the bell.", "Bell")
    shot = film["scenes"][0]["shots"][0]
    shot["tf"]["lines"] = [{"text": "We're closed.", "language": "English"}]
    shot["spec"]["durationSec"] = 10
    compiled = compile_shot(film, shot)
    assert compiled["model"] == "ltx-2.5"
    assert set(compiled["sections"]) == {"subject", "composition", "lighting", "camera", "style", "mood"}
    assert lines(compiled["prompt"]) == ["We're closed."]
    assert compiled["plan"]["frames"] % 8 == 1
    assert compiled["plan"]["passes"][0]["module"] == "voice"
    assert compiled["plan"]["passes"][1]["resident"] == "ltx-2.5-dit"
    film["defaults"]["targetModel"] = "minimax-h3"
    warned = compile_shot(film, shot)
    assert warned["model"] == "ltx-2.5"
    assert any("ignored" in note for note in warned["warnings"])
    store = SlateStore(tmp_path)
    saved = store.create({"name": "Imported", "project": film})
    assert saved["defaults"]["targetModel"] == "ltx-2.5"
    assert len(store.coverage()["plans"]) == 12


def test_memory_guard_one_heavy_and_names_foreign_programs():
    guard = MemoryGuard(
        reader=lambda: {"available_mb": 200, "total_mb": 32000, "floor_mb": 1024},
        processes=lambda: [{"name": "browser", "mb": 8000, "own": False}],
    )
    guard.mark("comfy", True, held_mb=12000, busy=True)
    with pytest.raises(RuntimeError, match="One heavy model"):
        guard.admit({"id": "j", "kind": "voice", "status": "queued"}, need_mb=3000, wait_s=0)
    guard.mark("comfy", False)
    with pytest.raises(RuntimeError, match="browser"):
        guard.admit({"id": "j2", "kind": "video", "status": "queued"}, need_mb=20000, wait_s=0)
    guard.mark("voice", True, held_mb=3000, busy=False)
    released = guard.release_idle("test", keep=set(), names=["voice", "music", "comfy", "bolt"])
    assert [row["module"] for row in released] == ["voice"]
    state = guard.state([])
    assert [row["name"] for row in state["modules"]] == ["voice", "music", "comfy", "bolt"]
    assert state["thermal"]["gate_c"] == 70
    assert state["thermal"]["stop_c"] == 85


def test_experimental_routes_are_opt_in(monkeypatch):
    monkeypatch.delenv("STUDIO_EXPERIMENTAL_DRAMA3", raising=False)
    monkeypatch.delenv("STUDIO_EXPERIMENTAL_MUSIC3", raising=False)
    assert experimental_on("drama3") is False
    assert experimental_on("music3") is False
    with pytest.raises(ModelRejected):
        plan_for("voice", {"text": "hello", "engine": "drama3"})
    with pytest.raises(ModelRejected):
        plan_for("music", {"caption": "piano", "engine": "music3"})
    monkeypatch.setenv("STUDIO_EXPERIMENTAL_DRAMA3", "1")
    monkeypatch.setenv("STUDIO_EXPERIMENTAL_MUSIC3", "1")
    assert plan_for("voice", {"text": "hello", "engine": "drama3"})["experimental"] is True
    assert plan_for("music", {"caption": "piano", "engine": "music3"})["engine"] == "music3"
    voice = plan_for("voice", {"text": "hello"})
    assert voice["engine"] == "chatterbox"
    song = plan_for("music", {"caption": "piano"})
    assert song["engine"] == "ace-step"


def test_lora_hub_groups_and_stack_limit(tmp_path: Path):
    hub = LoraHub(tmp_path)
    assert set(hub.groups()) == {"ltx-2.5", "flux-klein", "qwen-image"}
    with pytest.raises(ValueError):
        hub.add({"group": "h3", "name": "nope"})
    row = hub.add({"group": "ltx-2.5", "name": "Night practical", "trigger": "night practical", "strength": 0.8})
    assert hub.stack([row["id"]])[0]["trigger"] == "night practical"
    other = hub.add({"group": "flux-klein", "name": "Klein look"})
    with pytest.raises(ValueError, match="one group"):
        hub.stack([row["id"], other["id"]])


def test_api_jobs_slate_and_mcp(tmp_path: Path):
    client = _client(tmp_path)
    state = client.get("/api/state").json()
    assert state["video_model"]["id"] == "ltx-2.5"
    assert state["presets"]["sharp16"]["width"] == 1152
    assert "sharp" not in state["presets"] or state["presets"].get("sharp", {}).get("width") != 1376
    assert all((row["width"], row["height"]) != (1376, 768) for row in state["presets"].values())
    refused = client.post("/api/jobs", json={"kind": "video", "params": {"prompt": "x", "model": "h3"}})
    assert refused.status_code == 400
    banned = client.post("/api/jobs", json={"kind": "video", "params": {"prompt": "x", "preset": "sharp"}})
    assert banned.status_code == 400
    clip = client.post("/api/jobs", json={"kind": "video", "title": "bell", "params": {"prompt": "a bell", "preset": "sharp16"}}).json()
    assert clip["status"] == "done"
    assert clip["executed"] is False
    assert clip["plan"]["fit"] == "unverified"
    assert clip["plan"]["workflow"] == "ltx25_t2v_i2v"
    page = client.get("/")
    assert page.status_code == 200
    for word in ("Story", "Image", "Video", "Previs", "Sound", "Edit"):
        assert word in page.text
    call = _call(client)
    queued = run_tool("queue_clip", {"prompt": "a quiet shop", "title": "shop"}, call)
    assert queued["plan"]["model"] == "ltx-2.5"
    voice = run_tool("queue_voice", {"text": "We're closed."}, call)
    assert voice["plan"]["engine"] == "chatterbox"
    song = run_tool("queue_song", {"caption": "solo piano"}, call)
    assert song["plan"]["engine"] == "ace-step"
    with pytest.raises(StudioError):
        run_tool("queue_voice", {"text": "no", "engine": "drama3"}, call)
    film = run_tool("slate_new_film", {"name": "Bell", "logline": "A bell rings."}, call)
    scene = run_tool("slate_add_scene", {"film": film["film"], "name": "Night"}, call)
    shot = run_tool("slate_add_shot", {"film": film["film"], "scene": scene["scene"], "prompt": "The clerk looks up.", "seconds": 8}, call)
    rendered = run_tool("slate_render_shot", {"film": film["film"], "shot": shot["shot"]}, call)
    assert rendered["plan"]["model"] == "ltx-2.5"
    memory = run_tool("memory_status", {}, call)
    assert "headroom_mb" in memory
    names = {tool["name"] for tool in TOOLS}
    for required in ("queue_clip", "queue_still", "queue_voice", "queue_song", "queue_sound", "memory_status", "release_memory", "wait_for_jobs", "slate_films"):
        assert required in names


def test_edit_previs_and_linux_paths(tmp_path: Path, monkeypatch):
    studio = _studio(tmp_path)
    cut = studio.enqueue("roughcut", "reel", {"clips": [{"name": "a.mp4", "duration": 4}, {"name": "b.mp4", "duration": 4}]})
    text = Path(cut["outputs"][0]["path"]).read_text(encoding="utf-8")
    assert "<fcpxml" in text
    edl = Path(cut["outputs"][1]["path"]).read_text(encoding="utf-8")
    assert "FROM CLIP NAME: a.mp4" in edl
    assert "sidechaincompress" in cut["outputs"][1]["duck"]
    pack = studio.enqueue("previs", "board", {"source": str(tmp_path / "missing.mp4"), "start": 0, "end": 4})
    body = json.loads(Path(pack["outputs"][0]["path"]).read_text(encoding="utf-8"))
    assert body["shot_bible"]["control_graph"] == "ltx25_v2v_ic_lora"
    assert body["fit"] == "unverified"
    monkeypatch.delenv("MODELS_DIR", raising=False)
    monkeypatch.delenv("STUDIO_MODELS_DIR", raising=False)
    if __import__("os").name != "nt":
        assert "CircusMoved" not in str(models_dir())
