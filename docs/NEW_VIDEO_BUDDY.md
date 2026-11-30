# New Video Buddy

Local six-engine studio on Video Buddy. The HTTP API matches the Imagination Studio routes the Hermes plugin and `studio-mcp.py` call, on port **7870**. Video is **LTX-2.5 distilled Q3_K_S** only (about 12.6 GB advertised, 11.78 GiB file).

Slate, the Sharp Spec QA gate, and the memory-guard behaviour are adapted from [Imagination Studio](https://github.com/Keys-Wasserman/Imagination-Studio-by-keys-Wasserman) by Sam Wasserman, Apache-2.0. Credit and the license are in `video_buddy/new_studio/data/SLATE-NOTICE` and `video_buddy/new_studio/Apache-2.0-Imagination-Studio.txt`.

Existing `master_agent` commands, automatic install, and the Comfy graphs already in this repo are unchanged. Linux paths stay on `MODELS_DIR` / `STATE_DIR`. On Windows, if those are unset, weights are expected under `F:\CircusMoved\ltx2.3_agent\models`. That folder name is the checkout on disk.

## Setup

From `video_buddy/`:

```bash
pip install -r requirements.txt -r requirements-studio.txt
python -m new_studio
```

Or:

```bash
python -m master_agent new-studio
```

The UI is `http://127.0.0.1:7870/`. ComfyUI stays on 8188. llama.cpp stays on 8080. Hermes stays on 8642. This process binds 7870.

Hermes, pointed at this API:

```bash
hermes plugins install Keys-Wasserman/hermes-imagination-studio --enable
hermes config set plugins.entries.imagination-studio.settings.studio_url http://127.0.0.1:7870
```

MCP (stdio), in another process, with the API already up:

```bash
python -m new_studio mcp
```

`STUDIO_URL` defaults to `http://127.0.0.1:7870`.

`STUDIO_EXECUTE=record` writes the render plan and does not load weights. The default `comfy` queues an existing LTX-2.5 graph when ComfyUI is up. If ComfyUI is down, the job keeps the plan and does not pretend a clip was rendered.

`STUDIO_SYNC=1` runs the job inside the request. Tests use that.

## What each engine does

| Engine | What it queues |
|---|---|
| Story | A Slate film: logline, Bible defaults, one scene, a six-section shot. Coverage applies one of Slate's twelve plans. |
| Image | FLUX 3 Klein GGUF Q4 (default) or Qwen-Image GGUF Q4. Picture edit is Qwen-Image-Edit-2511. |
| Video | LTX-2.5 Q3 joint audio-video on `ltx25_t2v_i2v`. References use `ltx25_msr`. Keyframes and the last-frame chain use `ltx25_flf2v`. A spoken line is Chatterbox, then `ltx25_a2v`, in pieces at or under 6.5 s. |
| Previs | A CPU pack (pose slot, depth slot, sample frames, shot bible) that names `ltx25_v2v_ic_lora`. |
| Sound | Chatterbox voice, Qwen3-TTS VoiceDesign, ACE-Step 1.5 music, Stable Audio Open effects, LTX-2.5 video-to-audio foley. |
| Edit | Rough cut, dialogue-duck filter, FCPXML and EDL. |

## VRAM budget

One heavy model resident. The text encoder is a pass of its own and is offloaded before the DiT. Numbers are file sizes from the build spec. **None of these fits were measured on an RTX 5060 Ti here.**

| Stage | Weights | GiB (file) |
|---|---|---|
| Video encode | Gemma4 encoder Q4_K_M | 7.83, then offload |
| Video denoise | `LTX-2.5-Distilled-Q3_K_S.gguf` | 11.78 (about 12.6 GB advertised) |
| Stills | FLUX 3 Klein Q4 set | 8.27 |
| Stills, alternate | Qwen-Image Q4 set | 10.42, non-commercial |
| Picture edit | Qwen-Image-Edit-2511 Q3 | 9.24, encoder size not checked |
| Voice | Chatterbox | 2.98 |
| Voice design | Qwen3-TTS 1.7B | 4.20 |
| Music | ACE-Step 1.5 turbo | 8.24 |
| Effects | Stable Audio Open 1.0 | 4.52 |
| Speech gate | faster-whisper large-v3-turbo | 1.51, CPU between renders |
| Identity gate | qwen3-vl-4b heretic Q4 | 3.11, CPU under 20 GB |

Activations, LoRA patches, and Windows display overhead are not in the file size. A 16 GB card with the 11.78 GiB DiT resident has not been timed.

The Sharp Spec stand-in is **1152×640, seed 42**. It is labeled in the API as a smaller variant. **1376×768 is rejected.** It is not Wasserman's spec.

Thermal lines, not tuned on hardware: gate 70 °C, stop 85 °C (`STUDIO_THERMAL_GATE_C`, `STUDIO_THERMAL_STOP_C`). The card's NVIDIA max is 87 °C.

## Experimental routes

Off unless the flag is `1`. They are not video models.

| Route | Flag | File size | Notes |
|---|---|---|---|
| Fish Audio Drama 3 | `STUDIO_EXPERIMENTAL_DRAMA3=1` | 15.88 GiB | audio.cpp expert offload. Untested on 16 GB. Research license. |
| MiniMax-Music 3 | `STUDIO_EXPERIMENTAL_MUSIC3=1` | 8.67 GiB | audio.cpp Q4 set. Windows runtime unverified. |

## Unverified here

- Whether Q3 weights, activations, and a LoRA fit in 16 GB.
- Render speed, PCIe offload, and F: read speed.
- SageAttention / Triton on Blackwell sm_120.
- Drama 3 expert offload and Music 3 on Windows.
- How close 1152×640 looks to Wasserman's 1376×768 recipe.
- Previs solver peaks. Imagination Studio reported 0.4–0.5 GB on other machines.
