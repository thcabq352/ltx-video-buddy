"""Studio folders. Linux keeps Video Buddy's paths. Windows can use the F: checkout."""

from __future__ import annotations

import os
from pathlib import Path

# The operator's Windows checkout. The folder name is the tree on disk.
# This studio does not load any video weights except LTX-2.5 Q3_K_S.
WINDOWS_CHECKOUT = Path(r"F:\CircusMoved\ltx2.3_agent")


def state_dir() -> Path:
    from master_agent.config import STATE_DIR

    return STATE_DIR


def models_dir() -> Path:
    """Where weights are expected. An explicit env wins on every OS."""

    override = (os.environ.get("STUDIO_MODELS_DIR") or os.environ.get("MODELS_DIR") or "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        return WINDOWS_CHECKOUT / "models"
    from master_agent.config import MODELS_DIR

    return MODELS_DIR


def studio_home() -> Path:
    override = (os.environ.get("STUDIO_HOME") or "").strip()
    if override:
        return Path(override)
    return state_dir() / "new_studio"


def ensure_home(home: Path | None = None) -> Path:
    root = home or studio_home()
    for name in ("slate", "jobs", "library", "renders", "qa", "previs", "exports", "loras", "trash"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root
