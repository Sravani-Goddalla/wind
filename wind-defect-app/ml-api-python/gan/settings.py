"""Config access, path resolution and class-mapping resolution for the gan/ package."""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import gan_curation as gc

from .models import GanError, InvalidRequest

HERE = gc.HERE


def sg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg["synthetic_generation"]


def synthetic_root(cfg) -> str:
    return gc._abs(sg(cfg)["synthetic_root"])


def approvals_path(cfg) -> str:
    return gc._abs(sg(cfg)["approvals_file"])


def suggestions_dir(cfg) -> str:
    return os.path.join(gc._abs(cfg["annotation_workflow"]["workspace_dir"]), "suggestions")


def class_mapping_path(cfg) -> str:
    return os.path.join(gc._abs(cfg["annotation_workflow"]["workspace_dir"]), "class_mapping.json")


def ground_truth_dir(cfg) -> str:
    return gc._abs(cfg["annotation_workflow"]["ground_truth_dir"])


def resolve_classes(cfg, checkpoint_loader=None) -> Tuple[List[str], Dict[str, Any]]:
    """Class names from the approved class mapping, else the existing resolution logic.

    Returns (names, class_source). The source is always recorded; a non-authoritative source
    (e.g. checkpoint names) is allowed but makes the batch ineligible for training.
    """
    import hashlib

    p = class_mapping_path(cfg)
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        names = [str(n) for n in m["names"]]
        return names, {"type": "approved_class_mapping", "path": os.path.abspath(p), "authoritative": True,
                       "approved_by": m.get("approved_by"), "mapping_hash": m.get("mapping_hash")
                       or hashlib.sha256(json.dumps(names).encode()).hexdigest()}
    try:
        names, src = gc.resolve_class_names(cfg, checkpoint_loader)
    except gc.ClassSourceError as e:
        raise InvalidRequest(f"no class mapping available: {e}")
    src = dict(src)
    src["mapping_hash"] = hashlib.sha256(json.dumps(list(names)).encode()).hexdigest()
    return list(names), src


def resolve_source_dirs(cfg, cli_dirs: Optional[List[str]] = None) -> List[str]:
    """Real-frame folders: explicit > config > folders recorded in the annotation suggestions."""
    if cli_dirs:
        return [os.path.abspath(d) for d in cli_dirs]
    if sg(cfg).get("source_images_dir"):
        return [gc._abs(sg(cfg)["source_images_dir"])]
    dirs = set()
    for f in glob.glob(os.path.join(suggestions_dir(cfg), "*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                p = json.load(fh).get("image_path")
        except (OSError, ValueError):
            continue
        if p:
            dirs.add(os.path.dirname(p))
    if not dirs:
        raise InvalidRequest("no real source folder known: pass --images <folder> or set "
                             "synthetic_generation.source_images_dir")
    return sorted(dirs)
