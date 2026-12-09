"""Component placement hints.

Hints say WHERE a component probably is so a defect can be placed on it. They come from earlier
model output (the write-once annotation suggestions) and are MODEL-PREDICTED. They are never ground
truth, never become labels, and are recorded in provenance as component_source=model_predicted_hint.
This module never runs a detector.
"""
from __future__ import annotations

import abc
import glob
import json
import os
from typing import Any, Dict, Optional

from .provenance import sha256_file


class ComponentHintProvider(abc.ABC):
    name = "abstract"

    @abc.abstractmethod
    def hints_for(self, sha256: str, path: str) -> Optional[Dict[str, Any]]:
        """Return {components:[{class,confidence,bbox_xyxy}], predicted_defects:[bbox], source, ...} or None."""


class NoHints(ComponentHintProvider):
    name = "none"

    def hints_for(self, sha256, path):
        return None


class StaticHints(ComponentHintProvider):
    """In-memory hints keyed by frame sha256 (tests, manual curation)."""

    name = "static"

    def __init__(self, by_sha: Dict[str, Dict[str, Any]]):
        self.by_sha = by_sha

    def hints_for(self, sha256, path):
        h = self.by_sha.get(sha256)
        if not h:
            return None
        out = {"components": list(h.get("components", [])),
               "predicted_defects": list(h.get("predicted_defects", [])),
               "source": "static", "hint_file": None, "hint_file_sha256": None}
        return out


class SuggestionFileHints(ComponentHintProvider):
    """Read-only index over gan_data/annotation/suggestions/*.json, matched by image sha256."""

    name = "annotation_suggestions"

    def __init__(self, suggestions_dir: str, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        self.index: Dict[str, Dict[str, Any]] = {}
        for f in sorted(glob.glob(os.path.join(suggestions_dir, "*.json"))):
            try:
                with open(f, encoding="utf-8") as fh:
                    d = json.load(fh)
                sha = d["image_sha256"]
            except (OSError, ValueError, KeyError):
                continue
            if sha in self.index:
                continue
            comps = [{"class": c["class"], "confidence": float(c["confidence"]),
                      "bbox_xyxy": [float(v) for v in c["bbox_xyxy"]]}
                     for c in d.get("components", []) if float(c["confidence"]) >= min_confidence]
            self.index[sha] = {
                "components": comps,
                "predicted_defects": [[float(v) for v in x["bbox_xyxy"]] for x in d.get("defects", [])],
                "source": "annotation_suggestions", "hint_file": os.path.abspath(f),
                "hint_file_sha256": sha256_file(f)}

    def hints_for(self, sha256, path):
        return self.index.get(sha256)
