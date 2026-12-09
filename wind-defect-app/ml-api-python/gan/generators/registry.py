"""Generator registry. A generator can only be obtained through the license gate."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type

from ..licensing import ApprovalRegistry
from ..models import GeneratorNotAvailable, InvalidRequest
from .base import SyntheticGenerator


class GeneratorRegistry:
    def __init__(self):
        self._classes: Dict[str, Type[SyntheticGenerator]] = {}

    def register(self, cls: Type[SyntheticGenerator]) -> Type[SyntheticGenerator]:
        key = cls.key()
        if key in self._classes:
            raise InvalidRequest(f"generator {key!r} is already registered")
        self._classes[key] = cls
        return cls

    def keys(self) -> List[str]:
        return sorted(self._classes)

    def get_class(self, key: str) -> Type[SyntheticGenerator]:
        if key not in self._classes:
            raise InvalidRequest(f"unknown generator {key!r}; registered: {', '.join(self.keys())}")
        return self._classes[key]

    def resolve(self, key: str, approvals: ApprovalRegistry, development_only: bool = False
                ) -> Tuple[SyntheticGenerator, str]:
        """Apply the license gate first, then availability. Returns (instance, license_gate_status)."""
        cls = self.get_class(key)
        gate = approvals.gate(key, development_only)  # raises GENERATOR_NOT_APPROVED
        if not cls.available:
            raise GeneratorNotAvailable(f"{key} is declared but not executable in this environment")
        return cls(), gate

    def describe(self, approvals: ApprovalRegistry) -> List[Dict[str, Any]]:
        out = []
        for key in self.keys():
            cap = self._classes[key]().capabilities()
            cap["license_status"] = approvals.status(key).value
            for dev in (False, True):
                try:
                    self.resolve(key, approvals, dev)
                    cap["runnable_development_only" if dev else "runnable_production"] = True
                except Exception as e:  # noqa: BLE001
                    cap["runnable_development_only" if dev else "runnable_production"] = False
                    cap["blocked_by_development_only" if dev else "blocked_by_production"] = getattr(e, "code", "ERROR")
            out.append(cap)
        return out


def default_registry() -> GeneratorRegistry:
    from .inpainting import InpaintingGenerator
    from .procedural import ProceduralV2Generator
    from .translation import TranslationGenerator

    reg = GeneratorRegistry()
    for cls in (ProceduralV2Generator, TranslationGenerator, InpaintingGenerator):
        reg.register(cls)
    return reg
