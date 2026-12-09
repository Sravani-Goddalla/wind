"""Abstract synthetic generator interface.

Backends declare capabilities; the registry and the license gate decide whether they may run.
`license_status` here is only what the class DECLARES. The approval register file is the authority.
No backend may declare APPROVED.
"""
from __future__ import annotations

import abc
from typing import Any, ClassVar, Dict, Tuple

from ..models import (GenerationMode, GenerationResult, LicenseStatus, SampleRequest, UnsupportedClass,
                      UnsupportedComponent)


class SyntheticGenerator(abc.ABC):
    name: ClassVar[str]
    version: ClassVar[str]
    technique: ClassVar[str]  # honest description, e.g. PROCEDURAL_RENDERING
    generation_modes: ClassVar[Tuple[GenerationMode, ...]]
    requires_gpu: ClassVar[bool] = False
    requires_weights: ClassVar[bool] = False
    available: ClassVar[bool] = True  # False => declaration only, cannot execute
    license_status: ClassVar[LicenseStatus] = LicenseStatus.UNKNOWN  # declared, not authoritative

    @classmethod
    def key(cls) -> str:
        return f"{cls.name}-{cls.version}"

    @property
    @abc.abstractmethod
    def supported_classes(self) -> Tuple[str, ...]:
        """Class names this backend can synthesize. The approved class mapping decides ids."""

    @property
    @abc.abstractmethod
    def supported_components(self) -> Tuple[str, ...]:
        """Components this backend can reliably target (not merely components a detector knows)."""

    def capabilities(self) -> Dict[str, Any]:
        return {
            "key": self.key(), "name": self.name, "version": self.version, "technique": self.technique,
            "generation_modes": [m.value for m in self.generation_modes],
            "supported_classes": list(self.supported_classes),
            "supported_components": list(self.supported_components),
            "requires_gpu": self.requires_gpu, "requires_weights": self.requires_weights,
            "available": self.available, "declared_license_status": self.license_status.value,
        }

    def validate_target(self, target_class: str, component: str) -> None:
        if target_class not in self.supported_classes:
            raise UnsupportedClass(f"{self.key()} has no recipe for class {target_class!r}; "
                                   f"supported: {', '.join(self.supported_classes) or 'none'}")
        if component not in self.supported_components:
            raise UnsupportedComponent(f"{self.key()} cannot reliably target component {component!r}; "
                                       f"supported: {', '.join(self.supported_components) or 'none'}")

    @abc.abstractmethod
    def generate(self, request: SampleRequest) -> GenerationResult:
        """Produce ONE sample. Must not modify request.image and must be a pure function of the
        request (including request.seed) so results are reproducible."""
