"""MASK_GUIDED_SYNTHESIS via diffusion inpainting backend declaration. DISABLED.

No diffusion library, model or weights is present or approved. Execution remains gated by US-GAN-09.
"""
from __future__ import annotations

from typing import Tuple

from ..models import GenerationMode, GenerationResult, GeneratorNotAvailable, LicenseStatus, SampleRequest
from .base import SyntheticGenerator


class InpaintingGenerator(SyntheticGenerator):
    name = "inpainting"
    version = "v0"
    technique = "UNIMPLEMENTED_DECLARATION"
    generation_modes = (GenerationMode.MASK_GUIDED_SYNTHESIS,)
    requires_gpu = True
    requires_weights = True
    available = False
    license_status = LicenseStatus.UNKNOWN

    @property
    def supported_classes(self) -> Tuple[str, ...]:
        return ()

    @property
    def supported_components(self) -> Tuple[str, ...]:
        return ()

    def generate(self, request: SampleRequest) -> GenerationResult:
        raise GeneratorNotAvailable("inpainting-v0 is a disabled declaration: no diffusion backend, "
                                    "weights or license approval exist (gated by US-GAN-09)")
