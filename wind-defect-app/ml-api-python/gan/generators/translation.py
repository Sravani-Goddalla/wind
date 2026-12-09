"""HEALTHY_TO_DEFECT_TRANSLATION backend declaration (CycleGAN / pix2pix class). DISABLED.

No model, weights or library is present or approved. Execution remains gated by US-GAN-09.
"""
from __future__ import annotations

from typing import Tuple

from ..models import GenerationMode, GenerationResult, GeneratorNotAvailable, LicenseStatus, SampleRequest
from .base import SyntheticGenerator


class TranslationGenerator(SyntheticGenerator):
    name = "translation"
    version = "v0"
    technique = "UNIMPLEMENTED_DECLARATION"
    generation_modes = (GenerationMode.HEALTHY_TO_DEFECT_TRANSLATION,)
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
        raise GeneratorNotAvailable("translation-v0 is a disabled declaration: no backend implementation, "
                                    "weights or license approval exist (gated by US-GAN-09)")
