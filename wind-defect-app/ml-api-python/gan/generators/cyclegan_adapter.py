"""CycleGAN PoC backend declaration. DISABLED and deliberately NOT registered.

This class documents the intended place of CycleGAN behind SyntheticGenerator. It has no
implementation: no repository, library, weights or approval exist (US-GAN-09). It is not in
default_registry(), has no record in generator_approvals.json (so the license gate reads UNKNOWN),
and generate() always raises. Wiring it in needs approval evidence and a schema extension, because
CycleGAN yields unlabeled whole-image translations with no generation mask.
"""
from __future__ import annotations
from typing import Tuple
from ..models import GenerationMode, GenerationResult, GeneratorNotAvailable, LicenseStatus, SampleRequest
from .base import SyntheticGenerator


class CycleGANPocGenerator(SyntheticGenerator):
    name = "cyclegan-poc"
    version = "v0"
    technique = "UNIMPLEMENTED_DECLARATION"
    generation_modes = (GenerationMode.HEALTHY_TO_DEFECT_TRANSLATION,)
    requires_gpu = False  # PoC is CPU first; a GPU is only a later option
    requires_weights = False  # a smoke test would train from scratch; no pretrained weights
    available = False
    license_status = LicenseStatus.UNKNOWN

    @property
    def supported_classes(self) -> Tuple[str, ...]:
        return ()

    @property
    def supported_components(self) -> Tuple[str, ...]:
        return ()

    def generate(self, request: SampleRequest) -> GenerationResult:
        raise GeneratorNotAvailable("cyclegan-poc-v0 is a disabled declaration: no CycleGAN code, environment, "
                                    "weights or license approval exist (gated by US-GAN-09)")
