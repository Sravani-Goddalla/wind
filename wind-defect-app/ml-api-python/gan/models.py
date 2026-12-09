"""Shared enums, errors and dataclasses for the synthetic generation foundation."""
from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


class GenerationMode(str, enum.Enum):
    HEALTHY_TO_DEFECT_TRANSLATION = "HEALTHY_TO_DEFECT_TRANSLATION"
    MASK_GUIDED_SYNTHESIS = "MASK_GUIDED_SYNTHESIS"


class JobStatus(str, enum.Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class LicenseStatus(str, enum.Enum):
    APPROVED = "APPROVED"
    NOT_APPROVED = "NOT_APPROVED"
    RESEARCH_ONLY = "RESEARCH_ONLY"
    UNKNOWN = "UNKNOWN"
    INTERNAL_CODE_PENDING_PROJECT_APPROVAL = "INTERNAL_CODE_PENDING_PROJECT_APPROVAL"


# values written into artifacts; deliberately distinct from LicenseStatus.APPROVED
GATE_APPROVED = "APPROVED"
GATE_DEVELOPMENT_ONLY = "DEVELOPMENT_ONLY"

HOLDOUT_NOT_AVAILABLE = "HOLDOUT_NOT_AVAILABLE"
HOLDOUT_PASS = "PASS"
SOURCE_HOLDOUT_CONFLICT = "SOURCE_HOLDOUT_CONFLICT"
QUARANTINED_LEGACY = "QUARANTINED_LEGACY"
LABEL_SOURCE_MASK = "generation_mask"
COMPONENT_SOURCE_HINT = "model_predicted_hint"


# ----------------------------------------------------------------- errors
class GanError(Exception):
    """Base error. str(exc) always starts with a stable machine-readable code."""

    code = "GAN_ERROR"

    def __init__(self, message: str, code: Optional[str] = None):
        if code:
            self.code = code
        self.message = message
        super().__init__(f"{self.code}: {message}")


class GeneratorNotApproved(GanError):
    code = "GENERATOR_NOT_APPROVED"


class GeneratorNotAvailable(GanError):
    code = "GENERATOR_NOT_AVAILABLE"


class UnsupportedComponent(GanError):
    code = "UNSUPPORTED_COMPONENT"


class UnsupportedClass(GanError):
    code = "UNSUPPORTED_CLASS"


class InvalidRequest(GanError):
    code = "INVALID_REQUEST"


class InvalidTransition(GanError):
    code = "INVALID_JOB_TRANSITION"


class SeparationViolation(GanError):
    code = "SEPARATION_VIOLATION"


class ProvenanceError(GanError):
    code = "PROVENANCE_INVALID"


class ApprovalRecordInvalid(GanError):
    code = "APPROVAL_RECORD_INVALID"


class SampleFailure(GanError):
    """Expected, recoverable failure of one generation attempt (recorded, never silent)."""

    code = "SAMPLE_FAILED"


# ----------------------------------------------------------------- data
@dataclass(frozen=True)
class SourceFrame:
    path: str
    sha256: str
    width: int
    height: int


@dataclass
class SampleRequest:
    sample_index: int
    target_class: str
    class_id: int
    component: str
    seed: int
    source: SourceFrame
    image: np.ndarray  # read-only view of the real frame (BGR uint8)
    component_boxes: List[Dict[str, Any]]  # model-predicted placement hints, NOT ground truth
    predicted_defect_boxes: List[List[float]]  # model-predicted, used only to avoid overlaps
    parameters: Dict[str, Any]
    component_hint_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResult:
    image: np.ndarray
    mask: Optional[np.ndarray]
    target_class: str
    component: str
    parameters: Dict[str, Any]
    source: SourceFrame
    seed: int
    mode: GenerationMode
    label_box_xyxy: Optional[List[int]] = None


@dataclass
class BatchRequest:
    generator: str
    target_class: str
    component: str
    quantity: int
    batch_seed: int
    development_only: bool = False
    source_dirs: List[str] = field(default_factory=list)
    field_conditions: bool = False
    max_attempts: Optional[int] = None
    purpose: str = "GENERATION"  # or DETERMINISM_CHECK
    replicates_batch_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BatchRequest":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)
