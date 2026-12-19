"""Bloc transporté entre l'analyse WebSocket et l'enregistrement d'une note."""

from __future__ import annotations

import logging
import math
from importlib import metadata
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from pytune_dsp.types.contract_v1 import BFit, DiagnosisReference, Frequency, Partial, UnisonSummary

if TYPE_CHECKING:
    from pytune_data.models import DiagnosisSession
    from pytune_dsp.types.schemas import NoteAnalysisResult

    from ..routers.sessions_diagnosis import AddNoteV1Request

logger = logging.getLogger(__name__)

try:
    ANALYSIS_VERSION = f"pytune_dsp {metadata.version('pytune_dsp')}"
except metadata.PackageNotFoundError:
    ANALYSIS_VERSION = "pytune_dsp unknown"


class MeasurementPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    reference: DiagnosisReference
    expected_freq_hz: Frequency
    f1_hz: Frequency
    f1_confidence: float = Field(ge=0, le=1)
    deviation_cents: float
    partials: list[Partial]
    b_fit: BFit
    unison: UnisonSummary | None = None
    mic_stream_id: str | None = None
    analysis_version: str
    engine: Literal["essentia-py"]

    @field_validator("b_fit", mode="before")
    @classmethod
    def restore_nullable_fields(cls, value):
        # Le WebSocket omet les null. Ces trois clés restent obligatoires dans BFit.
        if isinstance(value, dict):
            return {"B_raw": None, "B": None, "rms_cents": None, **value}
        return value


def _b_fit(fit: dict, midi: int) -> BFit:
    b = fit.get("B")
    clamped = fit.get("clamped", False)
    rms = fit.get("rms_cents")
    count = fit.get("n_partials")
    if count is None:
        count = fit.get("partials_used") or 0

    if not fit.get("ok") or b is None:
        status, reason = "rejected", fit.get("reason") or "fit_failed"
    elif clamped and midi < 84:
        status, reason = "rejected", "clamped"
    elif rms is None:
        status, reason = "rejected", "rms_missing"
    elif rms > 10:
        status, reason = "rejected", "rms_too_high"
    elif clamped:
        status, reason = "weak", "clamped"
    elif rms > 3:
        status, reason = "weak", "rms_high"
    elif count <= 3:
        status, reason = "weak", "few_partials"
    else:
        status, reason = "ok", None

    return BFit(
        B_raw=fit.get("B_raw"), B=None if status == "rejected" else b,
        rms_cents=rms, n_partials=count, ranks_used=fit.get("k_used") or [],
        clamped=clamped, status=status, **({"reason": reason} if reason else {}),
    )


def _partials(details: list[dict]) -> list[Partial]:
    accepted = []
    for item in details:
        freq = item.get("measured_hz")
        if (item.get("accepted") and isinstance(freq, (int, float))
                and math.isfinite(freq) and freq > 0):
            accepted.append(item)

    peak = max((item["amplitude"] for item in accepted), default=0)
    partials = []
    for item in sorted(accepted, key=lambda p: p["k"]):
        residual = item.get("model_residual_cents")
        partials.append(Partial(
            k=item["k"], freq_hz=item["measured_hz"],
            amp=item["amplitude"] / peak if peak else 0.0,
            snr_db=20 * math.log10(max(item["snr"], 1e-6)),
            model_dev_cents=residual if residual is not None else item["raw_deviation_cents"],
            source="measured",
        ))
    return partials


def build_measurement(
    result: NoteAnalysisResult | dict, *, midi: int, reference: DiagnosisReference | None,
    expected_freq_hz: float, mic_stream_id: str | None,
) -> MeasurementPayload | None:
    if reference is None or result is None:
        return None
    try:
        # Le meilleur flux a déjà été converti en dictionnaire par le WebSocket.
        data = result if isinstance(result, dict) else vars(result)
        f1 = data.get("f0")
        if not data.get("valid") or f1 is None or not math.isfinite(f1) or f1 <= 0:
            return None

        unison = None
        if data.get("unison") is not None:
            try:
                unison = UnisonSummary.model_validate(data["unison"])
            except ValidationError as exc:
                logger.warning("unison_invalid midi=%s reason=%s", midi, exc.errors()[0]["type"])

        return MeasurementPayload(
            schema_version=1, reference=reference, expected_freq_hz=expected_freq_hz,
            f1_hz=f1, f1_confidence=min(max(data["confidence"], 0.0), 1.0),
            deviation_cents=1200 * math.log2(f1 / expected_freq_hz),
            partials=_partials(data.get("partials_detail") or []),
            b_fit=_b_fit(data.get("inharmonicity_fit") or {}, midi),
            unison=unison, mic_stream_id=mic_stream_id,
            analysis_version=ANALYSIS_VERSION, engine="essentia-py",
        )
    except ValidationError as exc:
        error = exc.errors()[0]
        logger.warning("measurement_invalid midi=%s field=%s reason=%s", midi, error["loc"], error["type"])
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError) as exc:
        logger.warning("measurement_invalid midi=%s reason=%s", midi, type(exc).__name__)
    return None


def note_create_kwargs(req: AddNoteV1Request, session: DiagnosisSession) -> dict:
    fields = dict(
        session_id=session.id, midi=req.midi, note_name=req.note_name,
        f0=req.f0, deviation_cents=req.deviation_cents, confidence=req.confidence,
        inharmonicity=req.inharmonicity, B_estimate=req.B_estimate, partials=req.partials,
        inharmonicity_curve=req.inharmonicity_curve,
        spectral_fingerprint=req.spectral_fingerprint, unison=req.unison,
    )
    if req.measurement is None:
        return fields

    block = req.measurement.model_dump(mode="json")
    fields.update(
        f0=block["f1_hz"], confidence=block["f1_confidence"],
        deviation_cents=block["deviation_cents"], B_estimate=block["b_fit"]["B"],
        partials=[p["freq_hz"] for p in block["partials"]],
        unison=block["unison"] if block["unison"] is not None else req.unison,
        schema_version=block["schema_version"], reference=block["reference"],
        expected_freq_hz=block["expected_freq_hz"], b_fit=block["b_fit"],
        partials_v1=block["partials"], analysis_version=block["analysis_version"],
        engine=block["engine"], mic_stream_id=block["mic_stream_id"],
    )
    return fields
