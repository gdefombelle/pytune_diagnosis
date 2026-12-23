"""Référence de mesure du WebSocket et de la séance enregistrée."""

import logging

from pydantic import ValidationError

from pytune_dsp.types.contract_v1 import DiagnosisReference

logger = logging.getLogger(__name__)


def session_reference(data: object, *, stored: object = None) -> DiagnosisReference | None:
    """La colonne figée prime. Certaines séances Studio n'ont que data.reference."""
    for candidate in (stored, data.get("reference") if isinstance(data, dict) else None):
        if candidate is not None:
            try:
                return DiagnosisReference.model_validate(candidate)
            except ValidationError:
                continue
    return None


def session_create_kwargs(data: dict | None) -> dict:
    """Conserver les réglages des anciens clients sans inventer de référence v1."""
    fields: dict = {"data": data or {}}
    reference = session_reference(data)
    if reference is not None:
        fields.update(reference=reference.model_dump(mode="json"), schema_version=1)
    return fields


def resolve_reference(meta: dict) -> tuple[DiagnosisReference | None, float]:
    if "reference" not in meta:
        logger.warning("Référence de diagnostic absente, utilisation de 440 Hz")
        return None, 440.0

    reference = session_reference(meta)
    if reference is None:
        logger.warning("Référence de diagnostic invalide, utilisation de 440 Hz")
        return None, 440.0

    return reference, reference.a4_hz
