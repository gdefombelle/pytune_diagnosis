"""Résolution de la référence de mesure reçue par le WebSocket."""

import logging

from pydantic import ValidationError

from pytune_dsp.types.contract_v1 import DiagnosisReference

logger = logging.getLogger(__name__)


def resolve_reference(meta: dict) -> tuple[DiagnosisReference | None, float]:
    if "reference" not in meta:
        logger.warning("Référence de diagnostic absente, utilisation de 440 Hz")
        return None, 440.0

    try:
        reference = DiagnosisReference.model_validate(meta["reference"])
    except ValidationError:
        logger.warning("Référence de diagnostic invalide, utilisation de 440 Hz")
        return None, 440.0

    return reference, reference.a4_hz
