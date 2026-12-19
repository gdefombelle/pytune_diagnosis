"""Référence de session et fréquence attendue du diagnostic."""

import logging

import pytest

from app.utils.reference import resolve_reference
from pytune_dsp.types.contract_v1 import DiagnosisReference
from pytune_dsp.utils.note_utils import midi_to_freq

REFERENCE = {
    "a4_hz": 415,
    "temperament_code": "equal_temperament",
    "midi_range": [21, 108],
}


def test_reference_at_415_hz():
    reference, a4 = resolve_reference({"reference": REFERENCE})
    assert isinstance(reference, DiagnosisReference)
    assert reference.model_dump() == REFERENCE
    assert a4 == 415


@pytest.mark.parametrize(
    "meta",
    [
        {},
        {"reference": {**REFERENCE, "a4_hz": 500}},
        {"reference": {**REFERENCE, "midi_range": [108, 21]}},
        {"reference": {**REFERENCE, "unknown": True}},
    ],
    ids=["missing", "a4_out_of_range", "reversed_range", "unknown_field"],
)
def test_fallback_to_440_hz(meta, caplog):
    with caplog.at_level(logging.WARNING, logger="app.utils.reference"):
        assert resolve_reference(meta) == (None, 440.0)
    assert any(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.parametrize("midi, expected", [(69, 415), (81, 830)])
def test_midi_to_freq_at_415_hz(midi, expected):
    assert midi_to_freq(midi, 415) == expected
