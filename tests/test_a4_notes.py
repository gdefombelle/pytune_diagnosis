"""Conversions de note et de numéro MIDI au diapason de la session."""

import pytest

from pytune_dsp.utils.note_utils import freq_to_midi, freq_to_note


def test_note_at_415_hz():
    assert freq_to_note(415.0, 415.0) == "A4"


@pytest.mark.parametrize("frequency, midi", [(415.0, 69), (830.0, 81)])
def test_midi_at_415_hz(frequency, midi):
    assert freq_to_midi(frequency, 415.0) == midi
