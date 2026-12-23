"""Tests isolés du service de profils. Aucun accès aux bases de la plateforme."""

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.tuning.inputs_from_db import note_input, solver_input, temperament_offsets
from app.tuning.store import needs_insert, require_tuning_profile
from pytune_dsp.tuning.profile import build_tuning_profile
from pytune_dsp.types.contract_v1 import TuningProfile

REFERENCE = {"a4_hz": 415, "temperament_code": "equal_temperament", "midi_range": [21, 108]}


def session(**overrides):
    fields = dict(uuid="00000000-0000-0000-0000-000000000001", reference=REFERENCE, data={})
    return SimpleNamespace(**(fields | overrides))


def note(**overrides):
    fields = dict(
        f0=415.0, confidence=None, midi=69, take=1, is_active=True,
        B_estimate=0.0002, partials=[415, 830], b_fit=None, partials_v1=None,
    )
    return SimpleNamespace(**(fields | overrides))


def test_legacy_note():
    old = note_input(note())
    assert old.f1_hz == 415 and old.f1_confidence is None
    assert old.legacy and old.b == 0.0002
    assert old.b_rms_cents is None and old.b_status == "weak" and old.b_n_partials is None
    assert old.measured_partials == {}


def test_inactive_v1_and_direct_partials_only():
    fit = dict(B=0.0003, rms_cents=2.5, status="ok", n_partials=5)
    partials = [
        dict(k=2, source="measured", freq_hz=830 * 2 ** (3 / 1200)),
        dict(k=3, source="reconstructed", freq_hz=1246),
    ]
    n = note(is_active=False, take=2, b_fit=fit, partials_v1=partials, confidence=0.83)
    new = note_input(n)
    assert not new.legacy and not new.is_active and new.take == 2
    assert new.f1_confidence == 0.83
    assert (new.b, new.b_rms_cents, new.b_status, new.b_n_partials) == (0.0003, 2.5, "ok", 5)
    assert new.measured_partials == pytest.approx({2: 3.0})
    n.f0 = None
    assert note_input(n).measured_partials == {}
    n.b_fit = dict(B=None, status="rejected", n_partials=1)
    assert note_input(n).b is None


@pytest.mark.parametrize("order,first", [("C", 0), ("A", 9)])
def test_offsets_order_and_normalization(order, first):
    names = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    rows = []
    for i in range(12):
        pitch = (i + first) % 12
        rows.append(dict(note_index=i, note_name=names[pitch], note_order=order,
                         offset_cents=Decimal(pitch) / 2))
    db = SimpleNamespace(execute_query_dict=AsyncMock(return_value=rows[::-1]))
    offsets = asyncio.run(temperament_offsets("historical", db))
    assert offsets == tuple((i - 9) / 2 for i in range(12))
    assert db.execute_query_dict.await_args.args[1] == ["historical"]


def test_equal_and_missing_temperament():
    db = SimpleNamespace(execute_query_dict=AsyncMock(return_value=[]))
    assert asyncio.run(temperament_offsets("equal_temperament", db)) == (0.0,) * 12
    db.execute_query_dict.assert_not_awaited()
    assert asyncio.run(temperament_offsets("absent", db)) is None
    inp, warnings = asyncio.run(solver_input(
        session(reference=REFERENCE | {"temperament_code": "absent"}), [], db,
    ))
    result = build_tuning_profile(inp, extra_warnings=warnings)
    assert "unknown_temperament" in result.quality.warnings
    assert result.reference.temperament_code == "absent"


@pytest.mark.parametrize("reference", [None, REFERENCE | {"a4_hz": 520}])
def test_bad_reference_and_custom_profile(reference):
    data = {"stretch_profile": {"profile_code": "custom"}, "selected_stretch_profile": "wide"}
    inp, warnings = asyncio.run(solver_input(session(reference=reference, data=data), [], None))
    assert inp.reference.model_dump() == REFERENCE | {"a4_hz": 440}
    assert inp.interval_profile == "balanced"
    assert warnings == {"legacy_session", "custom_profile_ignored"}


@pytest.mark.parametrize("stored", [None, REFERENCE | {"midi_range": [108, 21]}])
def test_studio_data_reference_preserves_85_key_piano_and_pitch(stored):
    ref = REFERENCE | {"midi_range": [21, 105]}
    data = {"reference": ref, "stretch_profile": {"profile_code": "gentle"}}
    notes = [
        note(midi=midi, f0=415 * 2 ** ((midi - 69) / 12), confidence=0.95,
             b_fit=dict(B=0.0002, status="ok", n_partials=5, rms_cents=1.0))
        for midi in range(21, 106)
    ]
    inp, warnings = asyncio.run(solver_input(session(reference=stored, data=data), notes, None))
    assert not warnings
    profile = build_tuning_profile(inp, extra_warnings=warnings)
    assert profile.reference.model_dump() == ref
    assert profile.algorithm.interval_profile == "gentle"
    assert profile.coverage.missing_midi == []
    assert [p.midi for p in profile.measured_curve.points] == list(range(21, 106))
    assert profile.measured_curve.points[69 - 21].cents == pytest.approx(0)
    assert "legacy_session" not in profile.quality.warnings


def test_frozen_column_takes_precedence_over_subsequent_data():
    data = {"reference": REFERENCE | {"a4_hz": 442}}
    inp, warnings = asyncio.run(solver_input(session(data=data), [], None))
    assert inp.reference.model_dump() == REFERENCE
    assert not warnings


@pytest.mark.parametrize("data", [None, [], {"reference": REFERENCE | {"midi_range": [21, 110]}}])
def test_no_valid_reference_keeps_legacy_default(data):
    inp, warnings = asyncio.run(solver_input(session(reference=None, data=data), [], None))
    assert inp.reference.model_dump() == REFERENCE | {"a4_hz": 440}
    assert warnings == {"legacy_session"}


def test_decision_excludes_only_computed_at():
    inp, warnings = asyncio.run(solver_input(
        session(data={"selected_stretch_profile": "wide"}),
        [note(), note(take=2, is_active=False)], None,
    ))
    assert len(inp.notes) == 2 and not inp.notes[1].is_active
    assert warnings == {"legacy_session"} and inp.interval_profile == "wide"
    profile = build_tuning_profile(inp, extra_warnings=warnings)
    assert profile.quality.warnings.count("legacy_session") == 1
    current = SimpleNamespace(profile=profile.model_dump(mode="json"), params_hash=profile.algorithm.params_hash)
    assert needs_insert(None, profile)
    later = profile.model_copy(update={"computed_at": datetime(2030, 1, 1, tzinfo=timezone.utc)})
    assert not needs_insert(current, later)
    changed = TuningProfile.model_validate(later.model_dump(mode="json"))
    changed.measured_curve.points[0].cents += 0.01
    assert needs_insert(current, changed)
    current.params_hash = "different"
    assert needs_insert(current, later)


# Le chargement du routeur initialise la configuration PostgreSQL de l'application.
# Les deux routes ont cette même dépendance, exécutée avant le contrôle utilisateur.
@pytest.mark.parametrize("value", [None, "0", "true", "yes", " 1", "1"])
def test_profile_guard(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("PYTUNE_STRETCH_PROFILE_ENABLED", raising=False)
    else:
        monkeypatch.setenv("PYTUNE_STRETCH_PROFILE_ENABLED", value)
    if value == "1":
        assert require_tuning_profile() is None
    else:
        with pytest.raises(HTTPException) as exc:
            require_tuning_profile()
        assert exc.value.status_code == 404
