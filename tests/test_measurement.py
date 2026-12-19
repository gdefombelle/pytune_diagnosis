"""Passage de l'analyse à la note v1, sans base, micro ou stockage audio."""

from datetime import datetime, timezone
from math import log2
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.contract.measurement import MeasurementPayload, build_measurement, note_create_kwargs
from app.tuning.inputs_from_db import note_input
from pytune_dsp.types.contract_v1 import DiagnosisReference, NoteMeasurement
from pytune_dsp.types.schemas import NoteAnalysisResult


REFERENCE = DiagnosisReference(a4_hz=415, temperament_code="equal_temperament", midi_range=[21, 108])
SESSION = SimpleNamespace(id=7, reference=REFERENCE.model_dump(mode="json"))
FIT = dict(ok=True, B=0.0002, B_raw=0.0002, rms_cents=2, n_partials=4,
           k_used=[2, 3, 4, 5], clamped=False)
PARTIAL = dict(accepted=True, k=2, measured_hz=831, amplitude=4, snr=10,
               model_residual_cents=0, raw_deviation_cents=2)
OLD = dict(
    midi=69, note_name="A4", f0=440.0, deviation_cents=70.0, confidence=0.3,
    inharmonicity=0.5, B_estimate=0.004, partials=[880.0], inharmonicity_curve=[0.1],
    spectral_fingerprint=[0.25], unison={"confidence": 0.1},
)


def analysis(**changes):
    values = dict(
        valid=True, note_name="A4", f0=415.0, confidence=0.9, deviation_cents=100,
        partials_detail=[PARTIAL], inharmonicity_fit=FIT, unison={"beat_hz_estimate": 0},
        B_estimate=0.004, response={"inharmonicity_debug": {"B_legacy": 0.004}},
    )
    return NoteAnalysisResult(**(values | changes))


def measure(result, midi=69, reference=REFERENCE):
    return build_measurement(result, midi=midi, reference=reference,
                             expected_freq_hz=415, mic_stream_id="1")


def create_fields(block):
    return note_create_kwargs(SimpleNamespace(**OLD, measurement=block), SESSION)


@pytest.mark.parametrize(("changes", "midi", "status", "reason"), [
    ({"ok": False, "reason": "not_enough_partials", "clamped": True}, 69, "rejected", "not_enough_partials"),
    ({"B": None}, 69, "rejected", "fit_failed"),
    ({"clamped": True, "rms_cents": None}, 83, "rejected", "clamped"),
    ({"rms_cents": None}, 69, "rejected", "rms_missing"),
    ({"clamped": True, "rms_cents": 12}, 90, "rejected", "rms_too_high"),
    ({"clamped": True, "rms_cents": 10}, 84, "weak", "clamped"),
    ({"rms_cents": 4, "n_partials": 3}, 69, "weak", "rms_high"),
    ({"n_partials": 3, "rms_cents": 3}, 69, "weak", "few_partials"),
    ({"rms_cents": 3}, 69, "ok", None),
    ({"B": 0}, 69, "ok", None),
])
def test_fit_precedence(changes, midi, status, reason):
    fit = FIT | changes
    built = measure(analysis(inharmonicity_fit=fit), midi).b_fit.model_dump(mode="json")
    assert built["status"] == status
    assert built["B"] == (None if status == "rejected" else fit["B"])
    if reason is None:
        assert "reason" not in built
    else:
        assert built["reason"] == reason
    assert built["B_raw"] == fit["B_raw"]
    assert built["rms_cents"] == fit["rms_cents"]
    assert built["ranks_used"] == fit["k_used"]
    assert built["clamped"] == fit["clamped"]


def test_partial_count_fallback():
    fit = {"ok": True, "B": 0.0001, "rms_cents": 1.0, "partials_used": 5}
    built = measure(analysis(inharmonicity_fit=fit)).b_fit
    assert built.n_partials == 5 and built.ranks_used == [] and not built.clamped
    assert built.status == "ok"


def test_measured_partials():
    details = [
        dict(PARTIAL, k=4, measured_hz=1662, amplitude=2, snr=0, model_residual_cents=None),
        dict(PARTIAL, k=3, accepted=False, amplitude=100),
        *(dict(PARTIAL, k=5, measured_hz=freq, amplitude=200) for freq in (None, 0, -1, float("nan"), float("inf"))),
        PARTIAL,
    ]
    block = measure(analysis(partials_detail=details))
    assert [p.k for p in block.partials] == [2, 4]
    assert [p.freq_hz for p in block.partials] == [831, 1662]
    assert [p.amp for p in block.partials] == [1, 0.5]
    assert [p.snr_db for p in block.partials] == pytest.approx([20, -120])
    assert [p.model_dev_cents for p in block.partials] == [0, 2]
    assert all(p.source == "measured" for p in block.partials)


@pytest.mark.parametrize(("confidence", "expected"), [(-1, 0), (0.7, 0.7), (1.1, 1)])
def test_reference_pitch_and_confidence(confidence, expected):
    block = measure(analysis(confidence=confidence).model_dump())
    assert block.f1_hz == block.expected_freq_hz == 415
    assert block.deviation_cents == 0
    assert block.f1_confidence == expected
    assert measure(analysis(f0=416)).deviation_cents == pytest.approx(1200 * log2(416 / 415))


@pytest.mark.parametrize("changes", [
    {"valid": False}, {"f0": None}, {"f0": 0}, {"f0": -1},
    {"f0": float("nan")}, {"f0": float("inf")},
])
def test_unusable_analysis(changes):
    assert measure(analysis(**changes)) is None


def test_missing_reference_or_f0():
    assert measure(analysis(), reference=None) is None
    assert measure({"valid": True}) is None


def test_invalid_unison_and_validation_error(caplog):
    block = measure(analysis(unison={"unexpected": 1}))
    assert block.unison is None and "unison_invalid" in caplog.text
    assert create_fields(block)["unison"] == OLD["unison"]
    assert measure(analysis(partials_detail=[dict(PARTIAL, k=0)])) is None
    assert "measurement_invalid" in caplog.text
    with pytest.raises(ValidationError):
        MeasurementPayload.model_validate(block.model_dump() | {"debug": {}})


@pytest.mark.parametrize("fit", [None, {"ok": False, "reason": "failed"}])
def test_rejected_fit_never_falls_back_to_legacy_after_transport(fit):
    block = measure(analysis(inharmonicity_fit=fit))
    assert block.b_fit.B is None and block.b_fit.n_partials == 0
    payload = block.model_dump(mode="json", exclude_none=True)
    assert "B" not in payload["b_fit"]
    fields = create_fields(MeasurementPayload.model_validate(payload))
    assert fields["B_estimate"] is None
    assert fields["b_fit"]["B"] is None and fields["b_fit"]["status"] == "rejected"
    assert fields["b_fit"]["B_raw"] is None and fields["b_fit"]["rms_cents"] is None


def test_previous_arguments_unchanged():
    assert create_fields(None) == {"session_id": SESSION.id, **OLD}


def test_contract_and_solver_round_trip():
    block = measure(analysis())
    payload = block.model_dump(mode="json", exclude_none=True)
    NoteMeasurement.model_validate(dict(
        payload, session_id="00000000-0000-0000-0000-000000000001", midi=69,
        take=1, is_active=True, captured_at=datetime.now(timezone.utc),
    ))
    fields = create_fields(MeasurementPayload.model_validate(payload))
    assert fields == {
        **OLD, "session_id": SESSION.id, "f0": 415, "deviation_cents": 0, "confidence": 0.9,
        "B_estimate": 0.0002, "partials": [831], "unison": {"beat_hz_estimate": 0},
        "schema_version": 1, "reference": SESSION.reference, "expected_freq_hz": 415,
        "b_fit": payload["b_fit"], "partials_v1": payload["partials"],
        "analysis_version": block.analysis_version, "engine": "essentia-py", "mic_stream_id": "1",
    }
    assert block.analysis_version.startswith("pytune_dsp ")
    note = note_input(SimpleNamespace(**fields, take=1, is_active=True))
    assert not note.legacy and note.b == 0.0002 and note.b_status == "ok"
    assert note.measured_partials == pytest.approx({2: 1200 * log2(831 / (2 * 415))})
