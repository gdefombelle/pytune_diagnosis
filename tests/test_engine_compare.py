"""Comparaison hors ligne, sans Redis, MinIO ni base de données."""

import asyncio
import importlib
import json
import struct
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

monocorde = pytest.importorskip("monocorde")
pytest.importorskip("essentia")

from app.contract.measurement import DiagnosisReference, build_measurement
from app.core import engine_compare as ec
from app.core.diagnosis_pipeline import analyze_note
from app.scripts.check_monocorde import string_signal

REF = DiagnosisReference(a4_hz=440, temperament_code="equal", midi_range=[21, 108])


def request(policy="strict_order", **kwargs):
    return ec.Request(57, 220., policy, REF, **kwargs)


def assert_equivalent(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equivalent(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equivalent(a, b)
    elif isinstance(left, float):
        assert right == pytest.approx(left, rel=1e-3, abs=1e-7)
    else:
        assert left == right


@pytest.mark.parametrize("policy", ["strict_order", "free_sampling"])
def test_string(policy):
    req = request(policy)
    signal = string_signal()
    signals = [(48000, signal, {})]
    note = analyze_note(
        "A3", 220., signal, 48000, use_informed_expected=not req.partitioned,
        use_uninformed_partitioned=req.partitioned, yin_partition_mode="cents_250",
    ).model_dump()
    result = ec.compare(signals, req, [{"stream_index": 0, "analysis": note}], [1.25])
    assert result["status"] == "same" and not result["differences"]
    assert result["ms"][0] == 1.25 and result["ms"][1] > 0
    assert result["b_tracked"]["ok"]
    assert result["b_tracked"]["b"] == pytest.approx(0.0003, rel=0.05)
    assert result["b_tracked"]["ms"] > 0
    other = ec.run_streams(signals, req, ec.monocorde_engine.analyze_note)[0][0]["analysis"]
    blocks = [
        build_measurement(n, midi=57, reference=REF, expected_freq_hz=220.,
                          mic_stream_id="0").model_dump(mode="json", exclude_none=True)
        for n in (note, other)
    ]
    assert_equivalent(*blocks)
    np.testing.assert_array_equal(signal, string_signal())


def fake(**changes):
    return dict(dict(midi=57, note_name="A3", valid=True, f0=220., confidence=0.95,
                     guessed_note={"confidence": 0.95}, B_estimate=0.0003,
                     inharmonicity_fit={"ok": False, "B_raw": -0.0002}), **changes)


def simulate(monkeypatch, left, right, req=None):
    analyze = Mock(return_value=SimpleNamespace(model_dump=lambda: right))
    monkeypatch.setattr(ec.monocorde_engine, "analyze_note", analyze)
    row = ec.compare([(48000, string_signal(), {})], req or request(),
                     [{"analysis": left, "stream_index": 0}], [1])
    json.dumps(row, allow_nan=False)
    return row


@pytest.mark.parametrize("left,right,policy,status,better", [
    ({}, {}, "strict_order", "same", None),
    ({}, {"f0": 220.002}, "strict_order", "gap", None),
    ({}, {"B_estimate": 0.00030031}, "strict_order", "gap", None),
    ({}, {"confidence": 0.95011}, "strict_order", "gap", None),
    ({}, {"midi": 58}, "strict_order", "other_note", "essentia"),
    ({"valid": False, "f0": None}, {}, "strict_order", "other_note", "monocorde"),
    ({"midi": 56}, {"midi": 58}, "strict_order", "other_note", None),
    ({}, {"midi": 58}, "free_sampling", "other_note", None),
    ({}, {"valid": False}, "guided_flexible", "other_note", None),
    ({"f0": None}, {"f0": float("nan")}, "strict_order", "error", None),
])
def test_decisions(monkeypatch, left, right, policy, status, better):
    monkeypatch.setattr(monocorde, "estimate_b_tracked", Mock(return_value={"ok": False}))
    row = simulate(monkeypatch, fake(**left), fake(**right), request(policy))
    assert (row["status"], row["better"]) == (status, better)
    assert bool(row["differences"]) == (status != "same")
    assert row["b_raw"] == [-0.0002, -0.0002]


def test_best_stream_tie_and_tracked_midi(monkeypatch):
    tracked = Mock(return_value={"ok": False, "reason": "refus"})
    monkeypatch.setattr(monocorde, "estimate_b_tracked", tracked)
    signals = [(sr, string_signal(), {}) for sr in (48000, 44100, 48000)]
    results = [{"analysis": fake(), "stream_index": i} for i in range(3)]
    mono = [{"analysis": fake(midi=58, guessed_note={"confidence": score}), "stream_index": i}
            for i, score in enumerate([0.3, 0.9, 0.9])]
    row = ec.compare(signals, request(compute_inharm=False), results, [1, 2, 3],
                     monocorde_run=(mono, [3, 4, 5]))
    assert row["stream"] == [0, 1] and row["ms"] == [6, 12]
    assert tracked.call_args.args[0] is signals[1][1]
    assert tracked.call_args.args[1:] == (44100, 220., 58)
    assert row["b_tracked"]["reason"] == "refus"


def test_tracked_independent(monkeypatch):
    tracked = Mock(return_value={"ok": False, "reason": "refus"})
    monkeypatch.setattr(monocorde, "estimate_b_tracked", tracked)
    for reason in ("refus", "exception"):
        row = simulate(monkeypatch, fake(), fake())
        assert (row["status"], row["differences"], row["better"]) == ("same", [], None)
        assert row["b_tracked"]["reason"] == reason
        if reason == "exception":
            assert row["b_tracked"]["error"] == "ValueError: test"
        tracked.side_effect = ValueError("test")
    tracked.reset_mock()
    row = simulate(monkeypatch, fake(), fake(valid=False))
    assert row["b_tracked"] is None
    tracked.assert_not_called()


@pytest.mark.parametrize("signal", [np.array([], dtype="f"), np.zeros(48000, dtype="f"),
                                    np.full(48000, np.nan, dtype="f")])
def test_bad_input(signal):
    row = ec.compare([(48000, signal, {})], request(),
                     [{"analysis": fake(valid=False, f0=None), "stream_index": 0}], [1])
    assert row["status"] in ("error", "other_note")
    json.dumps(row, allow_nan=False)


def test_websocket(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pytune_data.minio_client",
                        SimpleNamespace(minio_client=None, PYTUNE_DIAGNOSIS_AUDIO_BUCKET=None))
    monkeypatch.setitem(sys.modules, "app.services.sse_publisher", SimpleNamespace(publish_event=None))
    router = importlib.import_module("app.routers.rt_diagnosis")
    monkeypatch.setattr(ec, "_missing", False)
    events = []
    signal = string_signal()
    meta = json.dumps(dict(note_expected=57, sample_rate=48000, reference=REF.model_dump())).encode()
    packet = struct.pack("<I", len(meta)) + meta + signal.tobytes()
    # Une réponse stable, y compris les temps internes du moteur.
    result = analyze_note("A3", 220., signal, 48000)
    monkeypatch.setattr(router, "analyze_note", lambda **kwargs: result)

    async def publish(event):
        assert json.loads(events[0])["measurement"] == event["payload"]["measurement"]
        events.append("sse")

    async def upload(**kwargs):
        assert "ms" not in kwargs["results"][0]
        np.testing.assert_array_equal(kwargs["signals"][0][1], signal)

    monkeypatch.setattr(router, "publish_event", publish)
    monkeypatch.setattr(router, "_upload_diag_audio_batch_background", upload)

    class Socket:
        async def accept(self):
            pass

        async def receive(self):
            if events:
                return {"type": "websocket.disconnect"}
            return {"type": "websocket.receive", "bytes": packet}

        async def send_text(self, text):
            events.append(text)

    def measured(*args, **kwargs):
        events.append(("monocorde", threading.current_thread() is threading.main_thread()))
        return result

    schedule = ec.schedule

    def after_sse(*args):
        assert len(events) == 2 and events[1] == "sse"
        schedule(*args)

    monkeypatch.setattr(ec, "schedule", after_sse)
    monkeypatch.setattr(ec.monocorde_engine, "analyze_note", measured)

    async def run():
        events.clear()
        await router.ws_diagnosis(Socket())
        await asyncio.gather(*ec._tasks)
        await asyncio.sleep(0)
        return events.copy()

    monkeypatch.delenv("PYTUNE_DIAG_COMPARE", raising=False)
    expected = asyncio.run(run())
    assert expected[1:] == ["sse"]
    monkeypatch.setenv("PYTUNE_DIAG_COMPARE", "0")
    assert asyncio.run(run()) == expected
    monkeypatch.setenv("PYTUNE_DIAG_COMPARE", "1")
    assert asyncio.run(run()) == expected + [("monocorde", False)]
    monkeypatch.setitem(sys.modules, "monocorde", None)
    assert asyncio.run(run()) == expected
    assert asyncio.run(run()) == expected
    out = capsys.readouterr().out
    assert out.count("roue Monocorde absente") == 1
    assert out.count("DIAG_COMPARE ") == 1
    assert json.loads(out.split("DIAG_COMPARE ")[1].splitlines()[0])["status"] == "same"

def test_measurement_without_client_reference(monkeypatch):
    partial = dict(k=1, measured_hz=220., accepted=True, amplitude=1., snr=1.,
                   raw_deviation_cents=0.)
    left = fake(partials_detail=[partial])
    right = fake(partials_detail=[dict(partial, measured_hz=220.002), dict(partial, k=2)],
                 inharmonicity_fit=dict(ok=True, B=0.0003, rms_cents=1., n_partials=5))
    row = simulate(monkeypatch, left, right, ec.Request(57, 220., "strict_order", None))
    assert row["status"] == "gap"
    assert row["ranks"] == [[1], [1, 2]]
    assert row["b_status"] == ["rejected", "ok"]
    assert row["partial_gap_cents"] > 0.01
    assert len(row["differences"]) == 3


def test_background_serializes_and_contains_exceptions(monkeypatch, capsys):
    monkeypatch.setenv("PYTUNE_DIAG_COMPARE", "1")
    monkeypatch.setattr(ec, "_lock", asyncio.Lock())
    active = threading.Lock()
    calls = []

    def worker(*args):
        assert active.acquire(blocking=False)
        try:
            calls.append(1)
            threading.Event().wait(0.01)
            raise RuntimeError("test")
        finally:
            active.release()

    async def run():
        for _ in range(2):
            ec.schedule([], request(), [], [])
        await asyncio.gather(*ec._tasks)

    monkeypatch.setattr(ec, "_worker", worker)
    asyncio.run(run())
    assert len(calls) == 2 and not ec._tasks
    rows = [json.loads(line.removeprefix("DIAG_COMPARE ")) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2
    assert all(r["status"] == "error" and r["differences"] == ["RuntimeError: test"] for r in rows)
