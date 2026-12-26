"""Formats et statistiques du rejeu, uniquement sur des données synthétiques."""

import base64
import json
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("monocorde")
pytest.importorskip("essentia")

from app.scripts import diag_compare_engines as cli
from app.scripts.check_monocorde import string_signal


def row(midi, current, tracked, session=1):
    return dict(
        midi=midi, policy="strict_order", session_id=session, status="same", ms=[2., 1.],
        valid=[True, True], detected_midi=[midi, midi], b=[current, current],
        b_raw=[current, current], b_tracked=dict(ok=True, b=tracked, ms=0.5),
    )


def test_regions_last_same_neighbors_and_repetitions():
    rows = [
        row(39, 1, 1), row(40, 4, 3), row(40, 8, 2), row(41, 4, 4),
        row(42, 4, 4, session=2), row(43, 4, 4, session=2),
    ]
    stats = cli.summarize(rows)
    low = stats["inharmonicity"]["21-40"]
    assert low["regularity"]["n"] == 1
    assert low["regularity"]["median"] == [3., 0.]
    assert low["repeatability"]["median"] == [1., 0.5]
    rep, = stats["inharmonicity"]["repetitions"]
    assert rep["common"] == 2 and rep["relative"] == [1., 0.5]
    assert stats["inharmonicity"]["41-59"]["regularity"]["n"] == 0
    assert len(stats["sessions"]) == 2

    rows[0]["b_tracked"] = dict(ok=False, reason="refus")
    rows[1]["detected_midi"] = [28, 28]
    rows[2]["b_raw"] = [-1., -1.]
    low = cli.criteria(rows)["21-40"]
    assert low["raw_negative"] == 1 and low["refusals"] == {"refus": 1}
    assert low["regularity"]["n"] == low["repeatability"]["n"] == 0


def test_minio_group_by_microphone_and_time(monkeypatch):
    stamps = ["000000", "000004.999999", "000005", "000006"]
    keys = [f"stream_{i}_20260102T{stamp}Z.wav" for i, stamp in zip((1, 0, 0, 0), stamps)]
    takes = cli.group_streams(reversed(keys), lambda key: (1, 57))
    assert [len(t[2]) for t in takes] == [2, 1, 1]

    calls = []

    def read(key):
        calls.append(key)
        return string_signal(), 44100, 1, 57

    audio = SimpleNamespace(list_session_audio_keys=lambda sid: keys,
                            parse_object_key=lambda key: (1, 57), read_wav_from_minio=read)
    monkeypatch.setattr(sys.modules["app.scripts"], "diag_replay_detect_f0_seed_csv", audio, raising=False)
    takes = list(cli.sessions([1, 2], 2))
    assert calls == keys[-2:]
    assert takes[0][1] == "2026-01-02" and takes[0][3][0][0] == 44100


@pytest.mark.parametrize("stdin", [True, False])
def test_log_without_ids(monkeypatch, tmp_path, capsys, stdin):
    from io import StringIO

    data = row(57, 1., 1.)
    data.update(status="gap", differences=["micro"], session_id=987654321)
    line = "autre ligne\n2026-01-02T00:00:00Z DIAG_COMPARE " + json.dumps(data) + "\n"
    source = tmp_path / "input.txt"
    source.write_text(line)
    dest = tmp_path / "out"
    monkeypatch.setattr(sys, "stdin", StringIO(line))
    monkeypatch.setattr(sys, "argv", ["test", "--log", "-" if stdin else str(source), "--output", str(dest)])
    cli.main()
    summary = (dest / "summary.json").read_text()
    details = (dest / "details.jsonl").read_text()
    assert "987654321" not in summary + details + capsys.readouterr().out
    assert "session_id" not in details
    assert json.loads(summary)["policies"]["strict_order"]["gap"] == 1
    assert json.loads(details)["date"] == "2026-01-02"


def test_replay_warmup_and_order(tmp_path, monkeypatch):
    encoded = base64.b64encode(string_signal().tobytes()).decode()
    for i in range(2):
        take = dict(midi=57, sample_rate=48000, streams=[dict(f32le=encoded)])
        (tmp_path / f"prise-{i}.json").write_text(json.dumps(take))

    calls = []
    run = cli.ec.run_streams

    def measured(signals, req, engine):
        calls.append((req.policy, engine.__name__, req.compute_inharm))
        return run(signals, req, engine)

    monkeypatch.setattr(cli.ec, "run_streams", measured)
    rows = list(cli.replay(cli.bench(tmp_path)))
    assert len(rows) == 4 and all(r["status"] == "same" for r in rows)
    for policy in cli.POLICIES:
        assert [name for p, name, compute in calls if p == policy and compute] == [
            "essentia", "analyze_note", "essentia", "analyze_note", "analyze_note", "essentia",
        ]


def test_refuse_output_in_repository(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(sys, "argv", ["test", "--log", "-", "--output", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        cli.main()
    assert not (tmp_path / "out").exists()
