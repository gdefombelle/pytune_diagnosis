"""Rejeu local du Diag ou synthèse des lignes DIAG_COMPARE du serveur."""

import argparse
import base64
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from itertools import islice
from pathlib import Path
from statistics import median

import numpy as np

from app.core import engine_compare as ec
from app.core import monocorde_engine

POLICIES = ("strict_order", "free_sampling")
ZONES = ((21, 40), (41, 59), (60, 71), (72, 84), (85, 108))
STREAM = re.compile(r"stream_(\d+)_(\d{8}T\d{6}(?:\.\d{1,6})?Z)\.wav$")


def bench(folder):
    for path in sorted(folder.glob("prise-*.json")):
        take = json.loads(path.read_text())
        signals = [
            (s.get("sample_rate", take["sample_rate"]),
             np.frombuffer(base64.b64decode(s["f32le"]), dtype="<f4"), {})
            for s in take["streams"]
        ]
        yield "bench", None, take["midi"], signals


def group_streams(keys, parse_key):
    """Les micros sont horodatés séparément lors de leur envoi."""
    streams = []
    for key in keys:
        match = STREAM.search(key)
        if not match:
            raise ValueError("Format de flux audio inconnu")
        _, midi = parse_key(key)
        index, stamp = match.groups()
        streams.append((datetime.fromisoformat(stamp), int(index), midi, key))
    latest, takes = {}, []
    for stamp, index, midi, key in sorted(streams):
        take = latest.get(midi)
        if not take or (stamp - take[0]).total_seconds() >= 5 or index in take[2]:
            take = (stamp, midi, {})
            latest[midi] = take
            takes.append(take)
        take[2][index] = key
    return takes


def sessions(ids, limit=None):
    from app.scripts import diag_replay_detect_f0_seed_csv as audio

    for session in dict.fromkeys(ids):
        keys = audio.list_session_audio_keys(session)
        takes = group_streams(keys, audio.parse_object_key)
        if limit is not None:
            # Prises récentes d'abord pour la sélection, chronologie conservée pour les mesures.
            takes = takes[-limit:]
            limit -= len(takes)
        for stamp, midi, streams in takes:
            signals = []
            for index in sorted(streams):
                signal, sr, _, _ = audio.read_wav_from_minio(streams[index])
                signals.append((sr, signal, {}))
            yield session, stamp.date().isoformat(), midi, signals
        if limit == 0:
            break


def replay(takes):
    from app.core.diagnosis_pipeline import analyze_note
    from pytune_dsp.utils.note_utils import freq_to_note, midi_to_freq

    reference = ec.DiagnosisReference(a4_hz=440, temperament_code="equal", midi_range=[21, 108])

    def essentia(signal, sr, expected, *, use_partitioned, **kwargs):
        return analyze_note(
            note_name, expected, signal, sr, use_informed_expected=not use_partitioned,
            use_uninformed_partitioned=use_partitioned, yin_partition_mode="cents_250",
            yin_target_width_oct=1.0, yin_max_depth=5, **kwargs,
        )

    for number, (session, date, midi, signals) in enumerate(takes, 1):
        expected = midi_to_freq(midi, reference.a4_hz)
        note_name = freq_to_note(expected, reference.a4_hz)
        for policy in POLICIES:
            req = ec.Request(midi, expected, policy, reference, compute_inharm=True)
            engines = [essentia, monocorde_engine.analyze_note]
            if number % 2 == 0:
                engines.reverse()
            if number == 1:
                for engine in engines:
                    ec.run_streams(signals, req, engine)
            runs = [ec.run_streams(signals, req, engine) for engine in engines]
            if number % 2 == 0:
                runs.reverse()
            row = ec.compare(signals, req, *runs[0], monocorde_run=runs[1])
            row.update(take=number, date=date, session_id=session)
            yield row


def log_rows(lines):
    for line in lines:
        prefix, marker, data = line.partition("DIAG_COMPARE ")
        if marker:
            row = json.loads(data)
            if re.match(r"\d{4}-\d\d-\d\dT", prefix):
                row["date"] = prefix[:10]
            yield row


def distribution(values):
    data = [v for v in values if v is not None]
    return dict(n=len(data), median=median(data) if data else None, maximum=max(data, default=None))


def policy_summary(rows):
    counts = Counter(r["status"] for r in rows)
    times = {
        engine: distribution(r.get("ms", [None, None])[index] for r in rows)
        for index, engine in enumerate(("essentia", "monocorde"))
    }
    times["b_tracked"] = distribution((r.get("b_tracked") or {}).get("ms") for r in rows)
    gaps = {key: max((r[key] for r in rows if r.get(key) is not None), default=None)
            for key in ("f0_gap_cents", "partial_gap_cents", "b_gap_rel", "confidence_gap")}
    return dict(
        takes=len(rows), **{k: counts[k] for k in ("same", "gap", "other_note", "error")},
        max_gaps=gaps, ms=times, differences=[public_row(r) for r in rows if r["status"] != "same"],
    )


def public_row(row):
    return {k: v for k, v in row.items() if k != "session_id"}


def positive_pair(row):
    tracked = row.get("b_tracked") or {}
    current = row.get("b", [None])[0]
    if tracked.get("ok") and (tracked.get("b") or 0) > 0 and (current or 0) > 0:
        return current, tracked["b"]


def criteria(rows):
    """Comparer sur les mêmes triplets et les mêmes répétitions dans une séance."""
    last, repeated = {}, defaultdict(list)
    for row in rows:
        key = (row["session_id"], row["midi"])
        last[key] = row
        detected = row.get("detected_midi", [None, None])
        if detected[0] is not None and detected[0] == detected[1] and all(row["valid"]):
            tracked = row.get("b_tracked") or {}
            repeated[key, detected[0]].append((
                row["b"][0], tracked.get("b") if tracked.get("ok") else None,
            ))

    regularity, repeatability = [], []
    for (session, midi), row in last.items():
        neighbors = [positive_pair(last.get((session, m), {})) for m in range(midi - 1, midi + 2)]
        if all(neighbors):
            gaps = [abs(b / math.sqrt(a * c) - 1) for a, b, c in zip(*neighbors)]
            regularity.append((midi, gaps))
    repetitions = []
    for ((_, midi), detected), pairs in repeated.items():
        if len(pairs) < 2:
            continue
        positive = [[v for v in column if v and v > 0] for column in zip(*pairs)]
        common = [(a, b) for a, b in pairs if a and a > 0 and b and b > 0]
        repetitions.append(dict(
            midi=midi, detected=detected, takes=len(pairs), common=len(common),
            positive=[len(v) for v in positive],
            relative=[max(v) / min(v) - 1 if len(v) > 1 else None for v in positive],
        ))
        if len(common) > 1:
            gaps = [max(values) / min(values) - 1 for values in zip(*common)]
            repeatability.append((midi, gaps))

    def region(low, high):
        def stats(data):
            subset = [pair for midi, pair in data if low <= midi <= high]
            return dict(n=len(subset), median=[median(v) for v in zip(*subset)] if subset else None,
                        maximum=[max(v) for v in zip(*subset)] if subset else None)

        group = [r for r in rows if low <= r["midi"] <= high]
        latest = [r for (_, midi), r in last.items() if low <= midi <= high]
        raw = [r.get("b_raw", [None])[0] for r in group]
        tracked = [r.get("b_tracked") for r in group]
        return dict(
            takes=len(group), keys=len(latest),
            accepted_last=sum(bool((r.get("b_tracked") or {}).get("ok")) for r in latest),
            raw_negative=sum(b is not None and b < 0 for b in raw),
            raw_missing=raw.count(None), not_analyzed=tracked.count(None),
            refusals=dict(Counter(t.get("reason") or "inconnu" for t in tracked if t and not t["ok"])),
            regularity=stats(regularity), repeatability=stats(repeatability),
        )

    return {"total": region(21, 108), "repetitions": repetitions,
            **{f"{lo}-{hi}": region(lo, hi) for lo, hi in ZONES}}


def summarize(rows):
    policies, groups = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows, 1):
        row.setdefault("take", i)
        policies[row["policy"]].append(row)
        if row["policy"] == "strict_order":
            # Sans séance, ne jamais relier des touches de provenances inconnues.
            if row.get("session_id") is None:
                row["session_id"] = ("isolated", i)
            groups[row["session_id"]].append(row)
    return dict(
        policies={policy: policy_summary(group) for policy, group in policies.items()},
        inharmonicity=criteria(policies.get("strict_order", [])),
        sessions=[dict(date=group[0].get("date"), **criteria(group)) for group in groups.values()],
    )


def print_summary(summary):
    def numbers(values):
        return " / ".join("–" if v is None else f"{v:.5g}" for v in values)

    for policy, stats in summary["policies"].items():
        print(f"{policy} · {stats['takes']} prises")
        print("  " + ", ".join(f"{key} {stats[key]}" for key in ("same", "gap", "other_note", "error")))
        print("  Maxima", json.dumps(stats["max_gaps"]))
        for engine, times in stats["ms"].items():
            print(f"  {engine} (médiane / max, ms)", numbers([times["median"], times["maximum"]]))
        for row in stats["differences"]:
            print(f"  Prise {row['take']} MIDI {row['midi']} · {row['status']}", row["differences"])
            for name in ("note", "valid", "stream", "f0", "confidence", "b", "b_status", "ranks"):
                print(f"    {name} (Essentia / Monocorde)", row.get(name))

    if not summary["sessions"]:
        return
    print("B actuel / suivi · médianes relatives en % sur les touches communes")

    def show(label, stats):
        print(f"{label} · {stats['takes']} prises, {stats['keys']} touches, "
              f"{stats['accepted_last']} acceptées en dernière prise")
        print(f"  B brut négatif {stats['raw_negative']}, absent {stats['raw_missing']}, "
              f"suivi non calculé {stats['not_analyzed']}, refus {stats['refusals']}")
        for key, name in (("regularity", "régularité"), ("repeatability", "répétabilité")):
            metric = stats[key]
            print(f"  {name} (n={metric['n']})", numbers([100 * v for v in metric["median"] or []]))

    for lo, hi in ZONES:
        show(f"MIDI {lo}–{hi}", summary["inharmonicity"][f"{lo}-{hi}"])
    for group in summary["sessions"]:
        show(group["date"] or "Sans date", group["total"])
        for rep in group["repetitions"]:
            print(f"  MIDI {rep['midi']} reconnu {rep['detected']} · "
                  f"{rep['takes']} prises, {rep['common']} communes, écarts par méthode (%)",
                  numbers([100 * v if v is not None else None for v in rep["relative"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bench", type=Path)
    source.add_argument("--session-id", type=int, action="append")
    source.add_argument("--log", help="fichier ou - pour l'entrée standard")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("La limite doit être positive.")
    folder = args.output.expanduser().resolve()
    if any((p / ".git").exists() for p in (folder, *folder.parents)):
        parser.error("Choisir une destination hors dépôt.")
    try:
        # Les bibliothèques et le client de stockage peuvent imprimer des données privées.
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            if args.log == "-":
                rows = list(log_rows(sys.stdin))
            elif args.log:
                with open(args.log, encoding="utf-8") as lines:
                    rows = list(log_rows(lines))
            else:
                takes = bench(args.bench) if args.bench else sessions(args.session_id, args.limit)
                rows = list(replay(islice(takes, args.limit)))
        if not rows:
            raise SystemExit("Aucune comparaison.")
        summary = summarize(rows)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (folder / "details.jsonl").open("x", encoding="utf-8") as details:
            for row in rows:
                print(json.dumps(public_row(row), allow_nan=False), file=details)
        with (folder / "summary.json").open("x", encoding="utf-8") as output:
            json.dump(summary, output, ensure_ascii=False, indent=2, allow_nan=False)
    except Exception as exc:
        raise SystemExit(f"Comparaison interrompue ({type(exc).__name__}).") from None
    print_summary(summary)


if __name__ == "__main__":
    main()
