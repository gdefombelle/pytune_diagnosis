"""Comparaison hors réponse du Diag, également utilisée par le rejeu."""

import asyncio
import json
import math
import os
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from app.contract.measurement import DiagnosisReference, build_measurement
from app.core import monocorde_engine


@dataclass(frozen=True)
class Request:
    midi: int
    expected_freq: float
    policy: str
    reference: DiagnosisReference | None
    a4: float = 440.0
    piano_type: str = "upright"
    era: str = "modern"
    compute_inharm: bool = True
    session_id: int | None = None

    @property
    def partitioned(self):
        return self.policy in ("free_sampling", "guided_flexible")


def _message(exc):
    return f"{type(exc).__name__}: {exc}"


def _finite(value):
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def run_streams(signals, request, analyzer):
    """Chaque moteur est chronométré hors conversion en dictionnaire."""
    results, times = [], []
    for index, (sr, signal, _) in enumerate(signals):
        row = {"stream_index": index}
        try:
            start = perf_counter()
            try:
                note = analyzer(
                    signal, sr, request.expected_freq, a4=request.a4,
                    use_partitioned=request.partitioned, piano_type=request.piano_type,
                    era=request.era, compute_inharm=request.compute_inharm,
                )
            finally:
                times.append(1000 * (perf_counter() - start))
            row["analysis"] = note.model_dump()
        except Exception as exc:
            row["error"] = _message(exc)
        results.append(row)
    return results, times


def _best(results):
    best, index, score = {}, None, -1.0
    for row in results:
        note = row.get("analysis")
        if note:
            confidence = (note.get("guessed_note") or {}).get("confidence", 0.0)
            if confidence > score:
                best, index, score = note, row["stream_index"], confidence
    return best, index


def _tracked(signals, note, index):
    if not note.get("valid"):
        return None
    start = perf_counter()
    try:
        import monocorde

        sr, signal, _ = signals[index]
        value = monocorde.estimate_b_tracked(signal, sr, note["f0"], note["midi"])
        result = {k: value.get(k) for k in ("ok", "reason", "b", "b_error", "rms_cents", "n_used")}
    except Exception as exc:
        result = dict(ok=False, reason="exception", error=_message(exc),
                      b=None, b_error=None, rms_cents=None, n_used=None)
    result["ms"] = 1000 * (perf_counter() - start)
    return result


def _cents(a, b):
    if a and b and min(a, b) > 0:
        return abs(1200 * math.log2(a / b))
    return None


def _classify(row, request):
    differences = row["differences"]
    found = [bool(f and f > 0) for f in row["f0"]]
    if not request.partitioned:
        hits = [ok and valid and key == request.midi for ok, valid, key in
                zip(found, row["valid"], row["detected_midi"])]
        if hits[0] != hits[1]:
            row["better"] = "essentia" if hits[0] else "monocorde"

    for key, label in (("detected_midi", "touche"), ("note", "nom"), ("valid", "validité")):
        if row[key][0] != row[key][1]:
            differences.append(label)
    if found[0] != found[1]:
        differences.append("note absente")
    if differences:
        return "other_note"
    if not any(found):
        differences.append("aucune note")
        return "error"

    for key, label in (("stream", "micro"), ("ranks", "rangs"), ("b_status", "état de B")):
        if row[key][0] != row[key][1]:
            differences.append(label)
    for key, limit, label in (
        ("f0_gap_cents", 0.01, "F0"), ("partial_gap_cents", 0.01, "partiels"),
        ("b_gap_rel", 1e-3, "B"), ("confidence_gap", 1e-4, "confiance"),
    ):
        if row[key] is not None and row[key] > limit:
            differences.append(f"{label} ({row[key]:.4g})")
    for key in ("b", "confidence"):
        if (row[key][0] is None) != (row[key][1] is None):
            differences.append(f"{key} absent")
    return "gap" if differences else "same"


def compare(signals, request, essentia_results, essentia_ms, *, monocorde_run=None):
    """Sans entrée-sortie. Le rejeu peut avoir déjà mesuré Monocorde en premier."""
    row = dict(session_id=request.session_id, midi=request.midi, policy=request.policy,
               sample_rate=None, duration_s=None, status="error", better=None,
               differences=[], b_tracked=None, f0_gap_cents=None, partial_gap_cents=None,
               b_gap_rel=None, confidence_gap=None)
    for key in ("f0", "note", "detected_midi", "valid", "confidence", "b", "b_raw",
                "b_status", "stream", "ms", "ranks"):
        row[key] = [None, None]
    try:
        if monocorde_run is None:
            monocorde_run = run_streams(signals, request, monocorde_engine.analyze_note)
        mono_results, mono_ms = monocorde_run
        row["ms"] = [sum(essentia_ms), sum(mono_ms)]
        runs = [essentia_results, mono_results]
        notes, indices = zip(*(_best(results) for results in runs))
        row["stream"] = list(indices)
        sr, signal, _ = signals[indices[0] or 0]
        row.update(sample_rate=sr, duration_s=len(signal) / sr)
        for key, name in (("note", "note_name"), ("detected_midi", "midi"), ("valid", "valid"),
                          ("f0", "f0"), ("confidence", "confidence"), ("b", "B_estimate")):
            row[key] = _finite([n.get(name) for n in notes])
        row["b_raw"] = [(n.get("inharmonicity_fit") or {}).get("B_raw") for n in notes]
        row["b_tracked"] = _tracked(signals, notes[1], indices[1])
        # Anciens clients sans référence v1 : comparer aussi les partiels et l'état de B.
        # Cette référence locale n'est ni transmise ni enregistrée dans la séance.
        reference = request.reference or DiagnosisReference(
            a4_hz=request.a4, temperament_code="equal", midi_range=[21, 108],
        )
        measurements = [
            build_measurement(n, midi=request.midi, reference=reference,
                              expected_freq_hz=request.expected_freq, mic_stream_id=str(i))
            for n, i in zip(notes, indices)
        ]
        row["b_status"] = [m.b_fit.status if m else None for m in measurements]
        a, b = [{p.k: p.freq_hz for p in m.partials} if m else {} for m in measurements]
        row["ranks"] = [sorted(a), sorted(b)]
        row["partial_gap_cents"] = max((_cents(a[k], b[k]) for k in a.keys() & b), default=0.0)
        row["f0_gap_cents"] = _cents(*row["f0"])
        x, y = row["b"]
        if x is not None and y is not None:
            row["b_gap_rel"] = abs(y - x) / abs(x) if x else float(y != 0)
        x, y = row["confidence"]
        if x is not None and y is not None:
            row["confidence_gap"] = abs(y - x)
        row["differences"] = [
            f"{engine} {r['stream_index']}: {r['error']}"
            for engine, results in zip(("essentia", "monocorde"), runs)
            for r in results if "error" in r
        ]
        if not row["differences"]:
            row["status"] = _classify(row, request)
    except Exception as exc:
        row["differences"] = [_message(exc)]
    return _finite(row)


_lock = asyncio.Lock()
_tasks = set()
_missing = False


def _worker(signals, request, results, times):
    global _missing
    if _missing:
        return
    try:
        import monocorde  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "monocorde":
            raise
        _missing = True
        print("Comparaison Diag désactivée : roue Monocorde absente.", flush=True)
        return
    row = compare(signals, request, results, times)
    print("DIAG_COMPARE " + json.dumps(row, allow_nan=False), flush=True)


async def _background(signals, request, results, times):
    try:
        async with _lock:
            await asyncio.to_thread(_worker, signals, request, results, times)
    except Exception as exc:
        error = dict(session_id=request.session_id, midi=request.midi, policy=request.policy,
                     status="error", better=None, differences=[_message(exc)])
        print("DIAG_COMPARE " + json.dumps(_finite(error), allow_nan=False), flush=True)


def schedule(signals, request, results, times):
    if _missing or os.getenv("PYTUNE_DIAG_COMPARE") != "1":
        return
    task = asyncio.create_task(_background(signals, request, results, times))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
