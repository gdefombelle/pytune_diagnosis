# app/routers/diagnosis_router.py
import asyncio
import struct
import time
import wave
import numpy as np
import json
from datetime import datetime, timezone
from io import BytesIO
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from pytune_dsp.types.schemas import NoteAnalysisResult
from pytune_dsp.utils.note_utils import freq_to_note, midi_to_freq
from pytune_dsp.utils.pianos import infer_era_from_year

from app.contract.measurement import build_measurement
from app.core import engine_compare
from app.core.diagnosis_pipeline import analyze_note
from app.services.sse_publisher import publish_event
from app.models.models import slim_note_analysis
from app.utils.reference import resolve_reference

from pytune_data.minio_client import (
    minio_client,
    PYTUNE_DIAGNOSIS_AUDIO_BUCKET,
)

router = APIRouter(prefix="/diag")



_DIAG_AUDIO_BUCKET_READY = False

def _ensure_diag_audio_bucket() -> None:
    global _DIAG_AUDIO_BUCKET_READY
    if _DIAG_AUDIO_BUCKET_READY:
        return

    try:
        if not minio_client.client.bucket_exists(PYTUNE_DIAGNOSIS_AUDIO_BUCKET):
            minio_client.client.make_bucket(PYTUNE_DIAGNOSIS_AUDIO_BUCKET)
    except Exception:
        # au cas où un autre worker/process l'ait créé juste avant
        if not minio_client.client.bucket_exists(PYTUNE_DIAGNOSIS_AUDIO_BUCKET):
            raise

    _DIAG_AUDIO_BUCKET_READY = True


def _float32_to_wav_bytes(signal: np.ndarray, sample_rate: int) -> bytes:
    """
    Convertit un signal mono float32 [-1..1] en WAV PCM16.
    """
    sig = np.asarray(signal, dtype=np.float32)
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    sig = np.clip(sig, -1.0, 1.0)

    pcm16 = (sig * 32767.0).astype(np.int16)

    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # PCM16
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())

    return buf.getvalue()


def _build_diag_audio_object_key(
    session_id: int | None,
    midi: int,
    stream_index: int,
) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    session_part = f"session_{session_id}" if session_id is not None else "session_unknown"
    return f"diagnosis/{session_part}/notes/midi_{midi}/stream_{stream_index}_{ts}.wav"


def _upload_diag_audio_sync(
    *,
    session_id: int | None,
    midi_expected: int,
    stream_index: int,
    signal: np.ndarray,
    sample_rate: int,
    diagnosis_mode: str,
    sequence_policy: str,
    piano_meta: dict,
    meta_stream: dict,
    analysis_summary: dict | None = None,
    selected_as_best: bool = False,
) -> dict:
    """
    Fonction synchrone exécutée dans un thread via asyncio.to_thread().
    """
    _ensure_diag_audio_bucket()

    wav_bytes = _float32_to_wav_bytes(signal, sample_rate)
    object_key = _build_diag_audio_object_key(session_id, midi_expected, stream_index)

    minio_client.client.put_object(
        bucket_name=PYTUNE_DIAGNOSIS_AUDIO_BUCKET,
        object_name=object_key,
        data=BytesIO(wav_bytes),
        length=len(wav_bytes),
        content_type="audio/wav",
    )

    analysis_summary = analysis_summary or {}

    return {
        "audio_object_key": object_key,
        "audio_bucket": PYTUNE_DIAGNOSIS_AUDIO_BUCKET,
        "audio_format": "wav",
        "audio_sample_rate": int(sample_rate),
        "audio_num_samples": int(len(signal)),
        "audio_duration_s": float(len(signal) / sample_rate) if sample_rate else None,
        "audio_channels": 1,
        "audio_meta": {
            "stream_index": stream_index,
            "selected_as_best": bool(selected_as_best),
            "diagnosis_mode": diagnosis_mode,
            "sequence_policy": sequence_policy,
            "piano_id": piano_meta.get("id"),
            "piano_type": piano_meta.get("type"),
            "piano_era": piano_meta.get("era"),
            "expected_midi": int(midi_expected),
            "expected_note": analysis_summary.get("expected_note"),
            "detected_midi": analysis_summary.get("detected_midi"),
            "detected_note": analysis_summary.get("detected_note"),
            "detected_f0": analysis_summary.get("detected_f0"),
            "confidence": analysis_summary.get("confidence"),
            "valid": analysis_summary.get("valid"),
            "meta_stream": meta_stream or {},
        },
    }
    


async def _upload_diag_audio_batch_background(
    *,
    session_id: int | None,
    midi_expected: int,
    diagnosis_mode: str,
    sequence_policy: str,
    piano_meta: dict,
    signals: list[tuple[int, np.ndarray, dict]],
    results: list[dict],
    best_stream_index: int | None,
    expected_note_name: str,
) -> None:
    """
    Upload en arrière-plan, sans bloquer la réponse WS.
    """
    try:
        for i, (sr, sig, meta_stream) in enumerate(signals):
            result_i = next((r for r in results if r.get("stream_index") == i), {}) or {}
            analysis_i = result_i.get("analysis") or {}
            guessed_i = analysis_i.get("guessed_note") or {}

            analysis_summary = {
                "expected_note": expected_note_name,
                "detected_midi": analysis_i.get("midi"),
                "detected_note": analysis_i.get("note_name"),
                "detected_f0": analysis_i.get("f0"),
                "confidence": guessed_i.get("confidence", analysis_i.get("confidence")),
                "valid": analysis_i.get("valid"),
            }

            await asyncio.to_thread(
                _upload_diag_audio_sync,
                session_id=session_id,
                midi_expected=midi_expected,
                stream_index=i,
                signal=sig,
                sample_rate=sr,
                diagnosis_mode=diagnosis_mode,
                sequence_policy=sequence_policy,
                piano_meta=piano_meta,
                meta_stream=meta_stream,
                analysis_summary=analysis_summary,
                selected_as_best=(best_stream_index == i),
            )

        print(f"✅ Uploaded diagnosis audio samples for session={session_id}, midi_expected={midi_expected}")
    except Exception as e:
        print(f"⚠️ Failed to upload diagnosis audio samples: {e}")

def safe_json_default(obj):
    """Convertit proprement les objets non sérialisables en JSON."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return str(obj)

@router.websocket("/ws")
async def ws_diagnosis(ws: WebSocket):
    await ws.accept()
    print("✅ Client connected to /diag/ws")

    try:
        while True:
            msg = await ws.receive()

            # --- PING/PONG ---
            if msg["type"] == "websocket.receive" and "text" in msg:
                text = msg["text"]
                if text == "ping":
                    start = time.time()
                    await ws.send_text("pong")
                    latency = (time.time() - start) * 1000
                    await ws.send_text(f"latency:{latency:.2f}ms")
                    continue

            # --- AUDIO ---
            if msg["type"] == "websocket.receive" and "bytes" in msg:
                data = msg["bytes"]

                # 1️⃣ Extraire header JSON + données audio
                meta_len = struct.unpack("<I", data[:4])[0]
                meta_bytes = data[4:4 + meta_len]
                audio_bytes = data[4 + meta_len:]

                meta = json.loads(meta_bytes.decode("utf-8"))
                note_expected = meta["note_expected"]
                reference, a4 = resolve_reference(meta)
                expected_freq = midi_to_freq(note_expected, a4)
                expected_note_name = freq_to_note(expected_freq, a4)
                diagnosis_mode = (meta.get("diagnosis_mode") or "full_chromatic").lower()
                sequence_policy = (meta.get("sequence_policy") or "strict_order").lower()
                # --- Choix stratégie F0 selon le mode de diag ---
                use_partitioned = sequence_policy in ("guided_flexible", "free_sampling")
                use_informed = not use_partitioned

                print(
                    f"🎯 diagnosis_mode={diagnosis_mode} | "
                    f"sequence_policy={sequence_policy} | "
                    f"use_informed_expected={use_informed} | "
                    f"use_uninformed_partitioned={use_partitioned}"
                )

                # --- Infos piano transmises ---
                piano_meta = meta.get("piano", {}) or {}
                piano_id = piano_meta.get("id")
                piano_type = (piano_meta.get("type") or "upright").lower()
                piano_era = (piano_meta.get("era") or "").lower()

                if not piano_era and piano_meta.get("year"):
                    piano_era = infer_era_from_year(piano_meta["year"])

                if piano_type not in ("upright", "grand"):
                    piano_type = "upright"
                if piano_era not in ("antique", "vintage", "modern"):
                    piano_era = "modern"

                streams_meta = meta.get("streams")

                # --- Extraction des signaux audio ---
                signals = []
                if streams_meta:
                    offset = 0
                    for s_meta in streams_meta:
                        sr = s_meta.get("sample_rate", meta.get("sample_rate", 48000))
                        length = s_meta["length"]
                        raw = audio_bytes[offset: offset + length * 4]
                        offset += length * 4
                        sig = np.frombuffer(raw, dtype=np.float32).copy()
                        signals.append((sr, sig, s_meta))
                else:
                    sr = meta.get("sample_rate", 48000)
                    sig = np.frombuffer(audio_bytes, dtype=np.float32).copy()
                    signals.append((sr, sig, {"stream": 0}))

                if not signals:
                    await ws.send_text(json.dumps({
                        "type": "error",
                        "error": "No valid audio streams"
                    }))
                    continue

                # 2️⃣ Analyse de chaque flux
                results = []
                analysis_ms = []
                for i, (sr, sig, meta_stream) in enumerate(signals):
                    dur = len(sig) / sr
                    try:
                        started = time.perf_counter()
                        res: NoteAnalysisResult = analyze_note(
                            note_name=expected_note_name,
                            expected_freq=expected_freq,
                            signal=sig,
                            sr=sr,
                            compute_inharm=meta.get("compute_inharm", False),
                            piano_type=piano_type,
                            era=piano_era,
                            use_informed_expected=use_informed,
                            use_uninformed_partitioned=use_partitioned,
                            yin_partition_mode="cents_250",
                            yin_target_width_oct=1.0,
                            yin_max_depth=5,
                            a4=a4,
                        )
                        analysis_ms.append(1000 * (time.perf_counter() - started))
                        results.append({
                            "stream_index": i,
                            "duration_s": dur,
                            "samples": len(sig),
                            "sample_rate": sr,
                            "analysis": res.model_dump(),
                        })
                    except Exception as e:
                        if len(analysis_ms) == i:
                            analysis_ms.append(1000 * (time.perf_counter() - started))
                        results.append({
                            "stream_index": i,
                            "error": f"{type(e).__name__}: {e}",
                        })

                # 3️⃣ Sélection du meilleur flux (confiance max)
                best, best_score = None, -1.0
                best_stream_index = None

                for r in results:
                    a = r.get("analysis")
                    if not a:
                        continue
                    g = a.get("guessed_note")
                    conf = g.get("confidence", 0.0) if g else 0.0
                    if conf > best_score:
                        best_score = conf
                        best = a
                        best_stream_index = r.get("stream_index")

                # 4️⃣ Construction du payload de réponse (SLIM)
                measurement = build_measurement(
                    best, midi=note_expected, reference=reference,
                    expected_freq_hz=expected_freq, mic_stream_id=str(best_stream_index),
                ) if best and reference is not None else None
                best_slim = slim_note_analysis(best) if best else None
                # payload = {
                #     "type": "analysis",
                #     "midi": note_expected,
                #     "noteName": best.get("note_name") if best else None,
                #     **(best or {}),
                #     "piano": {
                #         "id": piano_id,
                #         "type": piano_type,
                #         "era": piano_era,
                #     },
                #     "streams_debug": results,  # ⚠️ retirer en production
                # }

                payload = {
                    "type": "analysis",
                    "midi": note_expected,
                    "noteName": best_slim.get("note_name") if best_slim else None,
                    **(best_slim or {}),
                    "reference": reference.model_dump() if reference is not None else None,
                    "expected_freq_hz": expected_freq,
                    "measurement": measurement.model_dump(mode="json", exclude_none=True) if measurement else None,
                    "piano": {
                        "id": piano_id,
                        "type": piano_type,
                        "era": piano_era,
                    },
                    # ⚠️ debug uniquement — à supprimer en prod
                    # "streams_debug": results,
                }

                await ws.send_text(json.dumps(payload, default=safe_json_default))
                # 🔥 Push event to SSE live stream too for slave remote clients
                # 📌 on flatten l’event :
                event = {
                    "type": "analysis",
                    "session_id": meta.get("sessionId"),
                    "midi": note_expected,
                    "payload": payload   # ⬅️ intègre tout dedans
                }
                await publish_event(event)
                engine_compare.schedule(
                    signals,
                    engine_compare.Request(
                        midi=note_expected, expected_freq=expected_freq, policy=sequence_policy,
                        reference=reference, a4=a4, piano_type=piano_type, era=piano_era,
                        compute_inharm=meta.get("compute_inharm", False), session_id=meta.get("sessionId"),
                    ),
                    results, analysis_ms,
                )
                asyncio.create_task(
                    _upload_diag_audio_batch_background(
                        session_id=meta.get("sessionId"),
                        midi_expected=note_expected,
                        diagnosis_mode=diagnosis_mode,
                        sequence_policy=sequence_policy,
                        piano_meta={
                            "id": piano_id,
                            "type": piano_type,
                            "era": piano_era,
                        },
                        signals=signals,
                        results=results,
                        best_stream_index=best_stream_index,
                        expected_note_name=expected_note_name,
                    )
                )
                continue

            if msg["type"] == "websocket.disconnect":
                print("❌ Client disconnected from /diag/ws")
                break

    except WebSocketDisconnect as e:
        print(f"❌ Client disconnected from /diag/ws -exception: {e}")


