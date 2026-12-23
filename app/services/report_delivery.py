"""One private pair of PDFs per finished Studio session.

The reservation is made under the session row lock. No network operation runs
inside that transaction. Only the email worker can acknowledge SMTP delivery.
"""

import asyncio
import base64
from datetime import datetime, timezone
import logging
import math
import os
from uuid import uuid4

import httpx
from tortoise.transactions import in_transaction

from ..tuning.store import compute_and_store
from ..utils.reference import session_reference

logger = logging.getLogger(__name__)
DELIVERY = "report_delivery"
RENDER_URL = "http://pytune_pdf_renderer:8011/render/diagnosis"
NOTE_FIELDS = ("midi", "take", "f0", "confidence", "B_estimate", "analysis_version", "engine")


def client_data(data):
    """Delivery state is server-owned, including for sessions created by older clients."""
    return {k: v for k, v in (data or {}).items() if k != DELIVERY}


def reserve(session, *, confirmed, lang, manual=False):
    """Caller owns the row lock. A stale producer is fenced off by a new request ID."""
    now = datetime.now(timezone.utc)
    data = session.data or {}
    previous = data.get(DELIVERY)
    if previous:
        if not manual or previous.get("status") not in {"failed", "unconfirmed", "pending", "incomplete"}:
            return None
        if previous["status"] == "pending":
            since = datetime.fromisoformat(previous["updated_at"])
            if (now - since).total_seconds() < 180:
                return None

    delivery = {
        "status": "pending" if confirmed else "unconfirmed",
        "lang": "fr" if (lang or "").lower().split("-")[0] == "fr" else "en",
        "updated_at": now.isoformat(),
    }
    if confirmed:
        delivery["request_id"] = str(uuid4())
    session.data = {**data, DELIVERY: delivery}
    return delivery.get("request_id")


def _pick(data, *fields):
    return {key: data[key] for key in fields if key in data} if isinstance(data, dict) else {}


def _finite(value):
    # JSON booleans are not measurements. Integers must survive the trip to JS.
    return (type(value) is int and abs(value) < 2**53) or (type(value) is float and math.isfinite(value))


def _rank(value):
    return type(value) is int and 0 < value < 2**53


def _measured_partials(spectrum):
    """Keep actual peaks only. A legacy frequency array cannot tell us the ranks."""
    peaks = {}
    for item in spectrum:
        if not isinstance(item, dict) or item.get("source") != "measured":
            continue
        rank, freq = item.get("k"), item.get("freq_hz")
        if not _rank(rank) or rank in peaks or not _finite(freq) or freq <= 0:
            continue
        peak = {"k": rank, "freq_hz": freq, "source": "measured"}
        amp, snr = item.get("amp"), item.get("snr_db")
        if _finite(amp) and 0 <= amp <= 1:
            peak["amp"] = amp
        if _finite(snr):
            peak["snr_db"] = snr
        peaks[rank] = peak
    return list(peaks.values())


def _report_note(row):
    note = _pick(row, *NOTE_FIELDS)
    spectrum = row.get("partials_v1")
    if spectrum is None:
        spectrum = row.get("partials")
    if isinstance(spectrum, list):
        note["partial_count"] = len(spectrum)
        if peaks := _measured_partials(spectrum):
            note["partials_v1"] = peaks

    note["reference"] = _pick(row.get("reference"), "midi_range", "a4_hz", "temperament_code") or None
    fit = _pick(row.get("b_fit"), "B", "status", "n_partials", "ranks_used")
    ranks = fit.pop("ranks_used", None)
    if isinstance(ranks, list):
        fit["ranks_used"] = list(dict.fromkeys(k for k in ranks if _rank(k)))
    note["b_fit"] = fit or None

    unison = _pick(row.get("unison"), "detected_n_components", "beat_hz_estimate", "confidence", "components_f0_band")
    band = unison.pop("components_f0_band", None)
    if isinstance(band, list) and band:
        # The DSP computes the beat from the first two peaks in amplitude order.
        # Dropping one invalid peak could silently associate a different pair.
        freqs = [p.get("freq") if isinstance(p, dict) else None for p in band[:3]]
        if all(_finite(hz) and hz > 0 for hz in freqs):
            unison["components_f0_band"] = [{"freq": hz} for hz in freqs]
    note["unison"] = unison or None
    return note


class IncompleteSession(ValueError):
    """Studio finished while one or more note writes were still in flight."""


async def active_notes(session, model):
    expected = (session.data or {}).get("completed_notes")
    # The HTTP close must not wait for the last take. Retry only the read in
    # the background, then let the owner request another check explicitly.
    for delay in (0, 0.5, 1, 2, 4):
        if delay:
            await asyncio.sleep(delay)
        notes = await model.filter(session_id=session.id, is_active=True).order_by("midi").values(
            *NOTE_FIELDS, "b_fit", "unison", "reference", "partials_v1", "partials",
        )
        if type(expected) is int and len({n["midi"] for n in notes}) < expected:
            continue
        if not notes:
            raise ValueError("Empty session")
        return notes
    raise IncompleteSession()


async def report_data(session):
    """Rebuild the Studio view from owned rows, never from a browser-supplied report."""
    from pytune_data.models import DiagnosisNote, UserPianoModel

    piano = await UserPianoModel.filter(
        id=session.pianomodel_user_id, user_id=session.user_id,
    ).select_related("manufacturer").first()
    if not piano:
        raise ValueError("Piano unavailable")

    notes = [_report_note(row) for row in await active_notes(session, DiagnosisNote)]

    ref = session_reference(session.data, stored=session.reference)
    profile = None
    if os.getenv("PYTUNE_STRETCH_PROFILE_ENABLED") == "1":
        try:
            result, _ = await compute_and_store(session)
            profile = result.model_dump(mode="json")
        except ValueError:
            # Like the interactive view, retain the readings if no valid curve can be fitted.
            logger.warning("Diagnosis report without tuning profile")
    return {
        "session": {
            "id": session.id, "uuid": str(session.uuid), "status": int(session.status),
            "data": _pick(session.data, "diagnosis_mode", "completed_notes", "finished_at"),
            "reference": ref.model_dump(mode="json") if ref else None,
            "created_at": session.created_at.isoformat(), "updated_at": session.updated_at.isoformat(),
        },
        "piano": {
            "manufacturer_name": piano.manufacturer.company if piano.manufacturer else None,
            "model_name": piano.model_name, "manufacture_year": piano.manufacture_year,
            "number_of_notes": piano.keys, "serial_number": piano.serial_number,
        },
        "notes": notes, "profile": profile, "profileUnavailable": profile is None,
    }


async def render_attachments(data, lang):
    secret = os.environ.get("PDF_INTERNAL_SECRET")
    if not secret:
        raise RuntimeError("Renderer unavailable")
    async with httpx.AsyncClient(timeout=55, trust_env=False, follow_redirects=False) as client:
        response = await client.post(RENDER_URL, json={"data": data, "lang": lang},
                                     headers={"X-PDF-Secret": secret})
        response.raise_for_status()
        result = response.json()
    sizes = []
    for edition in ("owner", "technical"):
        pdf = base64.b64decode(result[edition], validate=True)
        if not pdf.startswith(b"%PDF-") or not pdf.rstrip().endswith(b"%%EOF") or len(pdf) > 2 * 1024**2:
            raise ValueError("Invalid PDF")
        sizes.append(len(pdf))
    if sum(sizes) > 2_800_000:
        raise ValueError("Attachments exceed queue limit")
    return {key: result[key] for key in ("owner", "technical")}


def enqueue(session_id, request_id, attachments):
    from pytune_helpers_messaging.email_celery import email_celery

    # No destination or credentials in the task. Hide the PDF contents from Celery events.
    email_celery.send_task(
        "email_tasks.send_diagnosis_report", queue="email_tasks_queue",
        kwargs={"session_id": session_id, "request_id": request_id, **attachments},
        argsrepr="()", kwargsrepr="<private diagnosis report>", ignore_result=True, expires=180,
        retry=False,
    )


async def prepare_delivery(session_id, request_id):
    """Failure must not undo the diagnosis. A manual retry uses a fresh reservation."""
    from pytune_data.models import DiagnosisSession, DiagnosisSessionStatus

    try:
        session = await DiagnosisSession.get(id=session_id)
        state = (session.data or {}).get(DELIVERY, {})
        if state.get("request_id") != request_id or state.get("status") != "pending":
            return
        if session.status != DiagnosisSessionStatus.FINISHED:
            raise ValueError("Session unavailable")
        async with asyncio.timeout(90):
            data = await report_data(session)
            attachments = await render_attachments(data, state["lang"])
            await asyncio.to_thread(enqueue, session_id, request_id, attachments)
    except Exception as error:
        # A broker timeout can race a successful claim. Never overwrite the worker's result.
        logger.warning("Diagnosis report preparation failed (%s)", type(error).__name__)
        async with in_transaction() as db:
            session = await DiagnosisSession.select_for_update(using_db=db).get_or_none(id=session_id)
            state = (session.data or {}).get(DELIVERY, {}) if session else {}
            if state.get("request_id") == request_id and state.get("status") == "pending":
                status = "incomplete" if isinstance(error, IncompleteSession) else "failed"
                state.update(status=status, updated_at=datetime.now(timezone.utc).isoformat())
                await session.save(using_db=db, update_fields=["data"])
