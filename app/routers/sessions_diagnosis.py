# pytune_diagnosis/sessions_diagnosis.py
import logging

from fastapi import APIRouter, Depends, HTTPException, Response
from tortoise.exceptions import DoesNotExist
from pytune_auth_common.models.schema import UserOut
from pytune_auth_common.services.auth_checks import get_current_user
from pytune_data.models import (
    DiagnosisSession,
    DiagnosisTuningProfile,
    DiagnosisNote,
    DiagnosisSessionStatus,
    User,
    UserPianoModel
)

from pytune_data.schemas import (
    CreateSessionRequest, 
    UpdateSessionStatusRequest, 
    UpdateSessionStatusRequest,
    AddNoteRequest
)
from typing import List, Optional
from pytune_dsp.types.contract_v1 import TuningProfile
from ..contract.measurement import MeasurementPayload, note_create_kwargs
from ..tuning.store import compute_and_store, require_tuning_profile
from ..utils.reference import session_create_kwargs, session_reference

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/sessions", tags=["diagnosis-sessions"])
# -----------------------------
# Routes CRUD Session
# -----------------------------
@router.post("/", summary="Create a new diagnosis session")
async def create_session(
    req: CreateSessionRequest,
    user_out: UserOut = Depends(get_current_user)
):
    user = await User.get(id=user_out.id)

    existing = await DiagnosisSession.filter(
        user=user,
        pianomodel_user_id=req.pianomodel_user_id,
        status__in=[
            DiagnosisSessionStatus.CREATED,
            DiagnosisSessionStatus.RUNNING,
        ]
    ).order_by("-id").first()

    if existing:
        if existing.status == DiagnosisSessionStatus.RUNNING:
            return {
                "session_id": existing.id,
                "status": existing.status.name,
                "reused": True
            }

        if existing.status == DiagnosisSessionStatus.CREATED:
            await existing.delete()

    session = await DiagnosisSession.create(
        user=user,
        pianomodel_user_id=req.pianomodel_user_id,
        status=DiagnosisSessionStatus.CREATED,
        **session_create_kwargs(req.data),
    )

    return {
        "session_id": session.id,
        "status": session.status.name,
        "reused": False
    }

@router.get("/", summary="List diagnosis sessions for current user")
async def list_user_sessions(
    user_out: UserOut = Depends(get_current_user),
    pianomodel_user_id: Optional[int] = None,
    active_only: bool = False,
    latest: bool = False,
    limit: int = 50
):
    """
    Flexible session listing:
    - /sessions → all sessions
    - /sessions?active_only=true → active only
    - /sessions?pianomodel_user_id=12 → for specific piano
    - /sessions?active_only=true&pianomodel_user_id=12 → active for that piano
    - /sessions?latest=true → return only the latest session (with filters)
    """
    user = await User.get(id=user_out.id)

    qs = DiagnosisSession.filter(user=user)

    # Filter by piano
    if pianomodel_user_id:
        qs = qs.filter(pianomodel_user_id=pianomodel_user_id)

    # Filter active sessions only
    if active_only:
        active_statuses = [
            DiagnosisSessionStatus.CREATED,
            DiagnosisSessionStatus.RUNNING
        ]
        qs = qs.filter(status__in=active_statuses)

    # Order newest first
    qs = qs.order_by("-id")

    # Return only the latest if requested
    if latest:
        session = await qs.first()
        return session

    # Otherwise return a list
    sessions = await qs.limit(limit)
    return sessions


@router.get("/{session_id}", summary="Get diagnosis session metadata")
async def get_session(session_id: int, user_out: UserOut = Depends(get_current_user)):
    try:
        user = await User.get(id=user_out.id)
        session = await DiagnosisSession.get(id=session_id, user=user)
        return session
    except DoesNotExist:
        raise HTTPException(404, "Session not found")


@router.patch("/{session_id}", summary="Update session status or data")
async def update_session(
    session_id: int,
    req: UpdateSessionStatusRequest,
    user_out: UserOut = Depends(get_current_user)
):
    try:
        user = await User.get(id=user_out.id)
        session = await DiagnosisSession.get(id=session_id, user=user)
    except DoesNotExist:
        raise HTTPException(404, "Session not found")

    session.status = req.status
    if req.data:
        session.data = {**(session.data or {}), **req.data}
    await session.save()

    return {"ok": True, "status": session.status.name}


@router.delete("/{session_id}", summary="Cancel/Delete a diagnosis session")
async def delete_session(session_id: int, user_out: UserOut = Depends(get_current_user)):
    try:
        user = await User.get(id=user_out.id)
        session = await DiagnosisSession.get(id=session_id, user=user)
    except DoesNotExist:
        raise HTTPException(404, "Session not found")

    session.status = DiagnosisSessionStatus.CANCELLED
    await session.save()
    return {"ok": True}
    

# -----------------------------
# Routes NOTES (= résultat par note)
# -----------------------------

class AddNoteV1Request(AddNoteRequest):
    measurement: MeasurementPayload | None = None


@router.post("/{session_id}/notes", summary="Add a diagnostic note")
async def add_note(
    session_id: int,
    req: AddNoteV1Request,
    user_out: UserOut = Depends(get_current_user)
):
    try:
        user = await User.get(id=user_out.id)
        session = await DiagnosisSession.get(id=session_id, user=user)
        if req.measurement is not None:
            reference = req.measurement.reference
            low, high = reference.midi_range
            if not low <= req.midi <= high:
                raise HTTPException(422, "MIDI outside measurement reference range")
            if reference != session_reference(session.data, stored=session.reference):
                logger.warning("reference_mismatch session_id=%s midi=%s", session_id, req.midi)
        if session.status == DiagnosisSessionStatus.CREATED:
            session.status = DiagnosisSessionStatus.RUNNING
            await session.save()
    except DoesNotExist:
        raise HTTPException(404, "Session not found")

    note = await DiagnosisNote.create(**note_create_kwargs(req, session))

    # pass-thru to websocket if needed ???
    return {"ok": True, "note_id": note.id}


@router.get("/{session_id}/notes", summary="List notes for a diagnosis session")
async def list_notes(session_id: int, user_out: UserOut = Depends(get_current_user)):
    try:
        user = await User.get(id=user_out.id)
        session = await DiagnosisSession.get(id=session_id, user=user)
    except DoesNotExist:
        raise HTTPException(404, "Session not found")

    notes = await DiagnosisNote.filter(session=session).order_by("midi")
    return notes


@router.post(
    "/{session_id}/tuning-profile",
    dependencies=[Depends(require_tuning_profile)],
    response_model=TuningProfile,
    responses={201: {"model": TuningProfile}},
)
async def post_tuning_profile(
    session_id: int, response: Response, user_out: UserOut = Depends(get_current_user),
):
    session = await get_session(session_id, user_out)
    try:
        profile, created = await compute_and_store(session)
    except DoesNotExist:
        raise HTTPException(404, "Session not found")
    response.status_code = 201 if created else 200
    return profile


@router.get(
    "/{session_id}/tuning-profile",
    dependencies=[Depends(require_tuning_profile)],
    response_model=TuningProfile,
)
async def get_tuning_profile(session_id: int, user_out: UserOut = Depends(get_current_user)):
    session = await get_session(session_id, user_out)
    current = await DiagnosisTuningProfile.filter(session_id=session.id, is_current=True).first()
    if current is None:
        raise HTTPException(404, "Tuning profile not found")
    return TuningProfile.model_validate(current.profile)
