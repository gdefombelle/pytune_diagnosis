"""Lecture des prises du diagnostic et adaptation au solveur v1."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pytune_dsp.tuning.inputs import NoteInput, SolverInput, normalize_offsets
from pytune_dsp.types.contract_v1 import DiagnosisReference

from ..utils.reference import session_reference

if TYPE_CHECKING:
    from pytune_data.models import DiagnosisNote, DiagnosisSession
    from tortoise.backends.base.client import BaseDBAsyncClient


_NOTE_INDEX = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def note_input(note: DiagnosisNote) -> NoteInput:
    f0 = note.f0
    partials = {}
    if f0 is not None and math.isfinite(f0) and f0 > 0:
        for partial in getattr(note, "partials_v1", None) or ():
            if partial.get("source") != "measured":
                continue
            k, freq = partial["k"], partial["freq_hz"]
            if k > 0 and math.isfinite(freq) and freq > 0:
                partials[k] = 1200 * math.log2(freq / (k * f0))

    fit = getattr(note, "b_fit", None)
    return NoteInput(
        midi=note.midi, take=note.take, is_active=note.is_active,
        f1_hz=f0, f1_confidence=note.confidence,
        b=fit.get("B") if fit is not None else note.B_estimate,
        b_rms_cents=fit.get("rms_cents") if fit is not None else None,
        b_status=fit["status"] if fit is not None else "weak",
        b_n_partials=fit.get("n_partials") if fit is not None else None,
        measured_partials=partials, legacy=fit is None,
    )


async def temperament_offsets(code: str, db: BaseDBAsyncClient) -> tuple[float, ...] | None:
    if code == "equal_temperament":
        return (0.0,) * 12
    rows = await db.execute_query_dict(
        """
        SELECT t.note_order, o.note_index, o.note_name, o.offset_cents
        FROM temperament_library t
        JOIN temperament_note_offsets o ON o.temperament_id = t.id
        WHERE t.code = $1
        ORDER BY o.note_index
        """,
        [code],
    )
    if len(rows) != 12:
        return None
    offsets = {}
    for row in rows:
        index = (row["note_index"] if row["note_order"] == "C"
                 else _NOTE_INDEX.get(row["note_name"]))
        if index not in range(12) or index in offsets or row["offset_cents"] is None:
            return None
        value = float(row["offset_cents"])
        if not math.isfinite(value):
            return None
        offsets[index] = value
    return normalize_offsets(tuple(offsets[i] for i in range(12)))


async def solver_input(session: DiagnosisSession, notes: list[DiagnosisNote],
                       db: BaseDBAsyncClient) -> tuple[SolverInput, set[str]]:
    warnings = set()
    reference = session_reference(session.data, stored=getattr(session, "reference", None))
    if reference is None:
        reference = DiagnosisReference(a4_hz=440, temperament_code="equal_temperament", midi_range=[21, 108])
        warnings.add("legacy_session")

    data = session.data if isinstance(session.data, dict) else {}
    stretch = data.get("stretch_profile")
    code = stretch.get("profile_code") if isinstance(stretch, dict) else None
    code = code or data.get("selected_stretch_profile")
    if code == "custom":
        warnings.add("custom_profile_ignored")
    takes = tuple(note_input(note) for note in notes)
    if any(note.legacy for note in takes):
        warnings.add("legacy_session")
    return SolverInput(
        session_uuid=str(session.uuid), reference=reference,
        temperament_offsets=await temperament_offsets(reference.temperament_code, db),
        interval_profile=code if code in ("balanced", "gentle", "wide") else "balanced",
        notes=takes,
    ), warnings


async def load_input(session: DiagnosisSession, db: BaseDBAsyncClient) -> tuple[SolverInput, set[str]]:
    from pytune_data.models import DiagnosisNote

    notes = await DiagnosisNote.filter(session_id=session.id).using_db(db).only(
        "midi", "take", "is_active", "f0", "confidence", "b_fit", "B_estimate", "partials_v1",
    ).order_by("midi", "take")
    return await solver_input(session, notes, db)
