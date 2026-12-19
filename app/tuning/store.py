"""Calcul et versionnement du profil courant d'une session de diagnostic."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from fastapi import HTTPException
from tortoise.transactions import in_transaction

from pytune_dsp.tuning.profile import build_tuning_profile
from pytune_dsp.types.contract_v1 import TuningProfile

from .inputs_from_db import load_input

if TYPE_CHECKING:
    from pytune_data.models import DiagnosisSession, DiagnosisTuningProfile


def require_tuning_profile() -> None:
    if os.getenv("PYTUNE_STRETCH_PROFILE_ENABLED") != "1":
        raise HTTPException(status_code=404, detail="Not Found")


def needs_insert(current: DiagnosisTuningProfile | None, profile: TuningProfile) -> bool:
    if current is None or current.params_hash != profile.algorithm.params_hash:
        return True
    previous = {k: v for k, v in current.profile.items() if k != "computed_at"}
    return previous != profile.model_dump(mode="json", exclude={"computed_at"})


async def compute_and_store(session: DiagnosisSession) -> tuple[TuningProfile, bool]:
    from pytune_data.models import DiagnosisSession, DiagnosisTuningProfile

    async with in_transaction() as db:
        # Même verrou que le déclencheur d'attribution des prises. Relire la
        # référence et les options après acquisition du verrou.
        locked = await DiagnosisSession.select_for_update(using_db=db).get(
            id=session.id, user_id=session.user_id,
        )
        inp, warnings = await load_input(locked, db)
        profile = build_tuning_profile(inp, extra_warnings=warnings)
        current = await DiagnosisTuningProfile.filter(
            session_id=locked.id, is_current=True,
        ).using_db(db).first()
        if not needs_insert(current, profile):
            return TuningProfile.model_validate(current.profile), False

        if current is not None:
            current.is_current = False
            await current.save(using_db=db, update_fields=["is_current"])
        await DiagnosisTuningProfile.create(
            using_db=db, session_id=locked.id, schema_version=1,
            computed_at=profile.computed_at, algorithm_name=profile.algorithm.name,
            algorithm_version=profile.algorithm.version, params_hash=profile.algorithm.params_hash,
            quality_level=profile.quality.level, profile=profile.model_dump(mode="json"), is_current=True,
        )
        return profile, True
