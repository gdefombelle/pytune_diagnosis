"""Diagnostic mail reservation, no real queue, network or database."""
import asyncio
from base64 import b64encode
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.report_delivery import (
    DELIVERY, IncompleteSession, active_notes, client_data, reserve, render_attachments,
)


def test_server_controls_delivery_and_uses_studio_language():
    other = {"finished_at": "2026-12-23", "reference": {"a4_hz": 440}}
    session = SimpleNamespace(data=client_data({**other, DELIVERY: {"status": "sent"}}))
    assert session.data == other
    task = reserve(session, confirmed=True, lang="FR-ca")
    assert task
    assert session.data[DELIVERY]["status"] == "pending"
    assert session.data[DELIVERY]["lang"] == "fr"
    assert session.data[DELIVERY]["request_id"] == task
    session.data.update(client_data({DELIVERY: None}))
    assert reserve(session, confirmed=True, lang="en", manual=True) is None
    assert session.data[DELIVERY]["request_id"] == task
    assert client_data(session.data) == other


@pytest.mark.parametrize("state", ["unknown", "sent"])
def test_worker_claim_is_final_even_after_timeout(state):
    previous = {"status": state, "updated_at": "2000-01-01T00:00:00+00:00"}
    session = SimpleNamespace(data={DELIVERY: previous})
    for manual in (True, False):
        assert not reserve(session, confirmed=True, lang="fr", manual=manual)
        assert session.data[DELIVERY] is previous


def test_unconfirmed_or_failed_require_explicit_retry():
    session = SimpleNamespace(data={})
    assert not reserve(session, confirmed=False, lang="fr")
    assert session.data[DELIVERY]["status"] == "unconfirmed"
    assert not reserve(session, confirmed=True, lang="fr")
    first = reserve(session, confirmed=True, lang="en", manual=True)
    assert first
    session.data[DELIVERY]["status"] = "failed"
    assert not reserve(session, confirmed=True, lang="fr")
    second = reserve(session, confirmed=True, lang="en", manual=True)
    assert second and second != first
    session.data[DELIVERY]["updated_at"] = (datetime.now(timezone.utc) - timedelta(minutes=4)).isoformat()
    third = reserve(session, confirmed=True, lang="en", manual=True)
    assert third and third != second


def test_both_pdfs_or_nothing(monkeypatch):
    monkeypatch.setenv("PDF_INTERNAL_SECRET", "fixture")
    pdf = b64encode(b"%PDF-1.7\n%%EOF").decode()
    response = MagicMock()
    client = AsyncMock()
    client.post.return_value = response
    connection = MagicMock()
    connection.__aenter__.return_value = client
    monkeypatch.setattr("httpx.AsyncClient", lambda **kwargs: connection)
    response.json.return_value = {"owner": pdf, "technical": pdf, "extra": "never sent"}
    assert asyncio.run(render_attachments({}, "fr")) == {"owner": pdf, "technical": pdf}
    assert client.post.call_args.kwargs["headers"] == {"X-PDF-Secret": "fixture"}
    for broken in ("", "not-base64", b64encode(b"%PDF-1.7").decode()):
        response.json.return_value = {"owner": pdf, "technical": broken}
        with pytest.raises(ValueError):
            asyncio.run(render_attachments({}, "en"))


def test_wait_for_active_keys_and_never_send_a_partial_snapshot(monkeypatch):
    session = SimpleNamespace(id=12, data={"completed_notes": 2})
    model = MagicMock()
    query = model.filter.return_value.order_by.return_value
    duplicate = [{"midi": 60}, {"midi": 60}]
    complete = [{"midi": 60}, {"midi": 61}]
    query.values = AsyncMock(side_effect=[duplicate, complete])
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    assert asyncio.run(active_notes(session, model)) == complete
    model.filter.assert_called_with(session_id=12, is_active=True)
    sleep.assert_awaited_once()
    query.values = AsyncMock(return_value=duplicate)
    with pytest.raises(IncompleteSession):
        asyncio.run(active_notes(session, model))
    session.data[DELIVERY] = {"status": "incomplete"}
    assert not reserve(session, confirmed=True, lang="fr")
    assert reserve(session, confirmed=True, lang="fr", manual=True)


def test_no_notes_no_email():
    session = SimpleNamespace(id=12, data={})
    model = MagicMock()
    model.filter.return_value.order_by.return_value.values = AsyncMock(return_value=[])
    with pytest.raises(ValueError, match="Empty session"):
        asyncio.run(active_notes(session, model))
