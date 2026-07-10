from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType


logger = logging.getLogger(__name__)

AI_OFFICE_INTERNAL_INGEST_URL = "http://127.0.0.1:18080/api/internal/telegram-task-runs"
_PROFILE_AGENT_IDS = {
    "default": "personal_assistant",
    "researcher": "researcher",
}


def _as_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _platform_value(value: object) -> str:
    return str(getattr(value, "value", value) or "").lower()


def _active_profile_name() -> str:
    try:
        from hermes_cli.profiles import get_active_profile_name

        return str(get_active_profile_name() or "default")
    except Exception:
        return "default"


def _agent_id_for_event(event: MessageEvent) -> str | None:
    source = getattr(event, "source", None)
    source_profile = getattr(source, "profile", None)
    profile_name = str(source_profile or _active_profile_name()).strip().lower()
    return _PROFILE_AGENT_IDS.get(profile_name)


def _telegram_user_payload(event: MessageEvent) -> dict[str, Any] | None:
    raw_user = getattr(getattr(event, "raw_message", None), "from_user", None)
    source = getattr(event, "source", None)
    telegram_id = _as_int(getattr(raw_user, "id", None) or getattr(source, "user_id", None))
    if telegram_id is None:
        return None

    return {
        "id": telegram_id,
        "username": getattr(raw_user, "username", None),
        "first_name": getattr(raw_user, "first_name", None) or getattr(source, "user_name", None),
        "last_name": getattr(raw_user, "last_name", None),
        "language_code": getattr(raw_user, "language_code", None),
    }


def build_telegram_task_run_payload(
    event: MessageEvent,
    *,
    input_text: str,
    output_text: str | None,
    status: str,
    error_message: str | None,
) -> dict[str, Any] | None:
    source = getattr(event, "source", None)
    if source is None or _platform_value(getattr(source, "platform", None)) != Platform.TELEGRAM.value:
        return None
    if getattr(event, "message_type", None) != MessageType.TEXT:
        return None

    agent_id = _agent_id_for_event(event)
    chat_id = _as_int(getattr(source, "chat_id", None))
    message_id = _as_int(getattr(event, "message_id", None) or getattr(source, "message_id", None))
    telegram_user = _telegram_user_payload(event)
    text = str(input_text or "")
    if agent_id is None or chat_id is None or message_id is None or telegram_user is None or not text.strip():
        return None

    return {
        "agent_id": agent_id,
        "telegram_user": telegram_user,
        "chat_id": chat_id,
        "message_id": message_id,
        "input_text": text,
        "output_text": None if output_text is None else str(output_text),
        "status": status,
        "error_message": None if error_message is None else str(error_message),
        "runtime_metadata": {"provider": "hermes", "route": "telegram_gateway"},
    }


def record_ai_office_history(payload: dict[str, Any]) -> bool:
    token = os.environ.get("AI_OFFICE_INTERNAL_INGEST_TOKEN")
    if not token:
        return False

    request = urllib.request.Request(
        os.environ.get("AI_OFFICE_INTERNAL_INGEST_URL") or AI_OFFICE_INTERNAL_INGEST_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-AI-Office-Internal-Token": token,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5):
            return True
    except Exception as exc:
        logger.debug("AI Office history ingest failed: %s", type(exc).__name__)
        return False


def record_telegram_task_run(
    event: MessageEvent,
    *,
    input_text: str,
    output_text: str | None,
    status: str,
    error_message: str | None,
) -> bool:
    payload = build_telegram_task_run_payload(
        event,
        input_text=input_text,
        output_text=output_text,
        status=status,
        error_message=error_message,
    )
    if payload is None:
        return False
    return record_ai_office_history(payload)
