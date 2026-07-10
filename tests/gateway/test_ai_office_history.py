import asyncio
import json
import logging
import sys
import types
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource


class FakeTelegramUser:
    id = 424242
    username = "focussam"
    first_name = "Sam"
    last_name = "Focus"
    language_code = "ru"


class FakeTelegramMessage:
    from_user = FakeTelegramUser()


def _telegram_event(*, profile=None, message_type=MessageType.TEXT):
    return MessageEvent(
        text="  Полный запрос\nбез обрезки  ",
        message_type=message_type,
        source=SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="-100424242",
            chat_type="dm",
            user_id="424242",
            user_name="Sam Focus",
            message_id="98",
            profile=profile,
        ),
        raw_message=FakeTelegramMessage(),
        message_id="99",
    )


def test_build_payload_maps_default_profile_and_preserves_full_text(monkeypatch):
    from gateway import ai_office_history

    monkeypatch.setattr(ai_office_history, "_active_profile_name", lambda: "default")
    payload = ai_office_history.build_telegram_task_run_payload(
        _telegram_event(),
        input_text="  Полный запрос\nбез обрезки  ",
        output_text="  Полный ответ\nбез обрезки  ",
        status="succeeded",
        error_message=None,
    )

    assert payload == {
        "agent_id": "personal_assistant",
        "telegram_user": {
            "id": 424242,
            "username": "focussam",
            "first_name": "Sam",
            "last_name": "Focus",
            "language_code": "ru",
        },
        "chat_id": -100424242,
        "message_id": 99,
        "input_text": "  Полный запрос\nбез обрезки  ",
        "output_text": "  Полный ответ\nбез обрезки  ",
        "status": "succeeded",
        "error_message": None,
        "runtime_metadata": {"provider": "hermes", "route": "telegram_gateway"},
    }


@pytest.mark.parametrize(
    ("source_profile", "active_profile", "expected_agent_id"),
    [
        ("researcher", "default", "researcher"),
        (None, "researcher", "researcher"),
        ("default", "researcher", "personal_assistant"),
        ("fitness-trainer", "default", None),
        (None, "custom", None),
    ],
)
def test_payload_maps_only_supported_source_or_active_profiles(
    monkeypatch, source_profile, active_profile, expected_agent_id
):
    from gateway import ai_office_history

    monkeypatch.setattr(ai_office_history, "_active_profile_name", lambda: active_profile)
    payload = ai_office_history.build_telegram_task_run_payload(
        _telegram_event(profile=source_profile),
        input_text="Запрос",
        output_text="Ответ",
        status="succeeded",
        error_message=None,
    )

    if expected_agent_id is None:
        assert payload is None
    else:
        assert payload["agent_id"] == expected_agent_id


def test_payload_rejects_non_text_telegram_events(monkeypatch):
    from gateway import ai_office_history

    monkeypatch.setattr(ai_office_history, "_active_profile_name", lambda: "default")
    payload = ai_office_history.build_telegram_task_run_payload(
        _telegram_event(message_type=MessageType.PHOTO),
        input_text="Подпись к фото",
        output_text="Ответ",
        status="succeeded",
        error_message=None,
    )

    assert payload is None


def test_record_telegram_task_run_posts_with_token_and_five_second_timeout(monkeypatch):
    from gateway.ai_office_history import record_telegram_task_run

    calls = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return FakeResponse()

    monkeypatch.setenv("AI_OFFICE_INTERNAL_INGEST_TOKEN", "test-token")
    monkeypatch.setattr("gateway.ai_office_history._active_profile_name", lambda: "default")
    monkeypatch.setattr("gateway.ai_office_history.urllib.request.urlopen", fake_urlopen)

    assert record_telegram_task_run(
        _telegram_event(),
        input_text="Привет",
        output_text="Привет, чем помочь?",
        status="succeeded",
        error_message=None,
    ) is True

    assert len(calls) == 1
    request, timeout = calls[0]
    assert timeout == 5
    assert request.full_url == "http://127.0.0.1:18080/api/internal/telegram-task-runs"
    body = json.loads(request.data.decode("utf-8"))
    assert body["agent_id"] == "personal_assistant"
    assert body["chat_id"] == -100424242
    assert body["message_id"] == 99
    assert body["input_text"] == "Привет"
    assert body["output_text"] == "Привет, чем помочь?"
    assert body["status"] == "succeeded"
    assert request.headers["X-ai-office-internal-token"] == "test-token"


def test_ingest_failure_is_fail_open_and_does_not_log_content_or_token(
    monkeypatch, caplog
):
    from gateway.ai_office_history import record_ai_office_history

    def fail_urlopen(request, timeout):
        raise TimeoutError("request body contains private-input and private-token")

    monkeypatch.setenv("AI_OFFICE_INTERNAL_INGEST_TOKEN", "private-token")
    monkeypatch.setattr("gateway.ai_office_history.urllib.request.urlopen", fail_urlopen)

    with caplog.at_level(logging.DEBUG, logger="gateway.ai_office_history"):
        assert record_ai_office_history({"input_text": "private-input"}) is False

    log_text = caplog.text
    assert "TimeoutError" in log_text
    assert "private-input" not in log_text
    assert "private-token" not in log_text


async def _run_inline(func, *args, **kwargs):
    return func(*args, **kwargs)


@pytest.mark.asyncio
async def test_gateway_history_helper_is_fail_open(monkeypatch, caplog):
    import gateway.run as gateway_run
    from gateway.run import GatewayRunner

    calls = []

    def fake_record(event, *, input_text, output_text, status, error_message):
        calls.append((event, input_text, output_text, status, error_message))
        raise RuntimeError("private-input private-token")

    monkeypatch.setattr(gateway_run.asyncio, "to_thread", _run_inline)
    monkeypatch.setattr("gateway.ai_office_history.record_telegram_task_run", fake_record)
    runner = object.__new__(GatewayRunner)
    runner._background_tasks = set()
    event = _telegram_event()

    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        await runner._record_ai_office_history_after_turn(
            event,
            input_text="private-input",
            output_text=None,
            status="failed",
            error_message="failure",
        )
        tasks = list(runner._background_tasks)
        await asyncio.gather(*tasks)
        await asyncio.sleep(0)

    assert calls == [(event, "private-input", None, "failed", "failure")]
    assert not runner._background_tasks
    assert "RuntimeError" in caplog.text
    assert "private-input" not in caplog.text
    assert "private-token" not in caplog.text


@pytest.mark.asyncio
async def test_gateway_history_helper_tracks_slow_post_without_blocking_reply(monkeypatch):
    import gateway.run as gateway_run
    from gateway.run import GatewayRunner

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_to_thread(func, *args, **kwargs):
        started.set()
        await release.wait()
        return True

    monkeypatch.setattr(gateway_run.asyncio, "to_thread", slow_to_thread)
    runner = object.__new__(GatewayRunner)
    runner._background_tasks = set()

    await asyncio.wait_for(
        runner._record_ai_office_history_after_turn(
            _telegram_event(),
            input_text="Запрос",
            output_text="Ответ",
            status="succeeded",
            error_message=None,
        ),
        timeout=0.1,
    )

    assert len(runner._background_tasks) == 1
    await asyncio.wait_for(started.wait(), timeout=0.1)
    tasks = list(runner._background_tasks)
    release.set()
    await asyncio.gather(*tasks)
    await asyncio.sleep(0)
    assert not runner._background_tasks


def _turn_runner(monkeypatch, tmp_path):
    import gateway.run as gateway_run
    from gateway.config import GatewayConfig

    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)

    runner = gateway_run.GatewayRunner(GatewayConfig())
    runner.adapters = {}
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._handle_active_session_busy_message = AsyncMock(return_value=False)
    runner._session_db = MagicMock()
    runner._recover_telegram_topic_thread_id = lambda _source: None
    runner._cache_session_source = lambda _key, _source: None
    runner._is_session_run_current = lambda _key, _gen: True
    runner._reply_anchor_for_event = lambda _event: None
    runner._get_guild_id = lambda _event: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()

    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key="agent:main:telegram:dm:-100424242",
        session_id="session-history",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner.session_store.load_transcript.return_value = []
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"}
    )
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *_args, **_kwargs: 100_000,
    )
    runner._record_ai_office_history_after_turn = AsyncMock()
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_result", "expected_status", "expected_output"),
    [
        (
            {
                "final_response": "Обычный ответ",
                "messages": [
                    {"role": "user", "content": "Запрос"},
                    {"role": "assistant", "content": "Обычный ответ"},
                ],
                "tools": [],
                "history_offset": 0,
                "last_prompt_tokens": 0,
                "failed": False,
            },
            "succeeded",
            "Обычный ответ",
        ),
        (
            {
                "final_response": "Потоковый ответ",
                "messages": [
                    {"role": "user", "content": "Запрос"},
                    {"role": "assistant", "content": "Потоковый ответ"},
                ],
                "tools": [],
                "history_offset": 0,
                "last_prompt_tokens": 0,
                "failed": False,
                "already_sent": True,
            },
            "succeeded",
            "Потоковый ответ",
        ),
        (
            {
                "final_response": None,
                "messages": [],
                "history_offset": 0,
                "last_prompt_tokens": 0,
                "failed": True,
                "error": "429 Too Many Requests",
            },
            "failed",
            None,
        ),
    ],
)
async def test_gateway_turn_records_success_failure_and_streaming_once(
    monkeypatch, tmp_path, agent_result, expected_status, expected_output
):
    runner = _turn_runner(monkeypatch, tmp_path)
    runner._run_agent = AsyncMock(return_value=agent_result)
    event = _telegram_event()

    await runner._handle_message_with_agent(
        event, event.source, "agent:main:telegram:dm:-100424242", 1
    )

    runner._record_ai_office_history_after_turn.assert_awaited_once()
    call = runner._record_ai_office_history_after_turn.await_args
    assert call.args == (event,)
    assert call.kwargs["input_text"] == "  Полный запрос\nбез обрезки  "
    assert call.kwargs["status"] == expected_status
    assert call.kwargs["output_text"] == expected_output
    if expected_status == "failed":
        assert "429 Too Many Requests" in call.kwargs["error_message"]
    else:
        assert call.kwargs["error_message"] is None


@pytest.mark.asyncio
async def test_gateway_turn_records_top_level_exception_once(monkeypatch, tmp_path):
    runner = _turn_runner(monkeypatch, tmp_path)
    runner._run_agent = AsyncMock(side_effect=RuntimeError("provider unavailable"))
    event = _telegram_event()

    response = await runner._handle_message_with_agent(
        event, event.source, "agent:main:telegram:dm:-100424242", 1
    )

    assert "RuntimeError" in response
    runner._record_ai_office_history_after_turn.assert_awaited_once()
    call = runner._record_ai_office_history_after_turn.await_args
    assert call.args == (event,)
    assert call.kwargs == {
        "input_text": "  Полный запрос\nбез обрезки  ",
        "output_text": None,
        "status": "failed",
        "error_message": "RuntimeError: provider unavailable",
    }
