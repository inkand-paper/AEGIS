"""Tests for audio_generate, video_generate, media inspection, and audio_saved/video_saved."""

import asyncio
import base64
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from aegis.executor import Executor
from aegis.media import (
    MediaError,
    OpenAIAudioProvider,
    OpenAICompatVideoProvider,
    ProceduralAudioProvider,
    ProceduralVideoProvider,
    _minimal_mp4,
    inspect_audio,
    inspect_video,
)
from aegis.memory import EventLog
from aegis.models import Evidence, EvidenceKind, Plan, Step, StepStatus, ToolCall, ToolOutcome
from aegis.tools import ToolRegistry
from aegis.tools.audio import AudioGenerateTool
from aegis.tools.base import ToolContext
from aegis.tools.video import VideoGenerateTool
from aegis.verifier import Verifier, parse_criterion


def _run_tool(
    tmp_path: Path,
    tool: object,
    tool_name: str,
    args: dict[str, object],
    *,
    hosts: tuple[str, ...] = (),
) -> tuple[ToolOutcome, dict[str, object] | None, str | None]:
    events = EventLog(tmp_path / "aegis.db")
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    registry = ToolRegistry()
    registry.register(tool)  # type: ignore[arg-type]
    executor = Executor(registry, events)
    call = ToolCall(
        id="c1",
        task_id="t1",
        step_id="s1",
        tool_name=tool_name,
        arguments=args,
        requested_at=datetime.now(UTC),
    )
    try:
        ctx = ToolContext(
            task_id="t1",
            workspace=workspace,
            allowed_effects=frozenset({"workspace", "external"}),
            allowed_hosts=hosts,
        )
        res = asyncio.run(executor.execute(call, ctx))
        return res.record.outcome, res.record.result, res.record.error
    finally:
        events.close()


def test_inspect_audio_and_video_reject_corrupt_bytes() -> None:
    with pytest.raises(MediaError):
        inspect_audio(b"")
    with pytest.raises(MediaError):
        inspect_audio(b"not-audio-at-all")
    with pytest.raises(MediaError):
        inspect_video(b"short")
    with pytest.raises(MediaError):
        inspect_video(b"not-a-video-container-bytes")


def test_audio_generate_procedural_and_verifier_tamper_check(tmp_path: Path) -> None:
    outcome, result, err = _run_tool(
        tmp_path,
        AudioGenerateTool(ProceduralAudioProvider()),
        "audio_generate",
        {"prompt": "chime", "path": "sound.wav", "duration_s": 0.5},
    )
    assert outcome is ToolOutcome.OK, err
    assert result is not None
    assert result["format"] == "wav"
    saved = tmp_path / "ws" / "sound.wav"
    assert saved.is_file()

    plan = Plan(
        id="p1",
        task_id="t1",
        steps=[
            Step(id="s1", plan_id="p1", index=1, description="make audio", status=StepStatus.DONE)
        ],
    )
    ev = Evidence(
        id="e1",
        task_id="t1",
        step_id="s1",
        kind=EvidenceKind.ARTIFACT_HASH,
        payload={
            "tool_name": "audio_generate",
            "arguments": {"path": "sound.wav"},
            "result": result,
        },
        created_at=datetime.now(UTC),
        source_tool_call_id="c1",
    )
    v = Verifier().verify(
        task_id="t1",
        plan=plan,
        evidence=[ev],
        criteria=[parse_criterion("audio_saved:sound.wav")],
        final_answer="done",
        unmatched_tool_calls=0,
        workspace=tmp_path / "ws",
    )
    assert v.passed

    saved.write_bytes(b"tampered")
    v2 = Verifier().verify(
        task_id="t1",
        plan=plan,
        evidence=[ev],
        criteria=[parse_criterion("audio_saved:sound.wav")],
        final_answer="done",
        unmatched_tool_calls=0,
        workspace=tmp_path / "ws",
    )
    assert not v2.passed


def test_video_generate_procedural_and_verifier(tmp_path: Path) -> None:
    outcome, result, err = _run_tool(
        tmp_path,
        VideoGenerateTool(ProceduralVideoProvider()),
        "video_generate",
        {"prompt": "sunset", "path": "clip.mp4", "duration_s": 1.0, "width": 128, "height": 128},
    )
    assert outcome is ToolOutcome.OK, err
    assert result is not None
    assert result["format"] == "mp4"
    assert inspect_video((tmp_path / "ws" / "clip.mp4").read_bytes()).sha256 == result["sha256"]

    plan = Plan(
        id="p1",
        task_id="t1",
        steps=[
            Step(id="s1", plan_id="p1", index=1, description="make video", status=StepStatus.DONE)
        ],
    )
    ev = Evidence(
        id="e1",
        task_id="t1",
        step_id="s1",
        kind=EvidenceKind.ARTIFACT_HASH,
        payload={
            "tool_name": "video_generate",
            "arguments": {"path": "clip.mp4"},
            "result": result,
        },
        created_at=datetime.now(UTC),
        source_tool_call_id="c1",
    )
    v = Verifier().verify(
        task_id="t1",
        plan=plan,
        evidence=[ev],
        criteria=[parse_criterion("video_saved:clip.mp4")],
        final_answer="done",
        unmatched_tool_calls=0,
        workspace=tmp_path / "ws",
    )
    assert v.passed


def test_hosted_audio_and_video_require_allowed_host(tmp_path: Path) -> None:
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00fake-mp3"
    audio_provider = OpenAIAudioProvider(
        api_key="sk-test",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=mp3_bytes)),
    )
    blocked, _, _ = _run_tool(
        tmp_path,
        AudioGenerateTool(audio_provider),
        "audio_generate",
        {"prompt": "hi", "path": "voice.mp3"},
        hosts=(),
    )
    assert blocked is ToolOutcome.POLICY_VIOLATION

    ok, res, err = _run_tool(
        tmp_path,
        AudioGenerateTool(audio_provider),
        "audio_generate",
        {"prompt": "hi", "path": "voice.mp3"},
        hosts=("api.openai.com",),
    )
    assert ok is ToolOutcome.OK, err
    assert res is not None and res["depicts_prompt"] is True

    mp4_b64 = base64.b64encode(_minimal_mp4()).decode("ascii")
    video_provider = OpenAICompatVideoProvider(
        api_key="sk-test",
        base_url="https://video.example.com/v1",
        model="veo-test",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [{"b64_json": mp4_b64}]})
        ),
    )
    v_ok, v_res, v_err = _run_tool(
        tmp_path,
        VideoGenerateTool(video_provider),
        "video_generate",
        {"prompt": "ocean", "path": "ocean.mp4"},
        hosts=("video.example.com",),
    )
    assert v_ok is ToolOutcome.OK, v_err
    assert v_res is not None and v_res["depicts_prompt"] is True
