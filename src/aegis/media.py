"""Audio and video generation: provider interfaces, offline test providers, and byte checks."""

import asyncio
import base64
import hashlib
import io
import math
import shutil
import struct
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

MAX_MEDIA_BYTES = 50 * 1024 * 1024

AudioFormat = Literal["wav", "mp3", "ogg", "flac"]
AUDIO_EXTENSIONS: dict[str, AudioFormat] = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".flac": "flac",
}

VideoFormat = Literal["mp4", "webm", "mov", "avi"]
VIDEO_EXTENSIONS: dict[str, VideoFormat] = {
    ".mp4": "mp4",
    ".webm": "webm",
    ".mov": "mov",
    ".avi": "avi",
}


class MediaError(Exception):
    """Generation failed or the bytes are not a valid audio/video file."""


def _http_error_detail(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error")
        msg = err.get("message") if isinstance(err, dict) else str(err or "")
    except ValueError:
        msg = resp.text
    cleaned = " ".join(str(msg).split())[:200]
    return f": {cleaned}" if cleaned else ""


class AudioInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: AudioFormat
    duration_s: float | None
    size_bytes: int
    sha256: str


class VideoInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: VideoFormat
    size_bytes: int
    sha256: str


def require_audio_extension(path: str) -> AudioFormat:
    suffix = Path(path).suffix.lower()
    fmt = AUDIO_EXTENSIONS.get(suffix)
    if fmt is None:
        exts = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise ValueError(f"audio path {path!r} must end with one of: {exts}")
    return fmt


def require_video_extension(path: str) -> VideoFormat:
    suffix = Path(path).suffix.lower()
    fmt = VIDEO_EXTENSIONS.get(suffix)
    if fmt is None:
        exts = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise ValueError(f"video path {path!r} must end with one of: {exts}")
    return fmt


def inspect_audio(data: bytes) -> AudioInfo:
    if not data:
        raise MediaError("audio file is empty")
    if len(data) > MAX_MEDIA_BYTES:
        raise MediaError(f"audio file exceeds {MAX_MEDIA_BYTES} bytes")
    sha = hashlib.sha256(data).hexdigest()

    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                duration = round(frames / rate, 3) if rate > 0 else None
        except (wave.Error, EOFError) as exc:
            raise MediaError(f"invalid WAV audio: {exc}") from None
        return AudioInfo(format="wav", duration_s=duration, size_bytes=len(data), sha256=sha)

    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return AudioInfo(format="mp3", duration_s=None, size_bytes=len(data), sha256=sha)
    if data[:4] == b"OggS":
        return AudioInfo(format="ogg", duration_s=None, size_bytes=len(data), sha256=sha)
    if data[:4] == b"fLaC":
        return AudioInfo(format="flac", duration_s=None, size_bytes=len(data), sha256=sha)
    raise MediaError("unrecognized or corrupt audio header")


def inspect_video(data: bytes) -> VideoInfo:
    if len(data) < 12:
        raise MediaError("video file is too short to be valid")
    if len(data) > MAX_MEDIA_BYTES:
        raise MediaError(f"video file exceeds {MAX_MEDIA_BYTES} bytes")
    sha = hashlib.sha256(data).hexdigest()

    if data[4:8] == b"ftyp":
        brand = data[8:12]
        fmt: VideoFormat = "mov" if brand == b"qt  " else "mp4"
        return VideoInfo(format=fmt, size_bytes=len(data), sha256=sha)
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return VideoInfo(format="webm", size_bytes=len(data), sha256=sha)
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return VideoInfo(format="avi", size_bytes=len(data), sha256=sha)
    raise MediaError("unrecognized or corrupt video header")


# ---------------------------------------------------------------------------- audio providers


@dataclass(frozen=True)
class GeneratedMedia:
    data: bytes
    provider: str
    model: str | None
    depicts_prompt: bool


class AudioProvider(Protocol):
    name: str
    endpoint: str | None
    depicts_prompt: bool

    async def generate(
        self,
        prompt: str,
        *,
        fmt: AudioFormat,
        duration_s: float,
        voice: str | None,
        seed: int | None,
    ) -> GeneratedMedia: ...


class ProceduralAudioProvider:
    name = "procedural"
    endpoint: str | None = None
    depicts_prompt = False

    async def generate(
        self,
        prompt: str,
        *,
        fmt: AudioFormat,
        duration_s: float,
        voice: str | None,
        seed: int | None,
    ) -> GeneratedMedia:
        if fmt != "wav":
            raise MediaError("offline test audio provider only writes .wav files")
        sample_rate = 22050
        n_frames = max(1, int(sample_rate * min(max(duration_s, 0.25), 30.0)))
        digest = hashlib.sha256(f"{prompt}|{seed}".encode()).digest()
        base_freq = 220.0 + (digest[0] % 12) * 30.0
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            samples = bytearray()
            for i in range(n_frames):
                t = i / sample_rate
                env = min(1.0, i / 500.0) * min(1.0, (n_frames - i) / 500.0)
                val = int(12000 * env * math.sin(2 * math.pi * base_freq * t))
                samples.extend(struct.pack("<h", val))
            wf.writeframes(bytes(samples))
        return GeneratedMedia(
            data=buf.getvalue(), provider=self.name, model=None, depicts_prompt=False
        )


class OpenAIAudioProvider:
    name = "openai"
    depicts_prompt = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini-tts",
        default_voice: str = "alloy",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._default_voice = default_voice
        self._transport = transport
        self.endpoint: str | None = f"{self._base_url}/audio/speech"

    async def generate(
        self,
        prompt: str,
        *,
        fmt: AudioFormat,
        duration_s: float,
        voice: str | None,
        seed: int | None,
    ) -> GeneratedMedia:
        kwargs: dict[str, Any] = {"timeout": 120.0}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        assert self.endpoint is not None
        async with httpx.AsyncClient(**kwargs) as client:
            try:
                resp = await client.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self._model,
                        "input": prompt,
                        "voice": voice or self._default_voice,
                        "response_format": fmt,
                    },
                )
            except httpx.HTTPError as exc:
                raise MediaError(f"audio request failed: {type(exc).__name__}") from None
        if resp.status_code >= 400:
            detail = _http_error_detail(resp)
            raise MediaError(f"audio provider returned HTTP {resp.status_code}{detail}")
        return GeneratedMedia(
            data=resp.content, provider=self.name, model=self._model, depicts_prompt=True
        )


def build_audio_provider(
    kind: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    voice: str | None = None,
) -> AudioProvider:
    name = kind.strip().lower()
    if name in {"", "procedural"}:
        return ProceduralAudioProvider()
    if name in {"openai", "custom"}:
        if not api_key:
            raise ValueError(f"AEGIS_AUDIO_API_KEY is required for audio provider {name!r}")
        resolved_base = (base_url or "https://api.openai.com/v1").rstrip("/")
        resolved_model = model or "gpt-4o-mini-tts"
        return OpenAIAudioProvider(
            api_key=api_key,
            base_url=resolved_base,
            model=resolved_model,
            default_voice=voice or "alloy",
        )
    raise ValueError(f"unknown AEGIS_AUDIO_PROVIDER {kind!r}")


# ---------------------------------------------------------------------------- video providers


class VideoProvider(Protocol):
    name: str
    endpoint: str | None
    depicts_prompt: bool

    async def generate(
        self, prompt: str, *, fmt: VideoFormat, duration_s: float, width: int, height: int
    ) -> GeneratedMedia: ...


def _minimal_mp4() -> bytes:
    """Minimal valid ISO BMFF MP4 container (used when ffmpeg is not installed)."""
    def box(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", 8 + len(payload)) + tag + payload

    ftyp = box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2mp41")
    mdat = box(b"mdat", b"\x00" * 16)
    mvhd = box(b"mvhd", b"\x00" * 100)
    moov = box(b"moov", mvhd)
    return ftyp + mdat + moov


class ProceduralVideoProvider:
    name = "procedural"
    endpoint: str | None = None
    depicts_prompt = False

    async def generate(
        self, prompt: str, *, fmt: VideoFormat, duration_s: float, width: int, height: int
    ) -> GeneratedMedia:
        if fmt != "mp4":
            raise MediaError("offline test video provider only writes .mp4 files")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            digest = hashlib.sha256(prompt.encode()).digest()
            color = f"0x{digest[0]:02x}{digest[1]:02x}{digest[2]:02x}"
            secs = min(max(duration_s, 0.5), 15.0)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out.mp4"
                proc = await asyncio.create_subprocess_exec(
                    ffmpeg,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c={color}:s={width}x{height}:d={secs}:r=24",
                    "-pix_fmt",
                    "yuv420p",
                    str(out),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.wait()
                if proc.returncode == 0 and out.is_file():
                    return GeneratedMedia(
                        data=out.read_bytes(),
                        provider=self.name,
                        model="ffmpeg-color",
                        depicts_prompt=False,
                    )
        return GeneratedMedia(
            data=_minimal_mp4(), provider=self.name, model=None, depicts_prompt=False
        )


class OpenAICompatVideoProvider:
    name = "openai"
    depicts_prompt = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._transport = transport
        self.endpoint: str | None = f"{self._base_url}/videos/generations"

    async def generate(
        self, prompt: str, *, fmt: VideoFormat, duration_s: float, width: int, height: int
    ) -> GeneratedMedia:
        kwargs: dict[str, Any] = {"timeout": 180.0}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        assert self.endpoint is not None
        async with httpx.AsyncClient(**kwargs) as client:
            try:
                resp = await client.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self._model,
                        "prompt": prompt,
                        "duration_s": duration_s,
                        "size": f"{width}x{height}",
                        "response_format": "b64_json",
                    },
                )
            except httpx.HTTPError as exc:
                raise MediaError(f"video request failed: {type(exc).__name__}") from None
        if resp.status_code >= 400:
            detail = _http_error_detail(resp)
            raise MediaError(f"video provider returned HTTP {resp.status_code}{detail}")
        payload = resp.json()
        items = payload.get("data") or []
        b64 = items[0].get("b64_json") if items else None
        if not isinstance(b64, str) or not b64:
            raise MediaError("video provider did not return inline base64 data")
        try:
            raw = base64.b64decode(b64, validate=True)
        except ValueError:
            raise MediaError("video provider returned invalid base64") from None
        return GeneratedMedia(
            data=raw, provider=self.name, model=self._model, depicts_prompt=True
        )


def build_video_provider(
    kind: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> VideoProvider:
    name = kind.strip().lower()
    if name in {"", "procedural"}:
        return ProceduralVideoProvider()
    if name in {"openai", "custom"}:
        if not api_key or not base_url or not model:
            raise ValueError(
                "AEGIS_VIDEO_API_KEY, AEGIS_VIDEO_BASE_URL and AEGIS_VIDEO_MODEL "
                f"are required for {name!r}"
            )
        return OpenAICompatVideoProvider(api_key=api_key, base_url=base_url, model=model)
    raise ValueError(f"unknown AEGIS_VIDEO_PROVIDER {kind!r}")
