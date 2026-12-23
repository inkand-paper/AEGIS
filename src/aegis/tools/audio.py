"""audio_generate tool: generate speech or audio and save a verified file in the workspace."""

from pydantic import BaseModel, ConfigDict, Field

from aegis.media import (
    AudioFormat,
    AudioProvider,
    MediaError,
    inspect_audio,
    require_audio_extension,
)
from aegis.tools.base import PolicyError, SideEffects, Tool, ToolContext, ToolError
from aegis.tools.browser import check_url
from aegis.tools.filewrite import _write_atomically


class AudioGenerateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000, description="Text or audio prompt.")
    path: str = Field(description="Workspace path ending in .wav, .mp3, .ogg or .flac.")
    duration_s: float = Field(default=2.0, ge=0.25, le=30.0)
    voice: str | None = Field(default=None, min_length=1, max_length=64)
    seed: int | None = Field(default=None)
    overwrite: bool = Field(default=False)


class AudioResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    format: AudioFormat
    duration_s: float | None
    size_bytes: int
    sha256: str
    provider: str
    model: str | None
    depicts_prompt: bool


class AudioGenerateTool(Tool[AudioGenerateArgs, AudioResult]):
    name = "audio_generate"
    arg_model = AudioGenerateArgs
    result_model = AudioResult
    idempotent = False
    path_fields = ("path",)
    timeout_s = 150.0

    def __init__(self, provider: AudioProvider) -> None:
        self._provider = provider
        remote = provider.endpoint is not None
        self.requires_network = remote
        self.side_effects: SideEffects = "external" if remote else "workspace"
        self.description = (
            "Generate an audio file in the task workspace (.wav for the offline provider). "
            + (
                "Generated audio reflects the prompt."
                if provider.depicts_prompt
                else "This is the OFFLINE TEST provider: it synthesizes a deterministic WAV tone "
                "that does NOT speak or depict the prompt."
            )
        )

    async def execute(self, args: AudioGenerateArgs, ctx: ToolContext) -> AudioResult:
        try:
            wanted = require_audio_extension(args.path)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        target = ctx.resolve(args.path)
        if target == ctx.workspace.resolve() or target.is_dir():
            raise ToolError(f"{args.path} is a directory")
        if target.exists() and not args.overwrite:
            raise ToolError(f"{args.path} already exists: choose another name or set overwrite")
        if self._provider.endpoint is not None:
            try:
                check_url(self._provider.endpoint, ctx.allowed_hosts)
            except PolicyError as exc:
                raise PolicyError(f"the audio provider is not reachable: {exc}") from None
        try:
            generated = await self._provider.generate(
                args.prompt,
                fmt=wanted,
                duration_s=args.duration_s,
                voice=args.voice,
                seed=args.seed,
            )
            info = inspect_audio(generated.data)
        except MediaError as exc:
            raise ToolError(str(exc)) from None
        if info.format != wanted:
            raise ToolError(f"provider returned {info.format} bytes for {args.path}")
        _write_atomically(target, generated.data)
        relative = str(target.relative_to(ctx.workspace.resolve())).replace("\\", "/")
        return AudioResult(
            path=relative,
            format=info.format,
            duration_s=info.duration_s,
            size_bytes=info.size_bytes,
            sha256=info.sha256,
            provider=generated.provider,
            model=generated.model,
            depicts_prompt=generated.depicts_prompt,
        )
