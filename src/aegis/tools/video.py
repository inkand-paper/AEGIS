"""video_generate tool: generate video and save a verified file in the workspace."""

from pydantic import BaseModel, ConfigDict, Field

from aegis.media import (
    MediaError,
    VideoFormat,
    VideoProvider,
    inspect_video,
    require_video_extension,
)
from aegis.tools.base import PolicyError, SideEffects, Tool, ToolContext, ToolError
from aegis.tools.browser import check_url
from aegis.tools.filewrite import _write_atomically


class VideoGenerateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000, description="Video prompt.")
    path: str = Field(description="Workspace path ending in .mp4, .webm, .mov or .avi.")
    duration_s: float = Field(default=2.0, ge=0.5, le=15.0)
    width: int = Field(default=640, ge=64, le=1920)
    height: int = Field(default=360, ge=64, le=1080)
    overwrite: bool = Field(default=False)


class VideoResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    format: VideoFormat
    size_bytes: int
    sha256: str
    provider: str
    model: str | None
    depicts_prompt: bool


class VideoGenerateTool(Tool[VideoGenerateArgs, VideoResult]):
    name = "video_generate"
    arg_model = VideoGenerateArgs
    result_model = VideoResult
    idempotent = False
    path_fields = ("path",)
    timeout_s = 200.0

    def __init__(self, provider: VideoProvider) -> None:
        self._provider = provider
        remote = provider.endpoint is not None
        self.requires_network = remote
        self.side_effects: SideEffects = "external" if remote else "workspace"
        self.description = (
            "Generate a video file in the task workspace (.mp4 for the offline provider). "
            + (
                "Generated video reflects the prompt."
                if provider.depicts_prompt
                else "This is the OFFLINE TEST provider: it produces a deterministic valid MP4 "
                "that does NOT depict the prompt."
            )
        )

    async def execute(self, args: VideoGenerateArgs, ctx: ToolContext) -> VideoResult:
        try:
            wanted = require_video_extension(args.path)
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
                raise PolicyError(f"the video provider is not reachable: {exc}") from None
        try:
            generated = await self._provider.generate(
                args.prompt,
                fmt=wanted,
                duration_s=args.duration_s,
                width=args.width,
                height=args.height,
            )
            info = inspect_video(generated.data)
        except MediaError as exc:
            raise ToolError(str(exc)) from None
        if info.format != wanted:
            raise ToolError(f"provider returned {info.format} bytes for {args.path}")
        _write_atomically(target, generated.data)
        relative = str(target.relative_to(ctx.workspace.resolve())).replace("\\", "/")
        return VideoResult(
            path=relative,
            format=info.format,
            size_bytes=info.size_bytes,
            sha256=info.sha256,
            provider=generated.provider,
            model=generated.model,
            depicts_prompt=generated.depicts_prompt,
        )
