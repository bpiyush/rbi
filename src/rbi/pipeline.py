"""Modified for RBI release: stage-one only, portable paths, no research CLI.
Derived from LTX-2 fork ddd887cd; distributed under the LTX-2 Community License.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import torch
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_core.conditioning import ConditioningItem, VideoConditionByReferenceLatent
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, VideoEncoder
from ltx_core.types import VideoPixelShape
from ltx_pipelines.utils.blocks import (
    DiffusionStage,
    ImageConditioner,
    PromptEncoder,
    VideoDecoder,
)
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.helpers import assert_resolution, get_device
from ltx_pipelines.utils.media_io import decode_video_by_frame, video_preprocess
from ltx_pipelines.utils.types import ModalitySpec, OffloadMode
from safetensors import safe_open

from .common import pad_reference_frames

logger = logging.getLogger(__name__)

DEFAULT_DEV_INFERENCE_STEPS = 30


def checkpoint_is_distilled(path):
    return "distilled" in Path(path).stem.lower()


def read_lora_reference_downscale_factor(lora_path: str | Path) -> int:
    with safe_open(str(lora_path), framework="pt") as f:
        metadata = f.metadata() or {}
    raw = metadata.get("reference_downscale_factor")
    if raw is None:
        return 1
    try:
        scale = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid reference_downscale_factor in {lora_path}: {raw!r}") from exc
    if scale < 1:
        raise ValueError(f"reference_downscale_factor must be >= 1, got {scale}")
    return scale


class PoseICLoraVideoOnlyPipeline:
    """Paper stage-one IC-LoRA inference, without audio or stage-two upsampling."""

    def __init__(
        self,
        distilled_checkpoint_path: str | Path,
        gemma_root: str | Path,
        lora_path: str | Path,
        lora_strength: float = 1.0,
        device: torch.device | None = None,
        offload_mode: OffloadMode = OffloadMode.NONE,
        num_inference_steps: int = DEFAULT_DEV_INFERENCE_STEPS,
    ):
        self.device = device or get_device()
        self.dtype = torch.bfloat16
        distilled = str(distilled_checkpoint_path)
        gemma = str(gemma_root)
        self.distilled = checkpoint_is_distilled(distilled)
        self.num_inference_steps = int(num_inference_steps)
        self._scheduler = None if self.distilled else LTX2Scheduler()
        loras = (
            LoraPathStrengthAndSDOps(
                path=str(lora_path),
                strength=lora_strength,
                sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
            ),
        )

        logger.info(
            "Base checkpoint schedule: %s",
            "distilled few-step sigmas"
            if self.distilled
            else f"LTX2Scheduler ({self.num_inference_steps} steps)",
        )
        logger.info("Building prompt encoder (Gemma)...")
        self.prompt_encoder = PromptEncoder(
            distilled, gemma, self.dtype, self.device, offload_mode=offload_mode
        )
        logger.info("Building image conditioner / diffusion stages / VAE blocks...")
        self.image_conditioner = ImageConditioner(distilled, self.dtype, self.device)
        self.stage_1 = DiffusionStage(
            distilled,
            self.dtype,
            self.device,
            loras=loras,
            offload_mode=offload_mode,
        )
        self.video_decoder = VideoDecoder(distilled, self.dtype, self.device)
        self.reference_downscale_factor = read_lora_reference_downscale_factor(lora_path)
        logger.info("Pipeline blocks ready (weights still load lazily per stage).")

    def _stage_1_sigmas(self) -> torch.Tensor:
        if self.distilled:
            return DISTILLED_SIGMAS.to(dtype=torch.float32, device=self.device)
        assert self._scheduler is not None
        return self._scheduler.execute(steps=self.num_inference_steps).to(
            dtype=torch.float32, device=self.device
        )

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """Encode *prompt* once; reuse the returned video context across samples."""
        (ctx_p,) = self.prompt_encoder([prompt])
        return ctx_p.video_encoding

    @torch.inference_mode()
    def __call__(
        self,
        pose_video: str | Path,
        prompt: str,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        tiling_config: TilingConfig | None = None,
        conditioning_strength: float = 1.0,
        video_context: torch.Tensor | None = None,
        frame_stride: int = 1,
        reference_frame_cap: int | None = None,
    ) -> Iterator[torch.Tensor]:
        assert_resolution(height=height, width=width, is_two_stage=True)
        pose_video = str(pose_video)

        generator = torch.Generator(device=self.device).manual_seed(seed)
        noiser = GaussianNoiser(generator=generator)

        if video_context is None:
            logger.info("Encoding text prompt with Gemma...")
            video_context = self.encode_prompt(prompt)
            logger.info("Text encoding done.")

        stage_1_shape = VideoPixelShape(
            batch=1,
            frames=num_frames,
            width=width // 2,
            height=height // 2,
            fps=frame_rate,
        )
        logger.info("Encoding pose reference with video VAE...")
        stage_1_conditionings = self.image_conditioner(
            lambda enc: self._pose_conditionings(
                pose_video=pose_video,
                height=stage_1_shape.height,
                width=stage_1_shape.width,
                num_frames=num_frames,
                video_encoder=enc,
                strength=conditioning_strength,
                frame_stride=frame_stride,
                reference_frame_cap=reference_frame_cap,
            )
        )
        logger.info("Pose encoding done.")

        stage_1_sigmas = self._stage_1_sigmas()
        logger.info(
            "Stage 1: loading transformer + video-only denoising (%d steps; schedule=%s)...",
            len(stage_1_sigmas) - 1,
            "distilled" if self.distilled else f"dev/{self.num_inference_steps}",
        )
        video_state, _ = self.stage_1(
            denoiser=SimpleDenoiser(video_context, None),
            sigmas=stage_1_sigmas,
            noiser=noiser,
            width=stage_1_shape.width,
            height=stage_1_shape.height,
            frames=num_frames,
            fps=frame_rate,
            video=ModalitySpec(
                context=video_context,
                conditionings=stage_1_conditionings,
            ),
        )
        logger.info("Stage 1 done.")

        return self.video_decoder(video_state.latent, tiling_config, generator)

    def _pose_conditionings(
        self,
        pose_video: str,
        height: int,
        width: int,
        num_frames: int,
        video_encoder: VideoEncoder,
        strength: float,
        frame_stride: int = 1,
        reference_frame_cap: int | None = None,
    ) -> list[ConditioningItem]:
        scale = self.reference_downscale_factor
        if scale != 1 and (height % scale != 0 or width % scale != 0):
            raise ValueError(
                f"Output dimensions ({height}x{width}) must be divisible by "
                f"reference_downscale_factor ({scale})"
            )
        ref_height = height // scale
        ref_width = width // scale

        # Decode available pose frames, then repeat the last frame so the
        # conditioner always matches num_frames (needed when ceil > src length).
        # frame_stride>1 temporally downsamples (e.g. 50→25 fps via stride 2).
        stride = max(1, int(frame_stride))
        if stride == 1:
            frames = list(decode_video_by_frame(path=pose_video, frame_cap=num_frames, device=self.device))
        else:
            raw = list(
                decode_video_by_frame(
                    path=pose_video,
                    frame_cap=num_frames * stride,
                    device=self.device,
                )
            )
            frames = raw[::stride][:num_frames]
        frames = pad_reference_frames(frames, num_frames, reference_frame_cap)

        def _frame_gen():
            yield from frames

        video = video_preprocess(_frame_gen(), ref_height, ref_width, self.dtype, self.device)
        encoded = video_encoder(video)
        cond: ConditioningItem = VideoConditionByReferenceLatent(
            latent=encoded,
            downscale_factor=scale,
            strength=strength,
        )
        return [cond]
