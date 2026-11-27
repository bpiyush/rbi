"""Lossy H.264 review/training media, with explicit frame rate and frame geometry."""

from __future__ import annotations

import subprocess
from pathlib import Path


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: str):
        self.width, self.height = width, height
        path.parent.mkdir(parents=True, exist_ok=True)
        # The production crop pads odd dimensions on the bottom/right before encoding.
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0,format=yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )  # inherit stderr; no full pipe deadlock on long runs

    def write(self, frame):
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(f"Unexpected frame shape: {frame.shape}")
        self.proc.stdin.write(frame.tobytes())

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.proc.stdin.close()
        code = self.proc.wait()
        if code and kind is None:
            raise RuntimeError(f"ffmpeg failed with exit code {code}")


def letterbox(source: Path, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-an",
            "-vf",
            "scale=480:832:force_original_aspect_ratio=decrease,pad=480:832:(ow-iw)/2:(oh-ih)/2:color=black,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
