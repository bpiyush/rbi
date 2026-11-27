"""Off-the-shelf person detection for skeleton-free spacetime cropping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Detection:
    label: str
    score: float
    box: list[float]  # [x1, y1, x2, y2] in pixel coordinates


class TorchvisionPersonDetector:
    """COCO person detector via torchvision Faster R-CNN."""

    def __init__(
        self,
        score_threshold: float = 0.7,
        device: str | int = 0,
    ):
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        if isinstance(device, str):
            if device.lower() == "cpu":
                self.device = torch.device("cpu")
            else:
                self.device = torch.device(f"cuda:{int(device)}")
        else:
            self.device = torch.device(f"cuda:{int(device)}")

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights)
        self.model.eval().to(self.device)
        self.score_threshold = score_threshold
        self.model_name = "torchvision/fasterrcnn_resnet50_fpn_v2"

    def _parse_outputs(self, outputs) -> list[Detection]:
        detections = []
        for label, score, box in zip(
            outputs["labels"].tolist(),
            outputs["scores"].tolist(),
            outputs["boxes"].tolist(),
        ):
            if label != 1 or score < self.score_threshold:
                continue
            detections.append(
                Detection(
                    label="person",
                    score=float(score),
                    box=[float(v) for v in box],
                )
            )
        return detections

    def detect_persons(self, frame_rgb: np.ndarray) -> list[Detection]:
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().to(self.device) / 255.0
        with torch.no_grad():
            outputs = self.model([tensor])[0]
        return self._parse_outputs(outputs)

    def detect_persons_batch(self, frames_rgb: list[np.ndarray]) -> list[list[Detection]]:
        if not frames_rgb:
            return []
        tensors = [
            torch.from_numpy(frame_rgb).permute(2, 0, 1).float().to(self.device) / 255.0
            for frame_rgb in frames_rgb
        ]
        with torch.no_grad():
            outputs = self.model(tensors)
        return [self._parse_outputs(out) for out in outputs]
