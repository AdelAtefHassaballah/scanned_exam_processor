from __future__ import annotations

import logging

import cv2
import numpy as np

from .config import ProcessorConfig
from .geometry import bbox_from_points, expand_bbox
from .models import QRResult
from .preprocess import Preprocessor

LOGGER = logging.getLogger(__name__)


class QRDetector:
    """Detects and decodes QR codes with OpenCV first and pyzbar as fallback."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config
        self.detector = cv2.QRCodeDetector()

    def detect(self, image: np.ndarray) -> QRResult | None:
        result = self._opencv_detect(image)
        if result is not None:
            return result
        return self._pyzbar_detect(image)

    def _opencv_detect(self, image: np.ndarray) -> QRResult | None:
        text, points, _ = self.detector.detectAndDecode(image)
        if points is None or len(points) == 0:
            return None
        bbox = self._bbox_with_padding(points, image.shape)
        if not self._valid_size(bbox, image.shape):
            return None
        return QRResult(text=text or "", bbox=bbox, points=points, detector="opencv")

    def _pyzbar_detect(self, image: np.ndarray) -> QRResult | None:
        try:
            from pyzbar.pyzbar import decode
        except Exception as exc:
            LOGGER.warning("pyzbar unavailable; QR fallback skipped: %s", exc)
            return None

        gray = Preprocessor.to_gray(image)
        decoded = decode(gray)
        if not decoded:
            return None

        best = max(decoded, key=lambda item: item.rect.width * item.rect.height)
        x, y, w, h = best.rect
        bbox = self._bbox_with_padding(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]), image.shape)
        text = best.data.decode("utf-8", errors="replace") if best.data else ""
        return QRResult(text=text, bbox=bbox, points=None, detector="pyzbar")

    def _bbox_with_padding(self, points: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        height, width = shape[:2]
        bbox = bbox_from_points(np.asarray(points, dtype=np.float32))
        pad = int(min(width, height) * self.config.qr_padding_ratio)
        return expand_bbox(bbox, pad, width, height)

    def _valid_size(self, bbox: tuple[int, int, int, int], shape: tuple[int, ...]) -> bool:
        height, width = shape[:2]
        _, _, w, h = bbox
        return w >= width * self.config.qr_min_size_ratio and h >= height * self.config.qr_min_size_ratio

