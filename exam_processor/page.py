from __future__ import annotations

import logging

import cv2
import numpy as np

from .config import ProcessorConfig
from .geometry import order_points
from .preprocess import Preprocessor

LOGGER = logging.getLogger(__name__)


class PageNormalizer:
    """Finds the scanned paper boundary and warps it to a fixed rectangle."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config

    def normalize(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        contour = self.detect_page_contour(image)
        target_w, target_h = self.config.normalized_size()

        if contour is None:
            LOGGER.warning("Page contour not found; resizing full image as fallback")
            return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA), None

        ordered = order_points(contour.reshape(-1, 2))
        destination = np.array(
            [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered, destination)
        warped = cv2.warpPerspective(image, matrix, (target_w, target_h), flags=cv2.INTER_CUBIC)
        return warped, contour

    def detect_page_contour(self, image: np.ndarray) -> np.ndarray | None:
        gray = Preprocessor.to_gray(image)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blur, 45, 140)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
        edges = cv2.erode(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        image_area = image.shape[0] * image.shape[1]
        min_area = image_area * self.config.page_contour_min_area_ratio
        candidates: list[tuple[float, np.ndarray]] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                candidates.append((area, approx.astype(np.float32)))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < min_area:
            return None
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        return box.reshape(4, 1, 2).astype(np.float32)

