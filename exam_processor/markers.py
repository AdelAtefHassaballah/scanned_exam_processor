from __future__ import annotations

import logging
from math import hypot

import cv2
import numpy as np

from .config import ProcessorConfig
from .models import Marker, MarkerOrientation
from .preprocess import Preprocessor

LOGGER = logging.getLogger(__name__)


class MarkerDetector:
    """Detects thick L-shaped registration markers using contour shape evidence."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config

    def detect(self, warped: np.ndarray) -> list[Marker]:
        gray = Preprocessor.to_gray(warped)
        binary = Preprocessor.adaptive_binary(gray, 41, 9)
        binary = Preprocessor.close(binary, 3, 1)

        markers = self._detect_by_template(binary, warped.shape[1], warped.shape[0])
        if markers:
            deduped = self._deduplicate(markers, warped.shape[1], warped.shape[0])
            LOGGER.info("Detected %d registration markers", len(deduped))
            return deduped

        LOGGER.warning("Template marker detector found nothing; using contour fallback")
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        page_area = warped.shape[0] * warped.shape[1]
        markers = []

        for contour in contours:
            marker = self._contour_to_marker(contour, binary, page_area, warped.shape[1], warped.shape[0])
            if marker is not None:
                markers.append(marker)

        deduped = self._deduplicate(markers, warped.shape[1], warped.shape[0])
        LOGGER.info("Detected %d registration markers", len(deduped))
        return deduped

    def _detect_by_template(self, binary: np.ndarray, page_width: int, page_height: int) -> list[Marker]:
        """Find L-corner markers even when the printed arms are disconnected.

        The registration marks in the samples are printed as small thick L
        corners. Thresholding sometimes splits an L into multiple contours, so
        contour detection alone is unstable. Template detection asks a more
        direct question: "does this local patch contain a dark L corner with
        little extra ink outside it?"
        """
        cleaned = Preprocessor.open(binary, 3, 1)
        image = (cleaned > 0).astype(np.float32)
        min_page_side = min(page_width, page_height)
        min_size = max(18, int(min_page_side * self.config.marker_template_min_size_ratio))
        max_size = max(min_size + 2, int(min_page_side * self.config.marker_template_max_size_ratio))

        sizes: list[int] = []
        size = min_size
        while size <= max_size:
            sizes.append(size)
            size = int(size * 1.22) + 1
        if max_size not in sizes:
            sizes.append(max_size)

        markers: list[Marker] = []
        for template_size in sizes:
            thickness = max(4, int(template_size * 0.22))
            arm_length = max(thickness + 4, int(template_size * 0.82))
            templates = self._ideal_l_masks(template_size, thickness, arm_length)

            for orientation, mask in templates.items():
                template = mask.astype(np.float32)
                score_map = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
                if score_map.size == 0:
                    continue

                local_max = cv2.dilate(score_map, np.ones((9, 9), dtype=np.float32))
                ys, xs = np.where(
                    (score_map >= self.config.marker_template_match_threshold)
                    & (score_map == local_max)
                )
                for x, y in zip(xs.tolist(), ys.tolist()):
                    roi = binary[y : y + template_size, x : x + template_size]
                    if roi.shape[0] != template_size or roi.shape[1] != template_size:
                        continue
                    validation_orientation, validation_score = self._orientation_from_l_shape(roi)
                    if validation_orientation != orientation:
                        continue
                    if validation_score < self.config.marker_template_validation_threshold:
                        continue

                    marker = Marker(
                        contour=self._bbox_contour(x, y, template_size, template_size),
                        bbox=(int(x), int(y), int(template_size), int(template_size)),
                        center=(float(x + template_size / 2), float(y + template_size / 2)),
                        orientation=orientation,
                        score=float((score_map[y, x] + validation_score) / 2),
                    )
                    markers.append(marker)

        return markers

    def _contour_to_marker(
        self,
        contour: np.ndarray,
        binary: np.ndarray,
        page_area: int,
        page_width: int,
        page_height: int,
    ) -> Marker | None:
        area = cv2.contourArea(contour)
        if area <= 0:
            return None

        area_ratio = area / page_area
        if not (self.config.marker_min_area_ratio <= area_ratio <= self.config.marker_max_area_ratio):
            return None

        x, y, w, h = cv2.boundingRect(contour)
        min_side = min(page_width, page_height) * self.config.marker_min_side_ratio
        max_side = min(page_width, page_height) * self.config.marker_max_side_ratio
        if w < min_side or h < min_side or w > max_side or h > max_side:
            return None

        aspect = w / max(1, h)
        if not (self.config.marker_min_aspect <= aspect <= self.config.marker_max_aspect):
            return None

        rect_area = w * h
        extent = area / rect_area
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        if not (self.config.marker_min_extent <= extent <= self.config.marker_max_extent):
            return None
        if not (self.config.marker_min_solidity <= solidity <= self.config.marker_max_solidity):
            return None

        roi = binary[y : y + h, x : x + w]
        orientation, corner_score = self._orientation_from_l_shape(roi)
        if orientation == MarkerOrientation.UNKNOWN:
            return None

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.035 * peri, True)
        vertex_score = 1.0 if 5 <= len(approx) <= 10 else 0.55

        hu = cv2.HuMoments(cv2.moments(contour)).flatten()
        hu_score = 1.0 if np.isfinite(hu).all() and abs(float(hu[0])) > 0.0001 else 0.65
        score = float(0.35 * corner_score + 0.25 * vertex_score + 0.2 * (1.0 - solidity) + 0.2 * hu_score)

        return Marker(
            contour=contour,
            bbox=(int(x), int(y), int(w), int(h)),
            center=(float(x + w / 2), float(y + h / 2)),
            orientation=orientation,
            score=score,
        )

    def _orientation_from_l_shape(self, roi: np.ndarray) -> tuple[MarkerOrientation, float]:
        h, w = roi.shape[:2]
        if h == 0 or w == 0:
            return MarkerOrientation.UNKNOWN, 0.0

        # Normalize candidate shape to a fixed square and compare it with four
        # ideal L-corner masks. Text glyphs can have a busy corner, but they do
        # not have two continuous thick arms with little foreground outside the L.
        size = 40
        normalized = cv2.resize(roi, (size, size), interpolation=cv2.INTER_NEAREST)
        normalized = cv2.morphologyEx(
            normalized,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        foreground = normalized > 0
        foreground_count = int(np.count_nonzero(foreground))
        if foreground_count < size * size * 0.12:
            return MarkerOrientation.UNKNOWN, 0.0

        thickness = int(size * 0.28)
        arm_length = int(size * 0.82)
        masks = self._ideal_l_masks(size, thickness, arm_length)

        best_orientation = MarkerOrientation.UNKNOWN
        best_score = 0.0
        for orientation, mask in masks.items():
            mask_pixels = int(np.count_nonzero(mask))
            if mask_pixels == 0:
                continue
            explained_mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
            inside_fill = float(np.count_nonzero(foreground & mask)) / float(mask_pixels)
            foreground_explained = float(np.count_nonzero(foreground & explained_mask)) / float(foreground_count)
            outside = ~explained_mask
            outside_fill = float(np.count_nonzero(foreground & outside)) / float(max(1, np.count_nonzero(outside)))
            edge_score = self._edge_arm_score(foreground, orientation, thickness, arm_length)

            if inside_fill < self.config.marker_corner_fill_min:
                continue
            if foreground_explained < self.config.marker_foreground_explained_min:
                continue
            if outside_fill > self.config.marker_outside_fill_max:
                continue
            if edge_score < self.config.marker_min_arm_ratio:
                continue

            score = (
                0.30 * inside_fill
                + 0.35 * foreground_explained
                + 0.25 * edge_score
                + 0.10 * (1.0 - outside_fill)
            )
            if score > best_score:
                best_score = score
                best_orientation = orientation

        if best_orientation == MarkerOrientation.UNKNOWN:
            return MarkerOrientation.UNKNOWN, best_score
        return best_orientation, min(1.0, best_score)

    def _ideal_l_masks(self, size: int, thickness: int, arm_length: int) -> dict[MarkerOrientation, np.ndarray]:
        masks: dict[MarkerOrientation, np.ndarray] = {}

        tl = np.zeros((size, size), dtype=bool)
        tl[:thickness, :arm_length] = True
        tl[:arm_length, :thickness] = True
        masks[MarkerOrientation.TOP_LEFT] = tl

        tr = np.zeros((size, size), dtype=bool)
        tr[:thickness, size - arm_length :] = True
        tr[:arm_length, size - thickness :] = True
        masks[MarkerOrientation.TOP_RIGHT] = tr

        br = np.zeros((size, size), dtype=bool)
        br[size - thickness :, size - arm_length :] = True
        br[size - arm_length :, size - thickness :] = True
        masks[MarkerOrientation.BOTTOM_RIGHT] = br

        bl = np.zeros((size, size), dtype=bool)
        bl[size - thickness :, :arm_length] = True
        bl[size - arm_length :, :thickness] = True
        masks[MarkerOrientation.BOTTOM_LEFT] = bl
        return masks

    def _edge_arm_score(
        self,
        foreground: np.ndarray,
        orientation: MarkerOrientation,
        thickness: int,
        arm_length: int,
    ) -> float:
        size = foreground.shape[0]
        if orientation == MarkerOrientation.TOP_LEFT:
            horizontal = foreground[:thickness, :arm_length]
            vertical = foreground[:arm_length, :thickness]
        elif orientation == MarkerOrientation.TOP_RIGHT:
            horizontal = foreground[:thickness, size - arm_length :]
            vertical = foreground[:arm_length, size - thickness :]
        elif orientation == MarkerOrientation.BOTTOM_RIGHT:
            horizontal = foreground[size - thickness :, size - arm_length :]
            vertical = foreground[size - arm_length :, size - thickness :]
        elif orientation == MarkerOrientation.BOTTOM_LEFT:
            horizontal = foreground[size - thickness :, :arm_length]
            vertical = foreground[size - arm_length :, :thickness]
        else:
            return 0.0

        # Continuity: most columns/rows along each arm should contain ink.
        horizontal_columns = np.mean(np.count_nonzero(horizontal, axis=0) >= max(2, thickness * 0.35))
        vertical_rows = np.mean(np.count_nonzero(vertical, axis=1) >= max(2, thickness * 0.35))
        return float(min(horizontal_columns, vertical_rows))

    @staticmethod
    def _bbox_contour(x: int, y: int, w: int, h: int) -> np.ndarray:
        return np.array(
            [
                [[x, y]],
                [[x + w, y]],
                [[x + w, y + h]],
                [[x, y + h]],
            ],
            dtype=np.int32,
        )

    def _deduplicate(self, markers: list[Marker], width: int, height: int) -> list[Marker]:
        distance = hypot(width, height) * self.config.marker_duplicate_distance_ratio
        selected: list[Marker] = []
        for marker in sorted(markers, key=lambda item: item.score, reverse=True):
            too_close = False
            for existing in selected:
                if hypot(marker.center[0] - existing.center[0], marker.center[1] - existing.center[1]) < distance:
                    too_close = True
                    break
            if not too_close:
                selected.append(marker)
        return selected
