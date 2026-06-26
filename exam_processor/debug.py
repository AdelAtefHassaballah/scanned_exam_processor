from __future__ import annotations

import cv2
import numpy as np

from .config import ProcessorConfig
from .models import Marker, QRResult, Region


class DebugRenderer:
    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config

    def page_contour(self, original: np.ndarray, contour: np.ndarray | None) -> np.ndarray:
        canvas = original.copy()
        if contour is not None:
            cv2.drawContours(canvas, [contour.astype(np.int32)], -1, self.config.color_page, 8)
        return canvas

    def markers(self, warped: np.ndarray, markers: list[Marker]) -> np.ndarray:
        canvas = warped.copy()
        for marker in markers:
            color = self.config.color_recovered if marker.recovered else self.config.color_marker
            x, y, w, h = marker.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
            cv2.putText(
                canvas,
                marker.orientation.value.replace("_", "-"),
                (x, max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        return canvas

    def answer_rectangles(self, warped: np.ndarray, regions: list[Region]) -> np.ndarray:
        canvas = warped.copy()
        for index, region in enumerate(regions, start=1):
            color = self.config.color_recovered if region.recovered else self.config.color_answer
            x, y, w, h = region.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 4)
            cv2.putText(
                canvas,
                f"{index}:{region.confidence:.2f}",
                (x, max(24, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
        return canvas

    def qr(self, warped: np.ndarray, qr_result: QRResult | None) -> np.ndarray:
        canvas = warped.copy()
        if qr_result is None:
            return canvas
        x, y, w, h = qr_result.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), self.config.color_qr, 4)
        cv2.putText(
            canvas,
            qr_result.detector,
            (x, max(24, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            self.config.color_qr,
            2,
            cv2.LINE_AA,
        )
        return canvas

    def final(
        self,
        warped: np.ndarray,
        markers: list[Marker],
        regions: list[Region],
        qr_result: QRResult | None,
        student_id: Region | None,
    ) -> np.ndarray:
        canvas = self.markers(warped, markers)
        for region in regions:
            x, y, w, h = region.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), self.config.color_answer, 4)
        if student_id is not None:
            x, y, w, h = student_id.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 160, 0), 4)
            cv2.putText(canvas, "student_id", (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 160, 0), 2)
        if qr_result is not None:
            x, y, w, h = qr_result.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), self.config.color_qr, 4)
        return canvas

