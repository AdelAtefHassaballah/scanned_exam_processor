from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np


class MarkerOrientation(str, Enum):
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_RIGHT = "bottom_right"
    BOTTOM_LEFT = "bottom_left"
    UNKNOWN = "unknown"


class PageRole(str, Enum):
    FRONT = "front"
    BACK = "back"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class Marker:
    contour: np.ndarray
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    orientation: MarkerOrientation
    score: float
    recovered: bool = False

    @property
    def x(self) -> int:
        return self.bbox[0]

    @property
    def y(self) -> int:
        return self.bbox[1]

    @property
    def w(self) -> int:
        return self.bbox[2]

    @property
    def h(self) -> int:
        return self.bbox[3]


@dataclass(slots=True)
class Region:
    name: str
    bbox: tuple[int, int, int, int]
    markers: list[Marker] = field(default_factory=list)
    confidence: float = 0.0
    recovered: bool = False

    @property
    def area(self) -> int:
        return max(0, self.bbox[2]) * max(0, self.bbox[3])


@dataclass(slots=True)
class QRResult:
    text: str
    bbox: tuple[int, int, int, int]
    points: np.ndarray | None
    detector: str


@dataclass(slots=True)
class PageResult:
    page_number: int
    role: PageRole
    original: np.ndarray
    warped: np.ndarray
    page_contour: np.ndarray | None
    markers: list[Marker]
    answer_regions: list[Region]
    student_id_region: Region | None
    qr_result: QRResult | None
    errors: list[str] = field(default_factory=list)


def contour_bbox(contour: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = cv2.boundingRect(contour)
    return int(x), int(y), int(w), int(h)

