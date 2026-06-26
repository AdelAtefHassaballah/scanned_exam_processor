from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from pdf2image import convert_from_path

from .config import ProcessorConfig

LOGGER = logging.getLogger(__name__)


class PdfImageSource:
    """Converts a PDF into OpenCV BGR page images."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config

    def iter_pages(self, pdf_path: Path) -> Iterable[tuple[int, np.ndarray]]:
        LOGGER.info("Converting PDF pages at %s DPI: %s", self.config.dpi, pdf_path)
        kwargs: dict[str, object] = {"dpi": self.config.dpi}
        if self.config.poppler_path is not None:
            kwargs["poppler_path"] = str(self.config.poppler_path)

        pages = convert_from_path(str(pdf_path), **kwargs)
        for page_number, pil_image in enumerate(pages, start=1):
            rgb = np.asarray(pil_image.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            yield page_number, bgr


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_image(path: Path, image: np.ndarray, config: ProcessorConfig) -> None:
    ensure_dir(path.parent)
    ok = cv2.imwrite(str(path), image, config.image_write_params)
    if not ok:
        raise OSError(f"OpenCV failed to write image: {path}")


def make_contact_sheet(images: list[np.ndarray], background: int = 255) -> np.ndarray:
    if not images:
        return np.full((64, 256, 3), background, dtype=np.uint8)

    normalized: list[np.ndarray] = []
    max_width = max(max(1, img.shape[1]) for img in images)
    for img in images:
        bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        pad_width = max_width - bgr.shape[1]
        if pad_width > 0:
            bgr = cv2.copyMakeBorder(
                bgr,
                0,
                0,
                0,
                pad_width,
                cv2.BORDER_CONSTANT,
                value=(background, background, background),
            )
        normalized.append(bgr)

    spacer = np.full((12, max_width, 3), background, dtype=np.uint8)
    rows: list[np.ndarray] = []
    for index, img in enumerate(normalized):
        if index:
            rows.append(spacer)
        rows.append(img)
    return cv2.vconcat(rows)

