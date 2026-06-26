from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import ProcessorConfig
from .debug import DebugRenderer
from .geometry import crop
from .image_io import PdfImageSource, ensure_dir, make_contact_sheet, write_image
from .markers import MarkerDetector
from .models import PageResult
from .page import PageNormalizer
from .qr import QRDetector
from .regions import RegionDetector

LOGGER = logging.getLogger(__name__)


class ExamProcessor:
    """Coordinates PDF conversion, page normalization, detection, cropping, and output."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config
        self.source = PdfImageSource(config)
        self.page_normalizer = PageNormalizer(config)
        self.marker_detector = MarkerDetector(config)
        self.region_detector = RegionDetector(config)
        self.qr_detector = QRDetector(config)
        self.debug = DebugRenderer(config)

    def process_pdf(self, pdf_path: Path) -> None:
        ensure_dir(self.config.output_root)
        current_exam_dir: Path | None = None
        qr_text_by_exam: dict[Path, list[str]] = {}

        for page_number, image in self.source.iter_pages(pdf_path):
            exam_index = (page_number - 1) // 2 + 1
            page_in_exam = (page_number - 1) % 2 + 1
            current_exam_dir = self.config.output_root / f"Exam_{exam_index:03d}"
            ensure_dir(current_exam_dir)
            qr_text_by_exam.setdefault(current_exam_dir, [])

            LOGGER.info("Processing PDF page %d as %s page %d", page_number, current_exam_dir.name, page_in_exam)
            result = self.process_page(page_number, image)
            self._save_page_outputs(current_exam_dir, page_in_exam, result)

            if result.qr_result is not None and result.qr_result.text:
                qr_text_by_exam[current_exam_dir].append(result.qr_result.text)

        for exam_dir, texts in qr_text_by_exam.items():
            qr_path = exam_dir / "qr.txt"
            qr_path.write_text("\n".join(dict.fromkeys(texts)), encoding="utf-8")

        if current_exam_dir is None:
            LOGGER.warning("No PDF pages were processed from %s", pdf_path)

    def process_page(self, page_number: int, image: np.ndarray) -> PageResult:
        errors: list[str] = []
        page_contour = None
        try:
            warped, page_contour = self.page_normalizer.normalize(image)
        except Exception as exc:
            LOGGER.exception("Page normalization failed on page %d", page_number)
            errors.append(f"page_normalization: {exc}")
            warped = cv2.resize(image, self.config.normalized_size(), interpolation=cv2.INTER_AREA)

        try:
            markers = self.marker_detector.detect(warped)
        except Exception as exc:
            LOGGER.exception("Marker detection failed on page %d", page_number)
            errors.append(f"markers: {exc}")
            markers = []

        try:
            qr_result = self.qr_detector.detect(warped)
        except Exception as exc:
            LOGGER.exception("QR detection failed on page %d", page_number)
            errors.append(f"qr: {exc}")
            qr_result = None

        try:
            answer_regions = self.region_detector.detect_answer_regions(markers, warped.shape)
        except Exception as exc:
            LOGGER.exception("Answer-region detection failed on page %d", page_number)
            errors.append(f"answer_regions: {exc}")
            answer_regions = []

        try:
            student_id_region = self.region_detector.detect_student_id_region(markers, warped.shape)
        except Exception as exc:
            LOGGER.exception("Student-ID detection failed on page %d", page_number)
            errors.append(f"student_id: {exc}")
            student_id_region = None

        role = self.region_detector.classify_page(answer_regions, qr_result is not None, warped.shape)
        return PageResult(
            page_number=page_number,
            role=role,
            original=image,
            warped=warped,
            page_contour=page_contour,
            markers=markers,
            answer_regions=answer_regions,
            student_id_region=student_id_region,
            qr_result=qr_result,
            errors=errors,
        )

    def _save_page_outputs(self, exam_dir: Path, page_in_exam: int, result: PageResult) -> None:
        prefix = f"page{page_in_exam}"
        if self.config.clean_existing_page_outputs:
            self._clean_previous_page_outputs(exam_dir, prefix)

        write_image(exam_dir / f"{prefix}_original.png", result.original, self.config)
        write_image(exam_dir / f"{prefix}_warped.png", result.warped, self.config)

        answer_crops: list[np.ndarray] = []
        for index, region in enumerate(result.answer_regions, start=1):
            answer = crop(result.warped, region.bbox)
            answer_crops.append(answer)
            write_image(exam_dir / f"{prefix}_answer_{index:02d}.png", answer, self.config)
        write_image(exam_dir / f"{prefix}_answers.png", make_contact_sheet(answer_crops), self.config)

        if result.student_id_region is not None:
            student_id = crop(result.warped, result.student_id_region.bbox)
            write_image(exam_dir / f"{prefix}_student_id.png", student_id, self.config)

        if result.qr_result is not None:
            qr_crop = crop(result.warped, result.qr_result.bbox)
            write_image(exam_dir / f"{prefix}_qr.png", qr_crop, self.config)

        if result.errors:
            (exam_dir / f"{prefix}_errors.txt").write_text("\n".join(result.errors), encoding="utf-8")

        if self.config.debug:
            write_image(exam_dir / f"{prefix}_debug_page_contour.png", self.debug.page_contour(result.original, result.page_contour), self.config)
            write_image(exam_dir / f"{prefix}_debug_markers.png", self.debug.markers(result.warped, result.markers), self.config)
            write_image(
                exam_dir / f"{prefix}_debug_answer_rectangles.png",
                self.debug.answer_rectangles(result.warped, result.answer_regions),
                self.config,
            )

    def _clean_previous_page_outputs(self, exam_dir: Path, prefix: str) -> None:
        for path in exam_dir.glob(f"{prefix}_*.png"):
            path.unlink(missing_ok=True)
        for path in exam_dir.glob(f"{prefix}_*.txt"):
            path.unlink(missing_ok=True)
            write_image(exam_dir / f"{prefix}_debug_qr.png", self.debug.qr(result.warped, result.qr_result), self.config)
            write_image(
                exam_dir / f"{prefix}_debug.png",
                self.debug.final(
                    result.warped,
                    result.markers,
                    result.answer_regions,
                    result.qr_result,
                    result.student_id_region,
                ),
                self.config,
            )
