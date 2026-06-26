from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ProcessorConfig:
    """Configuration knobs for the complete exam-processing pipeline."""

    dpi: int = 300
    target_width: int = 3508
    target_height: int = 2480
    output_root: Path = Path("processed_exams")
    debug: bool = False
    poppler_path: Path | None = None
    clean_existing_page_outputs: bool = True

    # Page detection.
    page_contour_min_area_ratio: float = 0.35
    page_binary_block_size: int = 61
    page_binary_c: int = 11

    # Marker detection. Values are ratios against normalized page dimensions.
    marker_min_area_ratio: float = 0.00004
    marker_max_area_ratio: float = 0.0035
    marker_min_side_ratio: float = 0.006
    marker_max_side_ratio: float = 0.040
    marker_min_aspect: float = 0.55
    marker_max_aspect: float = 1.85
    marker_min_solidity: float = 0.28
    marker_max_solidity: float = 0.82
    marker_min_extent: float = 0.20
    marker_max_extent: float = 0.58
    marker_min_arm_ratio: float = 0.42
    marker_corner_fill_min: float = 0.40
    marker_foreground_explained_min: float = 0.56
    marker_outside_fill_max: float = 0.30
    marker_corner_fill_max: float = 0.78
    marker_duplicate_distance_ratio: float = 0.012
    marker_template_min_size_ratio: float = 0.010
    marker_template_max_size_ratio: float = 0.034
    marker_template_match_threshold: float = 0.47
    marker_template_validation_threshold: float = 0.44

    # Rectangle grouping.
    rectangle_alignment_tolerance_ratio: float = 0.035
    rectangle_min_width_ratio: float = 0.035
    rectangle_min_height_ratio: float = 0.025
    rectangle_max_width_ratio: float = 0.92
    rectangle_max_height_ratio: float = 0.82
    rectangle_max_regions_per_page: int = 12
    rectangle_band_gap_ratio: float = 0.018
    rectangle_nested_iou_threshold: float = 0.18
    crop_padding_ratio: float = 0.008

    # QR detection.
    qr_padding_ratio: float = 0.012
    qr_min_size_ratio: float = 0.025

    # Student-ID fallback region, used only after page normalization.
    student_id_search_region: tuple[float, float, float, float] = (0.52, 0.05, 0.97, 0.28)

    # Page role classification.
    front_min_small_rectangles: int = 3
    programming_large_area_ratio: float = 0.16

    # Debug colors in BGR.
    color_page: tuple[int, int, int] = (0, 160, 255)
    color_marker: tuple[int, int, int] = (0, 255, 0)
    color_answer: tuple[int, int, int] = (255, 80, 0)
    color_qr: tuple[int, int, int] = (255, 0, 255)
    color_recovered: tuple[int, int, int] = (0, 255, 255)

    image_write_params: list[int] = field(default_factory=lambda: [])

    def normalized_size(self) -> tuple[int, int]:
        return self.target_width, self.target_height
