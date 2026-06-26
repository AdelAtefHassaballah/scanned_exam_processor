from __future__ import annotations

import itertools
import logging

import numpy as np

from .config import ProcessorConfig
from .geometry import clamp_bbox, expand_bbox, normalized_region_to_bbox
from .models import Marker, MarkerOrientation, PageRole, Region

LOGGER = logging.getLogger(__name__)


class RegionDetector:
    """Builds answer and student-ID regions from registration markers."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config

    def detect_answer_regions(self, markers: list[Marker], image_shape: tuple[int, int, int]) -> list[Region]:
        height, width = image_shape[:2]
        candidates = self._band_rectangles(markers, width, height)
        candidates.extend(self._recovered_rectangles(markers, width, height))
        filtered = self._select_answer_regions(candidates, width, height)
        filtered.sort(key=lambda region: (region.bbox[1], region.bbox[0]))
        LOGGER.info("Detected %d marker-framed answer regions", len(filtered))
        return filtered

    def detect_student_id_region(
        self,
        markers: list[Marker],
        image_shape: tuple[int, int, int],
    ) -> Region | None:
        height, width = image_shape[:2]

        # Prefer small marker-framed boxes near the top-right, matching the attached layout.
        search = normalized_region_to_bbox(self.config.student_id_search_region, width, height)
        sx, sy, sw, sh = search
        local_markers = [
            marker
            for marker in markers
            if sx <= marker.center[0] <= sx + sw and sy <= marker.center[1] <= sy + sh
        ]
        regions = self.detect_answer_regions(local_markers, image_shape)
        if regions:
            best = max(regions, key=lambda region: region.area)
            best.name = "student_id"
            return best

        return Region("student_id", search, confidence=0.25, recovered=True)

    def classify_page(self, answer_regions: list[Region], qr_present: bool, image_shape: tuple[int, int, int]) -> PageRole:
        height, width = image_shape[:2]
        page_area = width * height
        small = [r for r in answer_regions if r.area / page_area < 0.045]
        large = [r for r in answer_regions if r.area / page_area >= self.config.programming_large_area_ratio]

        if len(small) >= self.config.front_min_small_rectangles or qr_present:
            return PageRole.FRONT
        if large:
            return PageRole.BACK
        return PageRole.UNKNOWN

    def _band_rectangles(self, markers: list[Marker], width: int, height: int) -> list[Region]:
        """Find real answer bands instead of every mathematical corner combination.

        The exam layout prints many L markers on the same row. The previous
        implementation paired all top-left markers with all top-right markers
        and therefore created hundreds of accidental rectangles. Here, we first
        cluster marker centers into horizontal rows and only form a region when
        a top row and a bottom row contain left and right corners that line up
        as one printed answer band.
        """
        if len(markers) < 4:
            return []

        y_tolerance = max(12.0, height * self.config.rectangle_alignment_tolerance_ratio)
        row_clusters = self._cluster_by_axis(markers, axis=1, tolerance=y_tolerance)
        regions: list[Region] = []

        for top_row, bottom_row in itertools.combinations(row_clusters, 2):
            top_y = float(np.mean([m.center[1] for m in top_row]))
            bottom_y = float(np.mean([m.center[1] for m in bottom_row]))
            if bottom_y <= top_y:
                continue

            band_height = bottom_y - top_y
            min_height = height * self.config.rectangle_min_height_ratio
            max_height = height * self.config.rectangle_max_height_ratio
            if not (min_height <= band_height <= max_height):
                continue

            top_lefts = [m for m in top_row if m.orientation == MarkerOrientation.TOP_LEFT]
            top_rights = [m for m in top_row if m.orientation == MarkerOrientation.TOP_RIGHT]
            bottom_lefts = [m for m in bottom_row if m.orientation == MarkerOrientation.BOTTOM_LEFT]
            bottom_rights = [m for m in bottom_row if m.orientation == MarkerOrientation.BOTTOM_RIGHT]
            if not (top_lefts and top_rights and bottom_lefts and bottom_rights):
                continue

            left_pairs = self._aligned_edge_pairs(top_lefts, bottom_lefts, width, axis=0)
            right_pairs = self._aligned_edge_pairs(top_rights, bottom_rights, width, axis=0)
            for left_top, left_bottom in left_pairs:
                for right_top, right_bottom in right_pairs:
                    if min(right_top.center[0], right_bottom.center[0]) <= max(left_top.center[0], left_bottom.center[0]):
                        continue
                    region = self._region_from_corners(
                        [left_top, right_top, right_bottom, left_bottom],
                        width,
                        height,
                        recovered=False,
                    )
                    if region is not None:
                        regions.append(region)

        return regions

    def _cluster_by_axis(self, markers: list[Marker], axis: int, tolerance: float) -> list[list[Marker]]:
        sorted_markers = sorted(markers, key=lambda marker: marker.center[axis])
        clusters: list[list[Marker]] = []
        for marker in sorted_markers:
            if not clusters:
                clusters.append([marker])
                continue
            center = float(np.mean([m.center[axis] for m in clusters[-1]]))
            if abs(marker.center[axis] - center) <= tolerance:
                clusters[-1].append(marker)
            else:
                clusters.append([marker])
        return clusters

    def _aligned_edge_pairs(
        self,
        top_markers: list[Marker],
        bottom_markers: list[Marker],
        width: int,
        axis: int,
    ) -> list[tuple[Marker, Marker]]:
        tolerance = max(12.0, width * self.config.rectangle_alignment_tolerance_ratio)
        pairs: list[tuple[Marker, Marker]] = []
        for top in top_markers:
            aligned = [
                bottom
                for bottom in bottom_markers
                if abs(top.center[axis] - bottom.center[axis]) <= tolerance
            ]
            if not aligned:
                continue
            bottom = min(aligned, key=lambda item: abs(top.center[axis] - item.center[axis]))
            pairs.append((top, bottom))
        return pairs

    def _recovered_rectangles(self, markers: list[Marker], width: int, height: int) -> list[Region]:
        regions: list[Region] = []
        for group in itertools.combinations(markers, 3):
            orientations = {m.orientation for m in group}
            required = {
                MarkerOrientation.TOP_LEFT,
                MarkerOrientation.TOP_RIGHT,
                MarkerOrientation.BOTTOM_RIGHT,
                MarkerOrientation.BOTTOM_LEFT,
            }
            missing = list(required - orientations)
            if len(missing) != 1:
                continue

            estimated = self._estimate_missing_marker(list(group), missing[0])
            if estimated is None:
                continue
            region = self._region_from_corners([*group, estimated], width, height, recovered=True)
            if region is not None:
                region.recovered = True
                regions.append(region)
        return regions

    def _estimate_missing_marker(self, markers: list[Marker], missing: MarkerOrientation) -> Marker | None:
        lookup = {m.orientation: m for m in markers}

        def center(orientation: MarkerOrientation) -> np.ndarray | None:
            marker = lookup.get(orientation)
            return None if marker is None else np.array(marker.center, dtype=np.float32)

        tl = center(MarkerOrientation.TOP_LEFT)
        tr = center(MarkerOrientation.TOP_RIGHT)
        br = center(MarkerOrientation.BOTTOM_RIGHT)
        bl = center(MarkerOrientation.BOTTOM_LEFT)

        estimate: np.ndarray | None = None
        if missing == MarkerOrientation.TOP_LEFT and tr is not None and bl is not None and br is not None:
            estimate = tr + bl - br
        elif missing == MarkerOrientation.TOP_RIGHT and tl is not None and br is not None and bl is not None:
            estimate = tl + br - bl
        elif missing == MarkerOrientation.BOTTOM_RIGHT and tr is not None and bl is not None and tl is not None:
            estimate = tr + bl - tl
        elif missing == MarkerOrientation.BOTTOM_LEFT and tl is not None and br is not None and tr is not None:
            estimate = tl + br - tr

        if estimate is None:
            return None

        widths = [m.w for m in markers]
        heights = [m.h for m in markers]
        w = int(max(8, np.median(widths)))
        h = int(max(8, np.median(heights)))
        x = int(estimate[0] - w / 2)
        y = int(estimate[1] - h / 2)
        return Marker(
            contour=np.empty((0, 1, 2), dtype=np.int32),
            bbox=(x, y, w, h),
            center=(float(estimate[0]), float(estimate[1])),
            orientation=missing,
            score=0.35,
            recovered=True,
        )

    def _region_from_corners(
        self,
        markers: list[Marker],
        width: int,
        height: int,
        recovered: bool,
    ) -> Region | None:
        lookup = {m.orientation: m for m in markers}
        try:
            tl = lookup[MarkerOrientation.TOP_LEFT]
            tr = lookup[MarkerOrientation.TOP_RIGHT]
            br = lookup[MarkerOrientation.BOTTOM_RIGHT]
            bl = lookup[MarkerOrientation.BOTTOM_LEFT]
        except KeyError:
            return None

        align = self.config.rectangle_alignment_tolerance_ratio
        if abs(tl.center[1] - tr.center[1]) > height * align:
            return None
        if abs(bl.center[1] - br.center[1]) > height * align:
            return None
        if abs(tl.center[0] - bl.center[0]) > width * align:
            return None
        if abs(tr.center[0] - br.center[0]) > width * align:
            return None

        x1 = int(max(tl.x + tl.w, bl.x + bl.w))
        x2 = int(min(tr.x, br.x))
        y1 = int(max(tl.y + tl.h, tr.y + tr.h))
        y2 = int(min(bl.y, br.y))

        if x2 <= x1 or y2 <= y1:
            return None

        bbox = (x1, y1, x2 - x1, y2 - y1)
        pad = int(min(width, height) * self.config.crop_padding_ratio)
        bbox = expand_bbox(bbox, pad, width, height)

        _, _, rw, rh = bbox
        if not (width * self.config.rectangle_min_width_ratio <= rw <= width * self.config.rectangle_max_width_ratio):
            return None
        if not (height * self.config.rectangle_min_height_ratio <= rh <= height * self.config.rectangle_max_height_ratio):
            return None

        confidence = float(np.mean([m.score for m in markers])) * (0.75 if recovered else 1.0)
        return Region("answer", clamp_bbox(bbox, width, height), markers=list(markers), confidence=confidence, recovered=recovered)

    def _deduplicate_regions(self, regions: list[Region]) -> list[Region]:
        selected: list[Region] = []
        for region in sorted(regions, key=lambda item: (item.confidence, item.area), reverse=True):
            if any(self._iou(region.bbox, other.bbox) > 0.65 for other in selected):
                continue
            selected.append(region)
        return selected

    def _select_answer_regions(self, regions: list[Region], width: int, height: int) -> list[Region]:
        deduped = self._deduplicate_regions(regions)
        if not deduped:
            return []

        # Remove accidental rectangles that are mostly inside a larger crop.
        # This keeps the full rows shown in the user's examples instead of
        # saving every small marker-framed cell/table inside those rows.
        page_area = width * height
        selected: list[Region] = []
        for region in sorted(deduped, key=lambda item: item.area, reverse=True):
            if any(self._is_nested(region, other) for other in selected):
                continue
            selected.append(region)

        # Keep plausible answer shapes: either wide strips or big writing boxes.
        plausible: list[Region] = []
        for region in selected:
            _, _, rw, rh = region.bbox
            area_ratio = region.area / page_area
            aspect = rw / max(1, rh)
            is_wide_answer_strip = aspect >= 3.0 and area_ratio >= 0.006
            is_large_writing_box = area_ratio >= 0.10
            is_medium_code_box = area_ratio >= 0.045 and aspect >= 1.1
            if is_wide_answer_strip or is_large_writing_box or is_medium_code_box:
                plausible.append(region)

        plausible.sort(key=lambda item: (item.confidence, item.area), reverse=True)
        return plausible[: self.config.rectangle_max_regions_per_page]

    def _is_nested(self, inner: Region, outer: Region) -> bool:
        if inner.area >= outer.area:
            return False
        intersection = self._intersection_area(inner.bbox, outer.bbox)
        if intersection <= 0:
            return False
        return intersection / max(1, inner.area) >= (1.0 - self.config.rectangle_nested_iou_threshold)

    @staticmethod
    def _intersection_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        return max(0, ix2 - ix1) * max(0, iy2 - iy1)

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        intersection = iw * ih
        union = aw * ah + bw * bh - intersection
        return intersection / union if union else 0.0
