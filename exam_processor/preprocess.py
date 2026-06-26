from __future__ import annotations

import cv2
import numpy as np


class Preprocessor:
    """Common image normalization helpers."""

    @staticmethod
    def to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def denoise(gray: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(gray, (5, 5), 0)

    @staticmethod
    def adaptive_binary(gray: np.ndarray, block_size: int, c: int) -> np.ndarray:
        if block_size % 2 == 0:
            block_size += 1
        block_size = max(3, block_size)
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            c,
        )

    @staticmethod
    def otsu_binary(gray: np.ndarray) -> np.ndarray:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return binary

    @staticmethod
    def close(binary: np.ndarray, size: int = 5, iterations: int = 1) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iterations)

    @staticmethod
    def open(binary: np.ndarray, size: int = 3, iterations: int = 1) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)

