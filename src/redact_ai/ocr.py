"""Lazy-loaded RapidOCR wrapper with character-proportional sub-box localization for scanned PDFs."""

from __future__ import annotations

import threading
from dataclasses import dataclass

_OCR_LOCK = threading.Lock()
_OCR_INSTANCE = None


@dataclass(frozen=True)
class OCRLineBox:
    text: str
    # PDF page coordinates (points, 72 DPI space)
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float


def _get_ocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        with _OCR_LOCK:
            if _OCR_INSTANCE is None:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def run_page_ocr(png_bytes: bytes, scale_x: float, scale_y: float) -> list[OCRLineBox]:
    """Run RapidOCR on a rendered page PNG and map pixel boxes back to PDF point space."""
    ocr = _get_ocr()
    result, _ = ocr(png_bytes)
    if not result:
        return []

    lines: list[OCRLineBox] = []
    for quad, text, score in result:
        if not text or not text.strip():
            continue
        xs = [pt[0] for pt in quad]
        ys = [pt[1] for pt in quad]
        lines.append(
            OCRLineBox(
                text=str(text),
                x0=min(xs) * scale_x,
                y0=min(ys) * scale_y,
                x1=max(xs) * scale_x,
                y1=max(ys) * scale_y,
                confidence=float(score),
            )
        )
    return lines


def locate_substring_in_ocr_lines(
    lines: list[OCRLineBox],
    target: str,
    case_sensitive: bool = False,
) -> list[tuple[float, float, float, float, str]]:
    """Locate target inside OCR lines and interpolate tight horizontal sub-boxes.

    Handles RapidOCR spacing quirks (e.g. 'SSN:123-456-789' vs '123-456-789').
    """
    if not target:
        return []

    needle = target if case_sensitive else target.lower()
    compact_needle = "".join(needle.split())
    boxes: list[tuple[float, float, float, float, str]] = []

    for line in lines:
        hay = line.text if case_sensitive else line.text.lower()
        line_len = max(len(line.text), 1)
        width = line.x1 - line.x0

        # 1. Direct substring match
        start = 0
        matched_direct = False
        while True:
            idx = hay.find(needle, start)
            if idx == -1:
                break
            matched_direct = True
            end = idx + len(needle)
            sub_x0 = line.x0 + width * (max(0, idx - 0.15) / line_len)
            sub_x1 = line.x0 + width * (min(line_len, end + 0.15) / line_len)
            matched_txt = line.text[idx:end]
            boxes.append((sub_x0, line.y0, sub_x1, line.y1, matched_txt))
            start = idx + max(1, len(needle))

        if matched_direct or len(compact_needle) < 3:
            continue

        # 2. Whitespace-tolerant match (common in OCR: "987 654 321" read as "987654321" or vice versa)
        compact_chars: list[str] = []
        orig_indices: list[int] = []
        for orig_i, ch in enumerate(hay):
            if not ch.isspace():
                compact_chars.append(ch)
                orig_indices.append(orig_i)
        compact_hay = "".join(compact_chars)

        c_start = 0
        while True:
            c_idx = compact_hay.find(compact_needle, c_start)
            if c_idx == -1:
                break
            c_end = c_idx + len(compact_needle) - 1
            orig_start = orig_indices[c_idx]
            orig_end = orig_indices[c_end] + 1
            sub_x0 = line.x0 + width * (max(0, orig_start - 0.15) / line_len)
            sub_x1 = line.x0 + width * (min(line_len, orig_end + 0.15) / line_len)
            boxes.append((sub_x0, line.y0, sub_x1, line.y1, line.text[orig_start:orig_end]))
            c_start = c_idx + max(1, len(compact_needle))

    return boxes
