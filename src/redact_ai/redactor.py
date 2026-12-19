"""Core PDF analysis, bounding-box localization, true sanitization, and post-redaction verification."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field

import pymupdf

from .ai_detector import extract_sensitive_terms_with_ai
from .config import HomelabAIConfig
from .ocr import OCRLineBox, locate_substring_in_ocr_lines, run_page_ocr
from .patterns import find_preset_matches


@dataclass
class RedactionBox:
    id: str
    page: int  # 0-based page index
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    category: str
    source: str  # "exact" | "regex" | "preset" | "ai" | "manual"
    enabled: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PageSummary:
    page: int
    width: float
    height: float
    has_native_text: bool
    used_ocr: bool
    char_count: int


@dataclass
class DetectionReport:
    pages: list[PageSummary]
    boxes: list[RedactionBox]
    warnings: list[str] = field(default_factory=list)


@dataclass
class RedactionResult:
    pdf_bytes: bytes
    applied_count: int
    pages_touched: int
    verified_clean: bool
    remaining_leaks: list[str]


def _boxes_overlap_heavily(a: RedactionBox, b: RedactionBox, iou_thresh: float = 0.80) -> bool:
    if a.page != b.page:
        return False
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a.x1 - a.x0) * (a.y1 - a.y0), 1e-6)
    area_b = max((b.x1 - b.x0) * (b.y1 - b.y0), 1e-6)
    return (inter / min(area_a, area_b)) >= iou_thresh


def extract_document_layers(
    doc: pymupdf.Document,
    enable_ocr: bool = True,
    ocr_dpi: int = 200,
) -> tuple[list[PageSummary], dict[int, str], dict[int, list[OCRLineBox]]]:
    """Extract native text per page and run RapidOCR on scanned/image pages if enabled."""
    summaries: list[PageSummary] = []
    page_texts: dict[int, str] = {}
    ocr_cache: dict[int, list[OCRLineBox]] = {}

    for idx in range(len(doc)):
        page = doc[idx]
        rect = page.rect
        native_text = page.get_text("text") or ""
        has_native = len(native_text.strip()) > 0
        has_images = len(page.get_images(full=True)) > 0

        used_ocr = False
        combined_text = native_text

        # Run OCR if page has no selectable text, or has embedded images and sparse text
        if enable_ocr and (not has_native or (has_images and len(native_text.strip()) < 40)):
            pix = page.get_pixmap(dpi=ocr_dpi, alpha=False)
            scale_x = rect.width / max(pix.width, 1)
            scale_y = rect.height / max(pix.height, 1)
            ocr_lines = run_page_ocr(pix.tobytes("png"), scale_x=scale_x, scale_y=scale_y)
            if ocr_lines:
                used_ocr = True
                ocr_cache[idx] = ocr_lines
                ocr_text = "\n".join(line.text for line in ocr_lines)
                combined_text = f"{native_text}\n{ocr_text}".strip() if has_native else ocr_text

        page_texts[idx] = combined_text
        summaries.append(
            PageSummary(
                page=idx,
                width=round(rect.width, 2),
                height=round(rect.height, 2),
                has_native_text=has_native,
                used_ocr=used_ocr,
                char_count=len(combined_text),
            )
        )

    return summaries, page_texts, ocr_cache


def _locate_term_on_page(
    page: pymupdf.Page,
    page_idx: int,
    term: str,
    category: str,
    source: str,
    case_sensitive: bool,
    ocr_lines: list[OCRLineBox] | None,
    pad: float = 1.0,
) -> list[RedactionBox]:
    found: list[RedactionBox] = []
    if not term or not term.strip():
        return found

    flags = 0
    # PyMuPDF search_for is case-insensitive by default; verify case when case_sensitive=True
    rects = page.search_for(term, flags=flags)
    for r in rects:
        if case_sensitive:
            clip_txt = (page.get_text("text", clip=r) or "").strip()
            if clip_txt and term not in clip_txt:
                continue
        found.append(
            RedactionBox(
                id=uuid.uuid4().hex[:10],
                page=page_idx,
                x0=round(max(0.0, r.x0 - pad), 2),
                y0=round(max(0.0, r.y0 - pad), 2),
                x1=round(min(page.rect.width, r.x1 + pad), 2),
                y1=round(min(page.rect.height, r.y1 + pad), 2),
                text=term,
                category=category,
                source=source,
            )
        )

    if ocr_lines:
        for x0, y0, x1, y1, matched_txt in locate_substring_in_ocr_lines(
            ocr_lines, term, case_sensitive=case_sensitive
        ):
            found.append(
                RedactionBox(
                    id=uuid.uuid4().hex[:10],
                    page=page_idx,
                    x0=round(max(0.0, x0 - pad), 2),
                    y0=round(max(0.0, y0 - pad), 2),
                    x1=round(min(page.rect.width, x1 + pad), 2),
                    y1=round(min(page.rect.height, y1 + pad), 2),
                    text=matched_txt,
                    category=category,
                    source=f"{source}+ocr" if not source.endswith("+ocr") else source,
                )
            )

    return found


def detect_redactions(
    pdf_bytes: bytes,
    exact_terms: list[str] | None = None,
    regex_patterns: list[str] | None = None,
    preset_ids: list[str] | None = None,
    ai_instruction: str | None = None,
    case_sensitive: bool = False,
    enable_ocr: bool = True,
    ai_config: HomelabAIConfig | None = None,
) -> DetectionReport:
    """Analyze a PDF and return precise bounding boxes across exact, regex, presets, OCR, and AI."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    warnings: list[str] = []
    try:
        summaries, page_texts, ocr_cache = extract_document_layers(doc, enable_ocr=enable_ocr)

        # (term, category, source, is_case_sensitive)
        targets: list[tuple[str, str, str, bool]] = []

        for t in exact_terms or []:
            clean = t.strip()
            if clean:
                targets.append((clean, "Exact Text", "exact", case_sensitive))

        for pat in regex_patterns or []:
            clean_pat = pat.strip()
            if not clean_pat:
                continue
            try:
                rx = re.compile(clean_pat, 0 if case_sensitive else re.IGNORECASE)
            except re.error as exc:
                warnings.append(f"Invalid custom regex '{clean_pat}': {exc}")
                continue
            for txt in page_texts.values():
                for m in rx.finditer(txt):
                    val = m.group(0).strip()
                    if val:
                        targets.append((val, f"Regex ({clean_pat})", "regex", True))

        if preset_ids:
            for txt in page_texts.values():
                for label, val in find_preset_matches(txt, preset_ids):
                    targets.append((val, label, "preset", True))

        if ai_instruction and ai_instruction.strip():
            try:
                ai_matches = extract_sensitive_terms_with_ai(
                    list(page_texts.items()),
                    instruction=ai_instruction.strip(),
                    config=ai_config,
                )
                for cat, val in ai_matches:
                    targets.append((val, f"AI: {cat}", "ai", False))
            except Exception as exc:
                warnings.append(f"AI detection error: {exc}")

        # Deduplicate target tuples while preserving discovery order
        unique_targets: list[tuple[str, str, str, bool]] = []
        seen_terms: set[tuple[str, bool]] = set()
        for term, cat, src, cs in targets:
            key = (term if cs else term.lower(), cs)
            if key not in seen_terms:
                seen_terms.add(key)
                unique_targets.append((term, cat, src, cs))

        all_boxes: list[RedactionBox] = []
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            ocr_lines = ocr_cache.get(page_idx)
            for term, cat, src, cs in unique_targets:
                candidates = _locate_term_on_page(
                    page=page,
                    page_idx=page_idx,
                    term=term,
                    category=cat,
                    source=src,
                    case_sensitive=cs,
                    ocr_lines=ocr_lines,
                )
                for c in candidates:
                    if not any(_boxes_overlap_heavily(c, existing) for existing in all_boxes):
                        all_boxes.append(c)

        all_boxes.sort(key=lambda b: (b.page, round(b.y0, 1), round(b.x0, 1)))
        return DetectionReport(pages=summaries, boxes=all_boxes, warnings=warnings)
    finally:
        doc.close()


def apply_true_redactions(
    pdf_bytes: bytes,
    boxes: list[RedactionBox],
    fill_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scrub_metadata: bool = True,
    verify: bool = True,
) -> RedactionResult:
    """Permanently delete text glyphs, burn pixels into embedded images, scrub metadata, and verify."""
    active_boxes = [b for b in boxes if b.enabled]
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        by_page: dict[int, list[RedactionBox]] = {}
        for b in active_boxes:
            if 0 <= b.page < len(doc):
                by_page.setdefault(b.page, []).append(b)

        applied = 0
        for page_idx, pboxes in by_page.items():
            page = doc[page_idx]
            for b in pboxes:
                rect = pymupdf.Rect(b.x0, b.y0, b.x1, b.y1)
                if rect.is_empty or rect.is_infinite:
                    continue
                page.add_redact_annot(rect, fill=fill_rgb)
                applied += 1

            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )

        if scrub_metadata:
            doc.scrub(
                attached_files=True,
                clean_pages=True,
                embedded_files=True,
                hidden_text=True,
                javascript=True,
                metadata=True,
                redactions=True,
                redact_images=0,
                remove_links=False,
                reset_fields=True,
                reset_responses=True,
                thumbnails=True,
                xml_metadata=True,
            )
            doc.set_metadata({})

        sanitized = doc.tobytes(garbage=4, clean=True, deflate=True)
    finally:
        doc.close()

    leaks: list[str] = []
    if verify and active_boxes:
        leaks = verify_redacted_pdf(sanitized, active_boxes)

    return RedactionResult(
        pdf_bytes=sanitized,
        applied_count=applied,
        pages_touched=len(by_page),
        verified_clean=(len(leaks) == 0),
        remaining_leaks=leaks,
    )


def verify_redacted_pdf(sanitized_bytes: bytes, redacted_boxes: list[RedactionBox]) -> list[str]:
    """Re-open sanitized PDF and check that redacted strings no longer exist on their redacted pages."""
    # Only verify terms that weren't selectively kept unredacted on the same page
    terms_by_page: dict[int, set[str]] = {}
    for b in redacted_boxes:
        if b.enabled and b.text and len(b.text.strip()) >= 4 and b.source != "manual":
            terms_by_page.setdefault(b.page, set()).add(b.text.strip())

    leaks: list[str] = []
    check_doc = pymupdf.open(stream=sanitized_bytes, filetype="pdf")
    try:
        for page_idx, terms in terms_by_page.items():
            if page_idx >= len(check_doc):
                continue
            remaining_text = check_doc[page_idx].get_text("text") or ""
            for term in terms:
                if term in remaining_text:
                    leaks.append(f"Page {page_idx + 1}: '{term}' still found in text stream")
    finally:
        check_doc.close()
    return leaks


def render_page_png(pdf_bytes: bytes, page_idx: int, dpi: int = 150) -> tuple[bytes, float, float]:
    """Render a PDF page to PNG bytes and return (png_bytes, pdf_width_pts, pdf_height_pts)."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_idx < 0 or page_idx >= len(doc):
            raise IndexError(f"Page index {page_idx} out of range (0..{len(doc) - 1})")
        page = doc[page_idx]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png"), page.rect.width, page.rect.height
    finally:
        doc.close()
